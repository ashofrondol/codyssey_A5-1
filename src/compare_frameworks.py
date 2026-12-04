"""우리가 만든 것과 실제 프레임워크 비교.

1. 직접 만든 FinanceFeatureEngineer vs Scikit-learn 내장 변환기(FunctionTransformer)로 같은 일을 했을 때
2. Pipeline이 fit/transform 때 실제로 하는 일: 기록용 변환기를 끼워 교차검증 중 호출 순서와 행 수를 센다
3. 같은 데이터에서 부스팅/배깅 구현 비교: sklearn GradientBoosting(정확 분할), HistGradientBoosting(히스토그램),
   XGBoost, LightGBM, sklearn RandomForest — 학습 시간, 예측 시간, Test AUC, 빈 값(NaN) 처리
   (XGBoost와 LightGBM은 이 저장소의 의존성이 아니다. 설치되어 있지 않으면 그 줄만 건너뛴다)

기존 결과(logs/classification.log 등)는 바꾸지 않는다. 이 스크립트는 자기 로그만 쓴다.

실행 (저장소 맨 위에서):
    uv run python src/compare_frameworks.py                                                   # sklearn만
    uv run --with xgboost==2.1.4 --with lightgbm==4.7.0 python src/compare_frameworks.py      # 4개 모두
→ logs/compare_frameworks.log, results/compare_frameworks.json
"""

import os
import sys

# macOS에서 XGBoost/LightGBM은 OpenMP(libomp)가 필요하다. Homebrew libomp가 없으면
# scikit-learn 휠에 들어 있는 libomp를 쓰도록 한 번만 다시 실행한다.
if sys.platform == "darwin" and "A51_OMP" not in os.environ:
    import sklearn

    omp_dir = os.path.join(os.path.dirname(sklearn.__file__), ".dylibs")
    if os.path.exists(os.path.join(omp_dir, "libomp.dylib")):
        env = dict(os.environ, A51_OMP="1", DYLD_LIBRARY_PATH=omp_dir)
        os.execve(sys.executable, [sys.executable] + sys.argv, env)

import json
import time

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from config import RESULT_DIR, SEED
from data import cv_splitter, load_data, split_data
from features import FinanceFeatureEngineer
from utils import Logger


def add_features(X):
    """FinanceFeatureEngineer와 같은 계산을 함수 하나로 (FunctionTransformer용)."""
    X = X.copy()
    X["debt_amount"] = X["annual_income"] * X["debt_ratio"]
    X["disposable_income"] = X["annual_income"] * (1 - X["debt_ratio"])
    X["has_overdue"] = (X["overdue_count_6m"] > 0).astype(int)
    X["age_group"] = (X["age"] // 10 * 10).astype(int).astype(str) + "대"
    return X


class Spy(BaseEstimator, TransformerMixin):
    """Pipeline 안에 끼워 fit/transform이 언제, 몇 행으로 불리는지 기록한다. 값은 바꾸지 않는다."""

    calls = []

    def fit(self, X, y=None):
        Spy.calls.append(("fit", len(X)))
        return self

    def transform(self, X):
        Spy.calls.append(("transform", len(X)))
        return X


def timed(fn, repeat):
    ts = []
    out = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t0)
    return out, float(np.median(ts))


def main():
    log = Logger("compare_frameworks.log")
    df = load_data()
    X_train, X_test, _, _, y_train, y_test = split_data(df)
    out = {}

    # ------------------------------------------------------------ 1
    log("=== 1. 직접 만든 Transformer vs Scikit-learn 내장 FunctionTransformer ===")
    mine = FinanceFeatureEngineer()
    builtin = FunctionTransformer(add_features)
    a = mine.fit_transform(X_train)
    b = builtin.fit_transform(X_train)
    same = a.equals(b)
    _, t_mine = timed(lambda: mine.transform(X_test), 50)
    _, t_builtin = timed(lambda: builtin.transform(X_test), 50)
    log(f"출력이 같다: {same} (열 {a.shape[1]}개)")
    log(f"Test 2,000행 변환 시간 (중앙값): 직접 만든 것 {t_mine * 1000:.2f} ms, FunctionTransformer {t_builtin * 1000:.2f} ms")
    log(f"get_params: 직접 만든 것 {mine.get_params()}, FunctionTransformer는 func·kw_args 등 {len(builtin.get_params())}개")
    log("get_feature_names_out: 직접 만든 것은 정의했다. FunctionTransformer는 feature_names_out을 따로 주지 않으면 열 이름을 모른다.")
    try:
        builtin.get_feature_names_out()
        names_ok = True
    except Exception as e:  # noqa: BLE001
        names_ok = False
        log(f"  FunctionTransformer.get_feature_names_out() → {type(e).__name__}")
    out["transformer"] = {"same_output": bool(same), "ms_mine": t_mine * 1000, "ms_builtin": t_builtin * 1000,
                          "builtin_feature_names": names_ok}
    log("")

    # ------------------------------------------------------------ 2
    log("=== 2. Pipeline이 교차검증 안에서 실제로 하는 일 (Spy 변환기로 기록) ===")
    Spy.calls = []
    pipe = Pipeline([("spy", Spy()), ("scaler", StandardScaler()),
                     ("model", LogisticRegression(class_weight="balanced", C=0.01, max_iter=2000))])
    cross_val_score(pipe, X_train, y_train, cv=cv_splitter(), scoring="roc_auc")
    for i in range(0, len(Spy.calls), 3):
        chunk = ", ".join(f"{k}({n:,}행)" for k, n in Spy.calls[i:i + 3])
        log(f"  fold {i // 3 + 1}: {chunk}")
    log("→ fold마다 fit은 학습 부분(6,400행)에서만, 검증 부분(1,600행)에는 transform만 한다.")
    log("  fit 뒤의 transform(6,400행)은 Pipeline이 다음 단계(Scaler, 모델)에 넘길 값을 만드는 호출이다.")
    log("  cross_val_score는 fold마다 clone()으로 새 Pipeline을 만들어 이전 fold에서 배운 값도 남지 않는다.")
    out["pipeline_calls"] = Spy.calls
    log("")

    # ------------------------------------------------------------ 3
    log("=== 3. 같은 데이터에서 트리 앙상블 구현 비교 (원본 6개 변수, CPU 스레드 1개) ===")
    neg, pos = int((y_train == 0).sum()), int((y_train == 1).sum())
    models = {
        "sklearn GradientBoosting (정확 분할)": GradientBoostingClassifier(
            n_estimators=100, max_depth=2, learning_rate=0.1, random_state=SEED),
        "sklearn HistGradientBoosting (히스토그램)": HistGradientBoostingClassifier(
            max_iter=100, max_depth=2, learning_rate=0.1, class_weight="balanced", random_state=SEED),
        "sklearn RandomForest (300그루)": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=10, max_features="sqrt", class_weight="balanced",
            random_state=SEED, n_jobs=1),
    }
    versions = {}
    try:
        import xgboost as xgb

        versions["xgboost"] = xgb.__version__
        models["XGBoost (hist)"] = xgb.XGBClassifier(
            n_estimators=100, max_depth=2, learning_rate=0.1, tree_method="hist",
            scale_pos_weight=neg / pos, random_state=SEED, n_jobs=1)
    except Exception as e:  # noqa: BLE001
        log(f"XGBoost 없음 ({type(e).__name__}) → 건너뜀")
    try:
        import lightgbm as lgb

        versions["lightgbm"] = lgb.__version__
        models["LightGBM"] = lgb.LGBMClassifier(
            n_estimators=100, max_depth=2, num_leaves=4, learning_rate=0.1, class_weight="balanced",
            random_state=SEED, n_jobs=1, verbose=-1)
    except Exception as e:  # noqa: BLE001
        log(f"LightGBM 없음 ({type(e).__name__}) → 건너뜀")
    import sklearn

    versions["scikit-learn"] = sklearn.__version__
    log(f"버전: {versions}")
    log("부스팅 4종은 같은 설정(트리 100개, 깊이 2, learning_rate 0.1)이다. GradientBoosting만 class_weight 옵션이 없어 불균형 처리 없이 학습했다(AUC는 순위라 영향이 작다).")

    # 빈 값 처리 확인용: Test 복사본의 5%를 NaN으로
    rng = np.random.default_rng(SEED)
    X_nan = X_test.copy().astype(float)
    X_nan[rng.random(X_nan.shape) < 0.05] = np.nan
    X_tr_nan = X_train.copy().astype(float)
    X_tr_nan[rng.random(X_tr_nan.shape) < 0.05] = np.nan

    rows = []
    with threadpool_limits(1):
        for name, m in models.items():
            fitted, t_fit = timed(lambda: clone(m).fit(X_train, y_train), 3)
            p, t_pred = timed(lambda: fitted.predict_proba(X_test)[:, 1], 5)
            auc = roc_auc_score(y_test, p)
            try:
                clone(m).fit(X_tr_nan, y_train).predict_proba(X_nan)
                nan_ok = "그대로 학습·예측"
            except Exception as e:  # noqa: BLE001
                nan_ok = f"에러 ({type(e).__name__})"
            rows.append({"구현": name, "학습 시간 (s)": t_fit, "예측 2,000명 (ms)": t_pred * 1000,
                         "Test AUC": auc, "빈 값(NaN) 입력": nan_ok})
            log(f"{name:42s} 학습 {t_fit:7.3f} s, 예측 {t_pred * 1000:7.1f} ms, Test AUC {auc:.4f}, NaN: {nan_ok}")
    log("※ 시간은 이 컴퓨터가 다른 작업으로 바쁠 때 잰 값이다. 같은 실행 안에서의 크기 비교만 본다.")
    out["frameworks"] = rows
    out["versions"] = versions
    log.close()

    RESULT_DIR.mkdir(exist_ok=True)
    with open(RESULT_DIR / "compare_frameworks.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)


if __name__ == "__main__":
    main()
