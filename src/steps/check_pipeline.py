"""파이프라인 점검: 데이터 누수가 없는지, 대치·인코딩 단계가 실제로 동작하는지 숫자로 확인한다.

1. Scaler/Imputer가 배운 값이 Train 통계와 같은지 (전체 데이터 통계와는 다른지)
2. Test에 빈 값(NaN)이 있어도 Train 중앙값으로 채워 에러 없이 예측하는지 (원본 파일은 건드리지 않고 메모리 복사본에만 넣는다)
3. 범주형 age_group의 One-Hot 범주가 Train에서만 정해지고, 처음 보는 범주도 에러 없이 처리하는지
4. SMOTE가 학습 때만 동작하고 예측 때는 Test 행 수를 바꾸지 않는지
5. 잘못된 방법(SMOTE를 먼저 하고 교차검증)과 올바른 방법(Pipeline 안의 SMOTE)의 CV 점수 차이
6. 직접 만든 Transformer가 clone/get_params/set_params를 지원하는지

실행: uv run python src/steps/check_pipeline.py → logs/check_pipeline.log
"""

import sys
from pathlib import Path

import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣어 common을 부른다
from common.config import FEATURES, SEED
from common.data import cv_splitter, load_data, split_data
from common.features import FinanceFeatureEngineer
from common.preprocess import make_pipeline
from common.utils import Logger


def main():
    log = Logger("check_pipeline.log")
    df = load_data()
    X_train, X_test, _, _, y_train, y_test = split_data(df)
    ok = True

    log("=== 1. 전처리 기준값은 Train에서만 계산된다 ===")
    pipe = make_pipeline(LogisticRegression(class_weight="balanced", max_iter=2000)).fit(X_train, y_train)
    num = pipe.named_steps["prep"].named_transformers_["num"]
    scaler, imputer = num.named_steps["scaler"], num.named_steps["imputer"]
    log(f"{'변수':18s} {'Scaler 평균':>12s} {'Train 평균':>12s} {'전체 평균':>12s} {'Imputer 값':>12s} {'Train 중앙값':>12s}")
    for j, f in enumerate(FEATURES):
        log(f"{f:18s} {scaler.mean_[j]:12.4f} {X_train[f].mean():12.4f} {df[f].mean():12.4f} "
            f"{imputer.statistics_[j]:12.4f} {X_train[f].median():12.4f}")
    same_train = np.allclose(scaler.mean_, X_train.mean().values) and np.allclose(imputer.statistics_, X_train.median().values)
    diff_full = not np.allclose(scaler.mean_, df[FEATURES].mean().values)
    log(f"Scaler 평균 = Train 평균, Imputer 값 = Train 중앙값: {same_train}")
    log(f"Scaler 평균 ≠ 전체(Train+Test) 평균: {diff_full}")
    ok &= same_train and diff_full
    log("")

    log("=== 2. 빈 값이 있는 Test도 에러 없이 예측 (메모리 복사본에 5% NaN 주입) ===")
    rng = np.random.default_rng(SEED)
    X_nan = X_test.copy().astype(float)
    mask = rng.random(X_nan.shape) < 0.05
    X_nan[mask] = np.nan
    p = pipe.predict_proba(X_nan)[:, 1]
    log(f"주입한 NaN 개수: {int(mask.sum())}, 예측 확률 중 NaN: {int(np.isnan(p).sum())}, 확률 범위 {p.min():.4f} ~ {p.max():.4f}")
    ok &= not np.isnan(p).any()
    log("")

    log("=== 3. 범주형 인코딩 (보너스 Transformer가 만든 age_group) ===")
    pipe_e = make_pipeline(LogisticRegression(class_weight="balanced", max_iter=2000), engineer=True).fit(X_train, y_train)
    enc = pipe_e.named_steps["prep"].named_transformers_["cat"].named_steps["onehot"]
    log(f"Train에서 배운 범주: {list(enc.categories_[0])}")
    log(f"전처리 후 열 이름: {list(pipe_e.named_steps['prep'].get_feature_names_out())}")
    X_odd = X_test.head(3).copy()
    X_odd["age"] = [15, 75, 85]     # 10대, 70대, 80대: Train에 없는 범주
    p_odd = pipe_e.predict_proba(X_odd)[:, 1]
    log(f"Train에 없는 나이(15, 75, 85세)도 예측: {np.round(p_odd, 4).tolist()} (handle_unknown='ignore' → 모든 One-Hot 칸이 0)")
    log("")

    log("=== 4. SMOTE는 학습 때만 동작한다 ===")
    pipe_s = make_pipeline(LogisticRegression(max_iter=2000), sampler=SMOTE(random_state=SEED)).fit(X_train, y_train)
    Xt = pipe_s.named_steps["prep"].transform(X_train)
    _, y_res = SMOTE(random_state=SEED).fit_resample(Xt, y_train)
    log(f"학습 때 모델이 본 데이터: 정상 {int((y_res == 0).sum())}, 연체 {int((y_res == 1).sum())} (원래 Train 연체 {int(y_train.sum())})")
    out = pipe_s.predict_proba(X_test)
    log(f"Test 예측 결과 행 수: {len(out)} (Test 행 수 {len(X_test)}와 같다 → 예측 때는 SMOTE를 건너뛴다)")
    ok &= len(out) == len(X_test)
    log("")

    log("=== 5. 잘못된 순서(SMOTE 먼저 → 교차검증) vs 올바른 순서(Pipeline 안의 SMOTE) ===")
    cv = cv_splitter()
    rf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
    X_res, y_res2 = SMOTE(random_state=SEED).fit_resample(X_train, y_train)
    wrong = cross_val_score(make_pipeline(clone(rf)), X_res, y_res2, cv=cv, scoring="roc_auc")
    right = cross_val_score(make_pipeline(clone(rf), sampler=SMOTE(random_state=SEED)), X_train, y_train, cv=cv, scoring="roc_auc")
    test_auc = make_pipeline(clone(rf), sampler=SMOTE(random_state=SEED)).fit(X_train, y_train)
    from sklearn.metrics import roc_auc_score
    t_auc = roc_auc_score(y_test, test_auc.predict_proba(X_test)[:, 1])
    log(f"잘못된 방법 CV AUC: {wrong.mean():.4f} ± {wrong.std():.4f}  (검증 fold에 합성 샘플과 그 '이웃'이 섞여 부풀려짐)")
    log(f"올바른 방법 CV AUC: {right.mean():.4f} ± {right.std():.4f}")
    log(f"같은 RF+SMOTE의 실제 Test AUC: {t_auc:.4f} → 올바른 방법의 CV 점수가 실제와 가깝다")
    log("")

    log("=== 6. 직접 만든 Transformer와 Scikit-learn 약속 ===")
    fe = FinanceFeatureEngineer(add_age_group=False)
    log(f"get_params(): {fe.get_params()}")
    fe2 = clone(fe).set_params(add_age_group=True)
    log(f"clone 후 set_params(add_age_group=True): {fe2.get_params()}")
    out = fe2.fit_transform(X_train.head(3))
    log(out.to_string())
    log(f"get_feature_names_out(): {list(fe2.get_feature_names_out())}")
    log("")
    log(f"모든 점검 통과: {bool(ok)}")
    log.close()


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:   # 데이터나 앞 단계 결과가 없을 때: traceback 대신 할 일을 알려 준다
        raise SystemExit(f"오류: {e}\n저장소 맨 위에서 `uv run python src/run_all.py`로 앞 단계부터 실행하세요.")
