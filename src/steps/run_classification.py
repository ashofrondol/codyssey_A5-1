"""3단계: 연체 위험 예측 (분류) — 불균형 처리, 앙상블 + GridSearchCV, 베이스라인 비교.

모델 (모두 같은 전처리 Pipeline, 입력은 6개 변수, credit_score는 넣지 않음)
- Logistic Regression: 불균형 처리 없음 / class_weight='balanced' / SMOTE
- Decision Tree (balanced, GridSearchCV): 앙상블과 비교할 "단일 트리"
- Random Forest (balanced, GridSearchCV): 배깅 앙상블
- HistGradientBoosting (balanced, GridSearchCV): 부스팅 앙상블
하이퍼파라미터는 Train 8,000건 안의 5-fold CV(scoring=roc_auc)로만 고르고, Test 2,000건은 마지막 평가에 한 번만 쓴다.

실행: uv run python src/steps/run_classification.py
→ logs/classification.log, figures/clf_*.png, results/classification.json, models/*.joblib
"""

import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from threadpoolctl import threadpool_limits
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_curve
from sklearn.model_selection import GridSearchCV, cross_val_score, cross_validate
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣어 common을 부른다
from common.baseline import predict_frame, rule_hits
from common.config import FEATURE_KO, FEATURES, MODEL_DIR, REG_TARGET, RESULT_DIR, SEED
from common.data import cv_splitter, load_data, split_data
from common.metrics import clf_metrics
from common.preprocess import make_pipeline
from common.utils import Logger, df_to_markdown, save_fig

# GridSearchCV 탐색 공간: 파라미터당 후보 5개 이하, 총 조합 100개 이하 (명세 가이드)
GRIDS = {
    "Logistic Regression (balanced)": (
        LogisticRegression(class_weight="balanced", max_iter=2000),
        {"model__C": [0.001, 0.01, 0.1, 1, 10]},
    ),
    "Decision Tree (balanced, 튜닝)": (
        DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
        {"model__max_depth": [3, 4, 6, 8, None], "model__min_samples_leaf": [1, 10, 30, 100]},
    ),
    "Random Forest (balanced, 튜닝)": (
        RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1),
        {
            "model__n_estimators": [100, 300],
            "model__max_depth": [4, 6, 8, 12, None],
            "model__min_samples_leaf": [1, 10, 30],
            "model__max_features": ["sqrt", None],
        },
    ),
    "HistGradientBoosting (balanced, 튜닝)": (
        HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED),
        {
            "model__learning_rate": [0.03, 0.1],
            "model__max_depth": [2, 3, None],
            "model__max_iter": [100, 300],
            "model__l2_regularization": [0.0, 1.0],
        },
    ),
}


def n_combos(grid):
    return int(np.prod([len(v) for v in grid.values()]))


def main():
    log = Logger("classification.log")
    df = load_data()
    X_train, X_test, yr_train, yr_test, y_train, y_test = split_data(df)
    cv = cv_splitter(stratified=True)
    log(f"Train {len(X_train):,}건 (연체 {int(y_train.sum())}건), Test {len(X_test):,}건 (연체 {int(y_test.sum())}건)")
    log(f"입력 변수: {FEATURES} (credit_score 제외: is_overdue가 credit_score로 만들어져 정답 누수)")
    log("")

    models, cv_auc, search_info = {}, {}, {}

    # 1) 불균형 처리 없는 로지스틱 회귀 (비교 기준)
    lr_plain = make_pipeline(LogisticRegression(max_iter=2000))
    models["Logistic Regression (불균형 처리 없음)"] = lr_plain

    # 2) SMOTE: imblearn Pipeline이라 fold의 학습 부분에만 합성 샘플을 만든다
    lr_smote = make_pipeline(LogisticRegression(max_iter=2000), sampler=SMOTE(random_state=SEED))
    models["Logistic Regression (SMOTE)"] = lr_smote

    for name in list(models):
        scores = cross_val_score(models[name], X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        cv_auc[name] = (scores.mean(), scores.std())
        models[name].fit(X_train, y_train)

    # 3) GridSearchCV로 튜닝하는 모델들
    log("=== GridSearchCV (5-fold, scoring=roc_auc, Train에서만) ===")
    for name, (est, grid) in GRIDS.items():
        t0 = time.time()
        gs = GridSearchCV(make_pipeline(est), grid, cv=cv, scoring="roc_auc", n_jobs=-1)
        gs.fit(X_train, y_train)
        sec = time.time() - t0
        i = gs.best_index_
        cv_auc[name] = (gs.best_score_, gs.cv_results_["std_test_score"][i])
        models[name] = gs.best_estimator_
        params = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
        search_info[name] = {"combos": n_combos(grid), "best_params": params, "seconds": sec}
        log(f"{name}: 조합 {n_combos(grid)}개 × 5 fold, {sec:.1f}초")
        log(f"  최적 파라미터 {params}, CV AUC {gs.best_score_:.4f} ± {cv_auc[name][1]:.4f}")
    log("")

    # 단일 트리 vs 랜덤 포레스트: fold별 AUC 흔들림(분산) 비교
    log("=== 같은 깊이 제한에서 단일 트리 vs 랜덤 포레스트 (5-fold CV AUC) ===")
    rf_params = search_info["Random Forest (balanced, 튜닝)"]["best_params"]
    variance_rows = []
    for depth in [6, None]:
        tree = make_pipeline(DecisionTreeClassifier(class_weight="balanced", max_depth=depth, random_state=SEED))
        forest = make_pipeline(RandomForestClassifier(class_weight="balanced", max_depth=depth,
                                                      n_estimators=300, random_state=SEED, n_jobs=-1))
        for label, m in [("트리 1그루", tree), ("포레스트 300그루", forest)]:
            res = cross_validate(m, X_train, y_train, cv=cv, scoring="roc_auc", return_train_score=True, n_jobs=-1)
            variance_rows.append({"max_depth": str(depth), "모델": label,
                                  "Train AUC": res["train_score"].mean(), "CV AUC": res["test_score"].mean(),
                                  "CV AUC 표준편차": res["test_score"].std()})
            log(f"max_depth={str(depth):5s} {label:10s} Train AUC {res['train_score'].mean():.4f}, "
                f"CV AUC {res['test_score'].mean():.4f} ± {res['test_score'].std():.4f}")
    log("")

    # Test 평가
    rows, probas = {}, {}
    pred_base = predict_frame(X_test)
    score_base = X_test.apply(rule_hits, axis=1)
    rows["규칙 기반 베이스라인 (규칙 6개)"] = clf_metrics(y_test, pred_base, score=score_base)
    for name, m in models.items():
        p = m.predict_proba(X_test)[:, 1]        # 연체 확률 0~1
        probas[name] = p
        rows[name] = clf_metrics(y_test, (p >= 0.5).astype(int), score=p)
        rows[name]["CV AUC (Train 5-fold)"] = cv_auc[name][0]

    # 참고: 회귀 모델의 점수로 분류하기 (credit_score를 '학습 정답'으로만 쓰고 입력에는 안 쓴다)
    ridge = make_pipeline(Ridge(alpha=1.0)).fit(X_train, yr_train)
    cut = yr_train.quantile(0.15)
    s_test = ridge.predict(X_test)
    rows["참고: Ridge 점수 < Train 하위 15% 점수"] = clf_metrics(y_test, (s_test < cut).astype(int), score=-s_test)

    table = pd.DataFrame(rows).T
    table.index.name = "모델"
    log("=== Test Set 성능 비교 (2,000건, 확률 모델은 임계값 0.5) ===")
    log("AUC: 베이스라인은 '걸린 규칙 수(0~6)', ML은 연체 확률로 계산")
    log(df_to_markdown(table, ".4f"))
    log("")

    # 혼동 행렬 숫자
    log("=== 혼동 행렬 (행: 실제 0/1, 열: 예측 0/1) ===")
    cm_targets = {"규칙 기반 베이스라인 (규칙 6개)": pred_base}
    for name in probas:
        cm_targets[name] = (probas[name] >= 0.5).astype(int)
    cms = {}
    for name, pred in cm_targets.items():
        cm = confusion_matrix(y_test, pred)
        cms[name] = cm.tolist()
        tn, fp, fn, tp = cm.ravel()
        log(f"{name}: TN {tn}, FP {fp}, FN {fn}, TP {tp}")
    log("")

    # 이론상 한계: 생성 코드가 credit_score < 292인 고객 중 약 20%를 무작위로 정상(0)으로 둔다.
    q = df[REG_TARGET].quantile(0.15)
    oracle = (df.loc[X_test.index, REG_TARGET] < q).astype(int)
    m_oracle = clf_metrics(y_test, oracle)
    log("=== 참고: 진짜 credit_score를 알 때의 한계 (정답 생성 규칙 그대로) ===")
    log(f"credit_score < {q:.0f} → 연체: Precision {m_oracle['Precision']:.4f}, Recall {m_oracle['Recall']:.4f}, "
        f"F1 {m_oracle['F1-Score']:.4f}, Accuracy {m_oracle['Accuracy']:.4f}")
    log("→ 정답 생성 과정의 무작위(80%) 때문에 어떤 모델도 Precision을 약 0.8 넘게 올리기 어렵다.")
    log("")

    # 최종 모델 선택: Train CV AUC가 가장 높은 모델 (Test는 보지 않고 고른다)
    final_name = max(cv_auc, key=lambda k: cv_auc[k][0])
    log(f"=== 최종 모델 (Train CV AUC 최고): {final_name} ===")
    log(f"CV AUC {cv_auc[final_name][0]:.4f}, Test AUC {rows[final_name]['AUC']:.4f}, Test F1 {rows[final_name]['F1-Score']:.4f}")
    base = rows["규칙 기반 베이스라인 (규칙 6개)"]
    for name in dict.fromkeys([final_name, "Logistic Regression (balanced)", "Random Forest (balanced, 튜닝)",
                               "HistGradientBoosting (balanced, 튜닝)"]):
        r = rows[name]
        log(f"{name} vs 베이스라인: F1 {base['F1-Score']:.4f} → {r['F1-Score']:.4f} "
            f"({(r['F1-Score'] / base['F1-Score'] - 1) * 100:+.1f}%), "
            f"AUC {base['AUC']:.4f} → {r['AUC']:.4f} ({(r['AUC'] / base['AUC'] - 1) * 100:+.1f}%)")
    log("")

    # 연체 확률 출력 예시
    log("=== 연체 확률 출력 예시 (Test 앞 8명, 최종 모델과 RF) ===")
    ex = X_test.head(8).copy()
    ex["실제"] = y_test.head(8).values
    ex["P(연체) 최종"] = probas[final_name][:8].round(3)
    ex["P(연체) RF"] = probas["Random Forest (balanced, 튜닝)"][:8].round(3)
    log(ex.to_string())
    log(f"확률 범위: 최종 모델 {probas[final_name].min():.4f} ~ {probas[final_name].max():.4f}")
    log("")

    # 예측 속도 (실제 서비스 관점)
    log("=== 예측 속도 (이 컴퓨터 기준, 학습 제외, CPU 스레드 1개로 고정) ===")
    one = X_test.head(1)
    speed = {}
    for name in ["Logistic Regression (balanced)", "Decision Tree (balanced, 튜닝)",
                 "Random Forest (balanced, 튜닝)", "HistGradientBoosting (balanced, 튜닝)"]:
        m = clone(models[name]).set_params(**({"model__n_jobs": 1} if "Random" in name else {}))
        m.fit(X_train, y_train)
        with threadpool_limits(1):
            m.predict_proba(one)
            ts = []
            for _ in range(100):
                t0 = time.perf_counter()
                m.predict_proba(one)
                ts.append(time.perf_counter() - t0)
            bs = []
            for _ in range(5):
                t0 = time.perf_counter()
                m.predict_proba(X_test)
                bs.append(time.perf_counter() - t0)
            batch = float(np.median(bs))
        speed[name] = {"one_ms": float(np.median(ts) * 1000), "batch_2000_ms": batch * 1000}
        log(f"{name:40s} 1명 {np.median(ts) * 1000:7.2f} ms, 2,000명 {batch * 1000:8.1f} ms")
    log("")

    # 특징 중요도 (RF): 불순도 기반 + 순열 중요도(Test, AUC 감소량)
    rf = models["Random Forest (balanced, 튜닝)"]
    imp = pd.Series(rf[-1].feature_importances_, index=rf[0].get_feature_names_out())
    perm = permutation_importance(rf, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=SEED, n_jobs=-1)
    perm_s = pd.Series(perm.importances_mean, index=FEATURES)
    perm_sd = pd.Series(perm.importances_std, index=FEATURES)
    log("=== Random Forest 특징 중요도 ===")
    fi = pd.DataFrame({"불순도 감소(MDI)": imp, "순열 중요도(AUC 감소)": perm_s, "순열 표준편차": perm_sd})
    fi = fi.sort_values("불순도 감소(MDI)", ascending=False)
    fi.index.name = "변수"
    log(df_to_markdown(fi, ".4f"))
    log("")

    # 저장 (A5-2에서 재사용)
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(rf, MODEL_DIR / "overdue_rf.joblib", compress=3)
    joblib.dump(models[final_name], MODEL_DIR / "overdue_final.joblib", compress=3)
    meta = {
        "sklearn_version": sklearn.__version__,
        "features": FEATURES,
        "excluded_from_input": ["credit_score", "is_overdue"],
        "split": {"test_size": 0.2, "random_state": SEED, "stratify": "is_overdue"},
        "test_index": [int(i) for i in X_test.index],
        "models": {
            "overdue_rf.joblib": {"name": "Random Forest (balanced, 튜닝)", "params": rf_params,
                                  "cv_auc": cv_auc["Random Forest (balanced, 튜닝)"][0],
                                  "test_auc": rows["Random Forest (balanced, 튜닝)"]["AUC"]},
            "overdue_final.joblib": {"name": final_name, "cv_auc": cv_auc[final_name][0],
                                     "test_auc": rows[final_name]["AUC"]},
            "credit_score_ridge.joblib": {"name": "Ridge (회귀, run_regression.py)"},
        },
    }
    with open(MODEL_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=float)
    for p in sorted(MODEL_DIR.glob("*.joblib")):
        log(f"저장: models/{p.name} ({p.stat().st_size / 1024:.0f} KB)")
    log.close()

    RESULT_DIR.mkdir(exist_ok=True)
    with open(RESULT_DIR / "classification.json", "w", encoding="utf-8") as f:
        json.dump({"table": table.reset_index().to_dict(orient="records"),
                   "cv_auc": {k: list(v) for k, v in cv_auc.items()}, "search": search_info,
                   "tree_vs_forest": variance_rows, "confusion": cms, "oracle": m_oracle,
                   "final_model": final_name, "speed": speed,
                   "importance": fi.reset_index().to_dict(orient="records")},
                  f, ensure_ascii=False, indent=2, default=float)

    # 그림 1: 혼동 행렬
    show = ["규칙 기반 베이스라인 (규칙 6개)", "Logistic Regression (불균형 처리 없음)",
            "Logistic Regression (SMOTE)", "Logistic Regression (balanced)", "Random Forest (balanced, 튜닝)"]
    fig, axes = plt.subplots(1, 5, figsize=(25, 4.6))
    fig.subplots_adjust(wspace=0.4)
    for ax, name in zip(axes, show):
        ConfusionMatrixDisplay(np.array(cms[name]), display_labels=["정상 0", "연체 1"]).plot(
            ax=ax, colorbar=False, cmap="Blues", values_format="d")
        r = rows[name]
        ax.set_title(f"{name}\nRecall {r['Recall']:.2f}, Precision {r['Precision']:.2f}, F1 {r['F1-Score']:.2f}", fontsize=10)
        ax.set_xlabel("예측")
        ax.set_ylabel("실제")
    save_fig(fig, "clf_confusion_matrix.png")

    # 그림 2: ROC 곡선
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    for name, p in probas.items():
        fpr_m, tpr_m, _ = roc_curve(y_test, p)
        ax.plot(fpr_m, tpr_m, label=f"{name} (AUC {rows[name]['AUC']:.3f})")
    fpr, tpr, _ = roc_curve(y_test, score_base)
    ax.plot(fpr, tpr, "k:", marker="s", ms=4,
            label=f"규칙 기반 (걸린 규칙 수, AUC {rows['규칙 기반 베이스라인 (규칙 6개)']['AUC']:.3f})")
    ax.plot([0, 1], [0, 1], color="gray", lw=0.8, ls="--", label="무작위 (AUC 0.5)")
    ax.set_xlabel("False Positive Rate (정상인데 연체로 본 비율)")
    ax.set_ylabel("True Positive Rate = Recall")
    ax.set_title("ROC 곡선 (Test 2,000건)")
    ax.legend(fontsize=7.5, loc="lower right")
    save_fig(fig, "clf_roc_curve.png")

    # 그림 3: 특징 중요도
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    fig.subplots_adjust(wspace=0.4)
    order = fi.index[::-1]
    axes[0].barh([FEATURE_KO[c] for c in order], fi.loc[order, "불순도 감소(MDI)"], color="#4C72B0")
    axes[0].set_title("Random Forest 불순도 기반 중요도 (Train)")
    axes[1].barh([FEATURE_KO[c] for c in order], fi.loc[order, "순열 중요도(AUC 감소)"],
                 xerr=fi.loc[order, "순열 표준편차"], color="#DD8452")
    axes[1].set_title("순열 중요도: 변수를 섞었을 때 Test AUC 감소량")
    for ax in axes:
        ax.grid(axis="x", alpha=0.3)
    save_fig(fig, "clf_feature_importance.png")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:   # 데이터나 앞 단계 결과가 없을 때: traceback 대신 할 일을 알려 준다
        raise SystemExit(f"오류: {e}\n저장소 맨 위에서 `uv run python src/run_all.py`로 앞 단계부터 실행하세요.")
