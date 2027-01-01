"""보너스 1, 3: 직접 만든 파생변수 Transformer의 효과, Learning Curve.

보너스 1: FinanceFeatureEngineer(파생변수 3개 + 범주형 age_group)를 Pipeline 맨 앞에 넣었을 때와 뺐을 때를
         같은 5-fold CV(Train 안)로 비교한다.
보너스 3: Train 크기를 5% → 100%로 늘리며 학습 점수와 검증 점수가 어떻게 변하는지 그린다.

실행: uv run python src/steps/run_bonus.py (run_classification.py 다음) → logs/bonus.log, figures/bonus_learning_curve.png
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import cross_val_score, learning_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣어 common을 부른다
from common.config import RESULT_DIR, SEED
from common.data import cv_splitter, load_data, split_data
from common.preprocess import make_pipeline
from common.utils import Logger, save_fig

SIZES = [0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0]


def rf_from_search():
    """run_classification.py가 고른 RF 하이퍼파라미터를 그대로 쓴다."""
    res = json.load(open(RESULT_DIR / "classification.json", encoding="utf-8"))
    params = res["search"]["Random Forest (balanced, 튜닝)"]["best_params"]
    return RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1, **params), params


def main():
    log = Logger("bonus.log")
    df = load_data()
    X_train, _, yr_train, _, y_train, _ = split_data(df)
    cv_c, cv_r = cv_splitter(True), cv_splitter(False)
    rf, rf_params = rf_from_search()
    out = {"engineer": {}, "learning_curve": {}}

    log("=== 보너스 1. 파생변수 Transformer 있음/없음 (Train 5-fold CV) ===")
    cases = [
        ("Logistic Regression (balanced)", LogisticRegression(class_weight="balanced", C=0.01, max_iter=2000), cv_c, "roc_auc", y_train),
        ("Random Forest (튜닝 파라미터)", rf, cv_c, "roc_auc", y_train),
        ("Ridge 회귀 (alpha=1)", Ridge(alpha=1.0), cv_r, "neg_root_mean_squared_error", yr_train),
    ]
    for name, est, cv, scoring, y in cases:
        res = {}
        for eng in [False, True]:
            s = cross_val_score(make_pipeline(est, engineer=eng), X_train, y, cv=cv, scoring=scoring, n_jobs=-1)
            if scoring.startswith("neg_"):
                s = -s
            res["with" if eng else "without"] = (s.mean(), s.std())
        metric = "AUC" if scoring == "roc_auc" else "RMSE"
        log(f"{name:32s} {metric}: 원본 6개 {res['without'][0]:.4f} ± {res['without'][1]:.4f} → "
            f"파생변수 추가 {res['with'][0]:.4f} ± {res['with'][1]:.4f} (차이 {res['with'][0] - res['without'][0]:+.4f})")
        out["engineer"][name] = {"metric": metric, **{k: list(v) for k, v in res.items()}}
    log("")

    log("=== 보너스 3. Learning Curve (Train 안 5-fold, 학습 크기 = 학습 fold 6,400건의 비율) ===")
    curves = [
        ("Logistic Regression (balanced)", LogisticRegression(class_weight="balanced", C=0.01, max_iter=2000), cv_c, "roc_auc", y_train, "AUC"),
        ("Random Forest (튜닝)", rf, cv_c, "roc_auc", y_train, "AUC"),
        ("Ridge 회귀 (alpha=1)", Ridge(alpha=1.0), cv_r, "neg_root_mean_squared_error", yr_train, "RMSE"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    for ax, (name, est, cv, scoring, y, metric) in zip(axes, curves):
        sizes, tr, va = learning_curve(make_pipeline(est), X_train, y, cv=cv, scoring=scoring,
                                       train_sizes=SIZES, n_jobs=-1, shuffle=True, random_state=SEED)
        if scoring.startswith("neg_"):
            tr, va = -tr, -va
        log(f"[{name}] {metric}")
        for n, a, b, sb in zip(sizes, tr.mean(1), va.mean(1), va.std(1)):
            log(f"  학습 {n:5d}건: 학습 {a:.4f}, 검증 {b:.4f} ± {sb:.4f}, 차이 {a - b:+.4f}")
        out["learning_curve"][name] = {"sizes": sizes.tolist(), "train": tr.mean(1).tolist(),
                                       "valid": va.mean(1).tolist(), "valid_std": va.std(1).tolist()}
        ax.plot(sizes, tr.mean(1), "o-", label="학습(Train) 점수")
        ax.plot(sizes, va.mean(1), "s-", label="검증(Validation) 점수")
        ax.fill_between(sizes, va.mean(1) - va.std(1), va.mean(1) + va.std(1), alpha=0.2, color="C1")
        ax.set_xlabel("학습 데이터 크기 (건)")
        ax.set_ylabel(metric + (" (낮을수록 좋음)" if metric == "RMSE" else " (높을수록 좋음)"))
        ax.set_title(name)
        ax.grid(alpha=0.3)
        ax.legend()
    save_fig(fig, "bonus_learning_curve.png")
    log(f"\nRF 파라미터(run_classification.py의 GridSearchCV 결과): {rf_params}")
    log.close()

    with open(RESULT_DIR / "bonus.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:   # 데이터나 앞 단계 결과가 없을 때: traceback 대신 할 일을 알려 준다
        raise SystemExit(f"오류: {e}\n저장소 맨 위에서 `uv run python src/run_all.py`로 앞 단계부터 실행하세요.")
