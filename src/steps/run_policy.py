"""4단계: 임계값(threshold)과 승인/보류/거절 정책.

모델은 연체 확률만 낸다. "몇 % 이상이면 거절할까"는 비즈니스가 정한다.
- 미탐(FN, 연체자를 승인) 비용: 빌려준 돈을 잃는다 → 비용 5로 가정
- 오탐(FP, 정상 고객을 거절) 비용: 받을 수 있던 이자 수익을 잃는다 → 비용 1로 가정
임계값은 Train의 5-fold 교차검증 예측(OOF, out-of-fold)으로 정하고, Test에는 정해진 값을 적용만 한다.
(Test를 보고 임계값을 고르면 그것도 데이터 누수다.)

정책 3구간
- 승인: P(연체) < t_low   (Train OOF 기준 연체자의 95% 이상이 이 구간 밖에 있도록 = Recall 95%)
- 거절: P(연체) ≥ t_high  (Train OOF 기준 거절한 사람 중 70% 이상이 실제 연체 = Precision 70%)
- 보류: 그 사이 → 심사역이 서류를 더 보고 사람이 결정

실행: uv run python src/steps/run_policy.py (run_classification.py 다음) → logs/policy.log, figures/policy_threshold.png, models/policy.json
"""

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣어 common을 부른다
from common.config import MODEL_DIR, RESULT_DIR
from common.data import cv_splitter, load_data, split_data
from common.metrics import clf_metrics
from common.utils import Logger, save_fig

COST_FN = 5.0   # 연체자를 승인했을 때
COST_FP = 1.0   # 정상 고객을 거절했을 때
TARGET_RECALL = 0.95
TARGET_PRECISION = 0.70


def cost_at(y, p, t):
    tn, fp, fn, tp = confusion_matrix(y, (p >= t).astype(int), labels=[0, 1]).ravel()
    return COST_FN * fn + COST_FP * fp, (tn, fp, fn, tp)


def main():
    log = Logger("policy.log")
    meta = json.load(open(MODEL_DIR / "metadata.json", encoding="utf-8"))
    model_name = meta["models"]["overdue_final.joblib"]["name"]
    model = joblib.load(MODEL_DIR / "overdue_final.joblib")
    df = load_data()
    X_train, X_test, _, _, y_train, y_test = split_data(df)
    log(f"모델: {model_name} (models/overdue_final.joblib)")
    log(f"비용 가정: 미탐(FN) {COST_FN:g}, 오탐(FP) {COST_FP:g}")
    log("")

    # Train OOF 확률: 각 고객을 '그 고객을 학습에 안 쓴 모델'로 예측한 확률
    oof = cross_val_predict(clone(model), X_train, y_train, cv=cv_splitter(), method="predict_proba", n_jobs=-1)[:, 1]
    p_test = model.predict_proba(X_test)[:, 1]

    grid = np.round(np.arange(0.02, 0.99, 0.01), 2)
    costs = np.array([cost_at(y_train, oof, t)[0] for t in grid])
    t_cost = float(grid[costs.argmin()])
    log("=== 1. 비용 최소 임계값 (Train OOF로 결정) ===")
    log(f"Train OOF 비용 최소 임계값: {t_cost:.2f} (OOF 비용 {costs.min():.0f}, 임계값 0.5일 때 {cost_at(y_train, oof, 0.5)[0]:.0f})")
    rows = {}
    for label, t in [("임계값 0.5", 0.5), (f"비용 최소 {t_cost:.2f}", t_cost)]:
        c, (tn, fp, fn, tp) = cost_at(y_test, p_test, t)
        m = clf_metrics(y_test, (p_test >= t).astype(int), score=p_test)
        rows[label] = {"threshold": t, "cost": c, "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp), **m}
        log(f"[Test] {label}: 비용 {c:.0f} (FN {fn}×{COST_FN:g} + FP {fp}×{COST_FP:g}), "
            f"Recall {m['Recall']:.4f}, Precision {m['Precision']:.4f}, F1 {m['F1-Score']:.4f}, Accuracy {m['Accuracy']:.4f}")
    log("")

    # 3구간 정책
    recall_at = lambda t: ((oof >= t) & (y_train == 1)).sum() / (y_train == 1).sum()
    prec_at = lambda t: ((oof >= t) & (y_train == 1)).sum() / max((oof >= t).sum(), 1)
    t_low = float(max(t for t in grid if recall_at(t) >= TARGET_RECALL))
    t_high = float(min((t for t in grid if prec_at(t) >= TARGET_PRECISION and t >= t_low), default=grid[-1]))  # 목표를 못 채우면 가장 높은 후보
    log("=== 2. 승인/보류/거절 3구간 (임계값은 Train OOF로 결정) ===")
    log(f"t_low  = {t_low:.2f}: 이 값 미만은 승인 (Train OOF Recall {recall_at(t_low):.3f} ≥ {TARGET_RECALL})")
    log(f"t_high = {t_high:.2f}: 이 값 이상은 거절 (Train OOF Precision {prec_at(t_high):.3f} ≥ {TARGET_PRECISION})")
    bands = np.where(p_test < t_low, "승인", np.where(p_test >= t_high, "거절", "보류"))
    band_rows = {}
    log("[Test 2,000건에 적용]")
    for b in ["승인", "보류", "거절"]:
        mask = bands == b
        n, d = int(mask.sum()), int(y_test[mask].sum())
        band_rows[b] = {"count": n, "share": n / len(bands), "overdue": d, "overdue_rate": d / max(n, 1)}
        log(f"{b}: {n:5d}명 ({n / len(bands) * 100:5.1f}%), 그중 실제 연체 {d:3d}명 (연체율 {d / max(n, 1) * 100:5.1f}%)")
    log(f"전체 연체자 {int(y_test.sum())}명 중 승인 구간으로 새어 나간 사람: {band_rows['승인']['overdue']}명")
    log.close()

    policy = {"model": "overdue_final.joblib", "model_name": model_name,
              "cost_fn": COST_FN, "cost_fp": COST_FP, "t_cost": t_cost,
              "t_low": t_low, "t_high": t_high,
              "rule": "P<t_low 승인, t_low<=P<t_high 보류, P>=t_high 거절"}
    with open(MODEL_DIR / "policy.json", "w", encoding="utf-8") as f:
        json.dump(policy, f, ensure_ascii=False, indent=2)
    RESULT_DIR.mkdir(exist_ok=True)
    with open(RESULT_DIR / "policy.json", "w", encoding="utf-8") as f:
        json.dump({**policy, "test_thresholds": rows, "test_bands": band_rows}, f, ensure_ascii=False, indent=2, default=float)

    # 그림: 왼쪽 비용 곡선, 오른쪽 Precision/Recall과 3구간
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    ax = axes[0]
    ax.plot(grid, costs, color="#C44E52")
    ax.axvline(t_cost, color="k", ls="--", lw=1)
    ax.axvline(0.5, color="gray", ls=":", lw=1)
    ax.text(t_cost + 0.01, costs.max() * 0.9, f"비용 최소 {t_cost:.2f}")
    ax.text(0.49, costs.max() * 0.75, "기본값 0.5", color="gray", ha="right")
    ax.set_xlabel("임계값 (P(연체) ≥ 임계값 → 거절)")
    ax.set_ylabel(f"Train OOF 총비용 (FN×{COST_FN:g} + FP×{COST_FP:g})")
    ax.set_title("임계값별 비용")
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(grid, [recall_at(t) for t in grid], label="Recall (연체자 중 잡아낸 비율)")
    ax.plot(grid, [prec_at(t) for t in grid], label="Precision (거절자 중 실제 연체 비율)")
    ax.axvspan(0, t_low, color="#55A868", alpha=0.15, label=f"승인 (< {t_low:.2f})")
    ax.axvspan(t_low, t_high, color="#CCB974", alpha=0.25, label="보류")
    ax.axvspan(t_high, 1, color="#C44E52", alpha=0.15, label=f"거절 (≥ {t_high:.2f})")
    ax.set_xlim(0, 1)
    ax.set_xlabel("P(연체)")
    ax.set_title("Train OOF 기준 Precision·Recall과 정책 구간")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    ax.grid(alpha=0.3)
    save_fig(fig, "policy_threshold.png")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:   # 데이터나 앞 단계 결과가 없을 때: traceback 대신 할 일을 알려 준다
        raise SystemExit(f"오류: {e}\n저장소 맨 위에서 `uv run python src/run_all.py`로 앞 단계부터 실행하세요.")
