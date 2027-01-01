"""0단계: 데이터 살펴보기.

- 행·열 수, 결측치, 타겟 분포(연체 비율)를 확인한다.
- "전부 정상(0)이라고 찍는" 모델의 Accuracy를 계산해, 불균형 데이터에서 Accuracy가 왜 부적절한지 숫자로 보인다.
- 각 변수와 두 타겟의 상관을 본다.

실행: uv run python src/steps/explore_data.py → logs/explore_data.log, figures/data_overview.png
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣어 common을 부른다
from common.config import CLF_TARGET, FEATURE_KO, FEATURES, REG_TARGET, RESULT_DIR
from common.data import load_data, split_data
from common.metrics import clf_metrics
from common.utils import Logger, save_fig


def main():
    log = Logger("explore_data.log")
    df = load_data()
    log("=== 데이터 기본 정보 ===")
    log(f"행 수: {len(df):,}, 열 수: {df.shape[1]} (특성 {len(FEATURES)}개 + 타겟 2개)")
    log(f"결측치 개수: {int(df.isna().sum().sum())}")
    log(f"자료형: {dict(df.dtypes.astype(str))}")
    log("")
    log("=== 요약 통계 ===")
    log(df.describe().T[["mean", "std", "min", "50%", "max"]].round(2).to_string())
    log("")

    pos = int(df[CLF_TARGET].sum())
    rate = df[CLF_TARGET].mean()
    log("=== 분류 타겟 is_overdue ===")
    log(f"연체(1) {pos:,}건, 정상(0) {len(df) - pos:,}건 → 연체 비율 {rate * 100:.2f}%")
    threshold = df[REG_TARGET].quantile(0.15)
    low = df[REG_TARGET] < threshold
    log(f"credit_score 하위 15% 기준값: {threshold:.0f}점 (이 아래인 고객 {int(low.sum()):,}명)")
    log(f"  기준값 아래 고객의 연체 비율: {df.loc[low, CLF_TARGET].mean() * 100:.2f}% (생성 코드: 약 80%만 연체)")
    log(f"  기준값 이상 고객의 연체 수: {int(df.loc[~low, CLF_TARGET].sum())}건")
    log(f"annual_income이 정확히 1,500인 행(생성 코드가 1,500 미만을 1,500으로 바꾼 행): {int((df['annual_income'] == 1500).sum())}건")
    log("")

    X_train, X_test, yr_train, yr_test, yc_train, yc_test = split_data(df)
    log("=== Train/Test 분할 (8:2, stratify=is_overdue, random_state=42) ===")
    log(f"Train {len(X_train):,}건 (연체 {yc_train.mean() * 100:.2f}%), Test {len(X_test):,}건 (연체 {yc_test.mean() * 100:.2f}%)")
    log("")

    log("=== Accuracy의 함정: 모두 '정상(0)'이라고 찍는 모델 (Test Set) ===")
    zeros = np.zeros(len(yc_test), dtype=int)
    m = clf_metrics(yc_test, zeros)
    log(f"Accuracy {m['Accuracy']:.4f}, Precision {m['Precision']:.4f}, Recall {m['Recall']:.4f}, F1 {m['F1-Score']:.4f}, AUC {m['AUC']:.4f}")
    log(f"→ 연체자 {int(yc_test.sum())}명을 한 명도 못 잡는데도 Accuracy는 {m['Accuracy'] * 100:.2f}%")
    log("")

    log("=== 상관계수 (피어슨) ===")
    corr = df[FEATURES + [REG_TARGET, CLF_TARGET]].corr()
    log(corr[[REG_TARGET, CLF_TARGET]].round(3).to_string())
    off = corr.loc[FEATURES, FEATURES].values[~np.eye(len(FEATURES), dtype=bool)]
    log(f"특성끼리 상관계수 절댓값 최대: {np.abs(off).max():.3f}")
    log.close()

    RESULT_DIR.mkdir(exist_ok=True)
    with open(RESULT_DIR / "data_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "n_rows": len(df), "overdue_count": pos, "overdue_rate": rate,
            "score_threshold_q15": float(threshold),
            "income_floor_rows": int((df["annual_income"] == 1500).sum()),
            "all_zero_test": m,
        }, f, ensure_ascii=False, indent=2)

    # 그림: 연체 비율, credit_score 분포, 타겟과의 상관
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    fig.subplots_adjust(wspace=0.45)
    ax = axes[0]
    counts = df[CLF_TARGET].value_counts().sort_index()
    bars = ax.bar(["정상 (0)", "연체 (1)"], counts.values, color=["#4C72B0", "#C44E52"])
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}건\n({v / len(df) * 100:.1f}%)", ha="center", va="bottom")
    ax.set_title("is_overdue 분포 (불균형)")
    ax.set_ylim(0, counts.max() * 1.18)

    ax = axes[1]
    bins = np.arange(50, 700, 10)
    ax.hist(df.loc[df[CLF_TARGET] == 0, REG_TARGET], bins=bins, alpha=0.7, label="정상 (0)", color="#4C72B0")
    ax.hist(df.loc[df[CLF_TARGET] == 1, REG_TARGET], bins=bins, alpha=0.8, label="연체 (1)", color="#C44E52")
    ax.axvline(threshold, color="k", ls="--", lw=1, label=f"하위 15% 기준 {threshold:.0f}점")
    ax.set_xlabel("credit_score")
    ax.set_ylabel("고객 수")
    ax.set_title("신용 점수 분포와 연체 여부")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)   # 범례 자리
    ax.legend(loc="upper right", fontsize=8)

    ax = axes[2]
    y = np.arange(len(FEATURES))
    ax.barh(y - 0.2, corr.loc[FEATURES, REG_TARGET], height=0.4, label="credit_score와 상관", color="#55A868")
    ax.barh(y + 0.2, corr.loc[FEATURES, CLF_TARGET], height=0.4, label="is_overdue와 상관", color="#C44E52")
    ax.set_yticks(y, [FEATURE_KO[c] for c in FEATURES])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_title("변수와 타겟의 상관계수")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    save_fig(fig, "data_overview.png")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:   # 데이터나 앞 단계 결과가 없을 때: traceback 대신 할 일을 알려 준다
        raise SystemExit(f"오류: {e}\n저장소 맨 위에서 `uv run python src/run_all.py`로 앞 단계부터 실행하세요.")
