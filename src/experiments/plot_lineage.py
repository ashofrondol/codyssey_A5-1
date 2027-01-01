"""신용 평가와 표 데이터 분류 계보 그림 (데이터·학습 없이 그림만 그린다).

uv run python src/experiments/plot_lineage.py
→ figures/credit_lineage.png, logs/plot_lineage.log

연도와 이름은 docs/07_terms_and_papers.md "관련 논문"과 docs/05_lineage.md에서
원문(또는 서지 정보)으로 확인한 것만 넣었다. 빨간 테두리 + 굵은 글씨가 이 과제가 쓰는 기술이다.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣어 common을 부른다
from common.utils import Logger, pick_fonts, save_fig

HL = "#c62828"      # 이 과제가 쓰는 기술 (강조색)
BASE = "#555555"    # 그 밖의 방법
BENCH = "#1f5fa8"   # 비교 연구(벤치마크)

# 한글 굵은 글씨가 있는 글꼴을 앞에 둔다(AppleGothic에는 굵은 글씨가 없다).
plt.rcParams["font.family"] = pick_fonts("Arial", "Apple SD Gothic Neo", "AppleGothic", "NanumGothic")

# 가로 위치는 연도 순서대로 놓은 칸 번호다(연도 비례가 아님). 정확한 연도는 상자 안 숫자를 본다.
# 갈래(세로 위치). 위에서 아래로.
LANES = {
    "rule": ("① 전문가 규칙", 5.0),
    "stat": ("② 통계 스코어카드\n(선형 모델)", 3.9),
    "tree": ("③ 트리·앙상블", 2.8),
    "eval": ("④ 불균형·비용·평가", 1.7),
    "deep": ("⑤ 표 데이터 딥러닝과\n비교 연구", 0.6),
}
UP, DN = 0.26, -0.26   # 한 칸에 상자가 둘일 때 위/아래

# (키, 갈래, 칸, 세로 조정, 글자, 종류)  종류: hl=이 과제, base=그 밖, bench=비교 연구
NODES = [
    ("rule", "rule", 0, 0.0, "if-else 규칙 6개\n(사람이 정한 기준)\n= 베이스라인", "hl"),
    ("durand", "stat", 1, 0.0, "Durand 1941\n판별함수로 좋은/\n나쁜 대출 구분", "base"),
    ("cox", "stat", 2, 0.0, "Cox 1958\n로지스틱 회귀\n= 최종 모델", "hl"),
    ("ridge", "stat", 3, 0.0, "Hoerl & Kennard\n1970 Ridge", "hl"),
    ("lasso", "stat", 6, 0.0, "Tibshirani 1996\nLasso", "hl"),
    ("lessmann", "stat", 10, 0.0, "Lessmann 외 2015\n신용평가 분류기\n41개 비교", "bench"),
    ("cart", "tree", 4, 0.0, "Breiman 외 1984\nCART 결정 트리", "hl"),
    ("bag", "tree", 6, UP, "Breiman 1996\n배깅", "base"),
    ("rf", "tree", 7, UP, "Breiman 2001\nRandom Forest", "hl"),
    ("gbm", "tree", 7, DN, "Friedman 2001\n그래디언트 부스팅", "hl"),
    ("xgb", "tree", 10, DN, "Chen & Guestrin\n2016 XGBoost\n(비교 실험)", "hl"),
    ("lgbm", "tree", 11, UP, "Ke 외 2017\nLightGBM\n(HGB가 이 방식)", "hl"),
    ("catb", "tree", 11, DN, "Prokhorenkova 외\n2018 CatBoost", "base"),
    ("cv", "eval", 5, 0.0, "Kohavi 1995\n층화 k-fold CV", "hl"),
    ("elkan", "eval", 7, 0.0, "Elkan 2001\n비용 기준 임계값", "hl"),
    ("smote", "eval", 8, 0.0, "Chawla 외 2002\nSMOTE", "hl"),
    ("roc", "eval", 9, UP, "Fawcett 2006\nROC·AUC", "hl"),
    ("strobl", "eval", 9, DN, "Strobl 외 2007\n트리 중요도 치우침", "base"),
    ("tabnet", "deep", 11, 0.0, "Arik & Pfister\n2019 TabNet", "base"),
    ("ftt", "deep", 12, DN, "Gorishniy 외 2021\nFT-Transformer", "base"),
    ("szb", "deep", 12, UP, "Shwartz-Ziv &\nArmon 2021", "bench"),
    ("grin", "deep", 13, UP, "Grinsztajn 외 2022\n트리가 여전히 강함", "bench"),
    ("tabpfn", "deep", 13, DN, "Hollmann 외 2023\nTabPFN", "base"),
]

# (from, to, 실선 여부)  실선 = 앞 방법을 직접 고치거나 넓힘, 점선 = 생각을 물려받거나 비교함
EDGES = [
    ("rule", "durand", False),
    ("durand", "cox", False),
    ("cox", "ridge", False),
    ("ridge", "lasso", True),
    ("lasso", "lessmann", False),
    ("cart", "bag", True),
    ("bag", "rf", True),
    ("cart", "gbm", True),
    ("gbm", "xgb", True),
    ("xgb", "lgbm", False),
    ("xgb", "catb", False),
    ("rf", "lessmann", False),
    ("cv", "elkan", False),
    ("tabnet", "ftt", False),
    ("xgb", "szb", False),
    ("szb", "grin", False),
    ("ftt", "tabpfn", False),
]

ERAS = [(0, 3, "1930~1970년대: 사람의 규칙 → 통계 공식"),
        (4, 9, "1980~2000년대: 트리·앙상블, 불균형·비용 처리"),
        (10, 13, "2010~2020년대: 부스팅 라이브러리, 딥러닝, 비교 연구")]

BOX_W, BOX_H = 0.88, 0.44


def main():
    log = Logger("plot_lineage.log")
    fig, ax = plt.subplots(figsize=(20, 9.5))
    pos = {}
    for key, lane, slot, dy, text, kind in NODES:
        x, y = float(slot), LANES[lane][1] + dy
        pos[key] = (x, y)
        if kind == "skip":
            continue
        color = {"hl": HL, "base": BASE, "bench": BENCH}[kind]
        face = {"hl": "#fdecea", "base": "#f4f4f4", "bench": "#e8f0fa"}[kind]
        ax.add_patch(FancyBboxPatch(
            (x - BOX_W / 2, y - BOX_H / 2), BOX_W, BOX_H,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            linewidth=2.2 if kind == "hl" else 1.0,
            edgecolor=color, facecolor=face, zorder=3))
        ax.text(x, y, text, ha="center", va="center", fontsize=7.9,
                fontweight="bold" if kind == "hl" else "normal",
                color=HL if kind == "hl" else "#222222", zorder=4, linespacing=1.15)
        log(f"[{ {'hl': '이 과제', 'base': '그 밖', 'bench': '비교 연구'}[kind] }] {text.replace(chr(10), ' ')}")

    for a, b, solid in EDGES:
        (x1, y1), (x2, y2) = pos[a], pos[b]
        # 상자 가장자리에서 시작·끝나도록 조금 줄인다
        if abs(y2 - y1) < 0.05:
            x1s, x2s, y1s, y2s = x1 + BOX_W / 2, x2 - BOX_W / 2, y1, y2
        else:
            x1s, x2s = x1, x2
            y1s = y1 - BOX_H / 2 if y2 < y1 else y1 + BOX_H / 2
            y2s = y2 + BOX_H / 2 if y2 < y1 else y2 - BOX_H / 2
        ax.annotate("", xy=(x2s, y2s), xytext=(x1s, y1s),
                    arrowprops=dict(arrowstyle="-|>", color="#777777", lw=1.1,
                                    linestyle="-" if solid else (0, (4, 3)),
                                    shrinkA=1, shrinkB=1), zorder=2)

    # 갈래 이름과 가로 띠
    x_left, x_right = -0.6, 13.6
    for i, (name, y) in enumerate(LANES.values()):
        ax.axhspan(y - 0.55, y + 0.55, color="#fafafa" if i % 2 else "#f0f0f0", zorder=0)
        ax.text(x_left - 0.1, y, name, ha="right", va="center", fontsize=10, fontweight="bold")

    # 시대 구분 (가로 위치는 연도 순서일 뿐 연도에 비례하지 않는다)
    for s0, s1, label in ERAS:
        ax.annotate("", xy=(s1 + 0.45, 5.72), xytext=(s0 - 0.45, 5.72),
                    arrowprops=dict(arrowstyle="<->", color="#888888", lw=1.0))
        ax.text((s0 + s1) / 2, 5.80, label, ha="center", va="bottom", fontsize=9.5, color="#333333")
        if s0 > 0:
            ax.axvline(s0 - 0.5, color="#bbbbbb", lw=0.8, ls=":", zorder=1)
    ax.set_xlim(x_left, x_right)
    ax.set_ylim(0.0, 6.1)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ["top", "right", "left", "bottom"]:
        ax.spines[s].set_visible(False)
    ax.text((x_left + x_right) / 2, -0.05,
            "가로 위치는 발표 순서다(연도에 비례하지 않음). 정확한 연도는 상자 안 숫자를 본다.",
            ha="center", va="top", fontsize=9, color="#555555")
    ax.set_title("신용 평가와 표 데이터 분류의 계보: 이 과제의 방법은 어디쯤인가\n"
                 "빨간 굵은 글씨 = 이 과제가 쓰는 기술, 파란 상자 = 방법끼리 비교한 연구, "
                 "실선 = 직접 고치거나 넓힘, 점선 = 생각을 물려받거나 비교함", fontsize=12)
    path = save_fig(fig, "credit_lineage.png")
    log(f"저장: {path.name}")
    log.close()


if __name__ == "__main__":
    main()
