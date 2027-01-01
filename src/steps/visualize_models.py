"""모델이 배워 가는 과정을 그림으로 보여 준다: 같은 고객 지도 위에서 모델마다 경계를 어떻게 그리나.

- 지도: 가로 연 소득, 세로 부채 비율. 연체 횟수는 0~3회 네 장으로 나누고, 나머지 변수는 고객 3220의 값으로 고정한다.
- 바탕색: 그 자리의 고객에게 모델이 실제로 내는 P(연체). 점: Test 고객.
- 단계: 로지스틱 회귀는 고친 횟수, 결정 트리는 깊이, Random Forest와 HistGradientBoosting은 트리 수.

모델은 explain_models.py와 같다. 로지스틱 회귀의 중간 단계만 경사 하강(학습률 1)으로 따로 계산하고,
마지막 단계의 확률이 저장한 모델과 같은지 확인한다.

실행: uv run python src/steps/visualize_models.py (explain_models.py 다음)
     → docs/model_visual.html, figures/explain_learning_map.png, figures/explain_first_question.png
"""

import base64
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣어 common을 부른다
from common.baseline import RULES, rule_based_predict
from common.config import FEATURE_KO, FEATURES, MODEL_DIR, RESULT_DIR, ROOT, SEED
from common.data import load_data, split_data
from common.preprocess import make_pipeline
from common.utils import save_fig

CUSTOMER_ID = 3220
INCOME = np.linspace(1000, 9000, 65)   # 지도의 가로 칸 가운데 값 (만원)
DEBT = np.linspace(0, 1, 41)           # 지도의 세로 칸 가운데 값
OVERDUES = [0, 1, 2, 3]
LR_STEPS = [0, 1, 3, 10, 30, 100, 500]
DT_DEPTHS = [1, 2, 3, 4, 5, 6]
RF_TREES = [1, 3, 10, 30, 100, 300]
HGB_TREES = [1, 5, 10, 20, 50, 100]
CMAP = LinearSegmentedColormap.from_list("risk", ["#2f6fbd", "#f4f3ef", "#c0392b"])


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def grid_frame(x):
    """지도의 모든 칸을 고객 표로 만든다. 순서: 연체 횟수 → 부채 비율 → 연 소득."""
    od, debt, inc = np.meshgrid(OVERDUES, DEBT, INCOME, indexing="ij")
    g = pd.DataFrame({f: np.full(od.size, x[f].values[0]) for f in FEATURES})
    g["annual_income"], g["debt_ratio"], g["overdue_count_6m"] = inc.ravel(), debt.ravel(), od.ravel()
    return g


def train_logistic(Z, y, C, steps):
    """경사 하강(학습률 1)으로 학습하며 steps번째의 (계수, 절편, 가중 log loss)를 기록한다."""
    n = len(y)
    w_row = np.where(y == 1, n / (2 * (y == 1).sum()), n / (2 * (y == 0).sum()))   # class_weight="balanced"
    w, b, out = np.zeros(Z.shape[1]), 0.0, []
    for t in range(max(steps) + 1):
        p = sigmoid(Z @ w + b)
        if t in steps:
            loss = -np.mean(w_row * np.log(np.where(y == 1, p, 1 - p)))
            out.append((w.copy(), b, loss))
        err = w_row * (p - y)
        w = w - (Z.T @ err / n + w / (C * n))
        b = b - err.mean()
    return out


def first_question(X, y, bins):
    """연 소득 한 변수로 나눌 때, 기준값마다 두 칸의 (가중) 연체 비율과 불순도를 구한다."""
    w = np.where(y == 1, len(y) / (2 * (y == 1).sum()), len(y) / (2 * (y == 0).sum()))
    inc, rows = X["annual_income"].to_numpy(), []
    for t in bins:
        left, parts = inc <= t, []
        for m in (left, ~left):
            p = (w * y)[m].sum() / w[m].sum()
            parts.append((int(m.sum()), int(y[m].sum()), float(p), float(1 - p**2 - (1 - p) ** 2), float(w[m].sum())))
        g = sum(a[3] * a[4] for a in parts) / sum(a[4] for a in parts)
        rows.append({"t": float(t), "left": parts[0][:4], "right": parts[1][:4], "gini": float(g)})
    return rows


def main():
    X_train, X_test, _, _, y_train, y_test = split_data(load_data())
    y_tr = y_train.to_numpy()
    x = X_test.loc[[CUSTOMER_ID]]
    final = joblib.load(MODEL_DIR / "overdue_final.joblib")
    rf = joblib.load(MODEL_DIR / "overdue_rf.joblib")
    policy = json.loads((MODEL_DIR / "policy.json").read_text(encoding="utf-8"))
    search = json.loads((RESULT_DIR / "classification.json").read_text(encoding="utf-8"))["search"]
    prep = final.named_steps["prep"]
    grid = grid_frame(x)
    both = pd.concat([grid, x])   # 맨 끝 줄이 고객 3220
    Zb = prep.transform(both)
    stages = {}                   # 모델 → 단계마다 (지도 확률, 고객 확률)

    # 로지스틱 회귀
    hist = train_logistic(prep.transform(X_train), y_tr, final.named_steps["model"].C, LR_STEPS)
    stages["lr"] = [sigmoid(Zb @ w + b) for w, b, _ in hist]
    assert abs(stages["lr"][-1][-1] - final.predict_proba(x)[0, 1]) < 1e-3, "경사 하강의 끝이 저장한 모델과 다르다"

    # 결정 트리: 깊이 d까지만 키운 트리 (질문을 위에서부터 정하므로 위쪽 질문은 깊이 6 트리와 같다)
    params = search["Decision Tree (balanced, 튜닝)"]["best_params"]
    trees = [make_pipeline(DecisionTreeClassifier(class_weight="balanced", random_state=SEED, **{**params, "max_depth": d}))
             .fit(X_train, y_train) for d in DT_DEPTHS]
    stages["dt"] = [m.predict_proba(both)[:, 1] for m in trees]
    t = trees[-1].named_steps["model"].tree_
    x_sc, node, path = prep.transform(x)[0], 0, []
    sc = prep.named_transformers_["num"].named_steps["scaler"]
    while t.children_left[node] != -1:
        j = t.feature[node]
        yes = bool(x_sc[j] <= t.threshold[node])
        thr = float(t.threshold[node] * sc.scale_[j] + sc.mean_[j])
        node = t.children_left[node] if yes else t.children_right[node]
        path.append({"q": FEATURE_KO[FEATURES[j]], "thr": thr, "v": float(x[FEATURES[j]].values[0]), "yes": yes,
                     "n": int(t.n_node_samples[node]), "p": float(t.value[node][0][1] / t.value[node][0].sum())})
    assert abs(path[-1]["p"] - stages["dt"][-1][-1]) < 1e-9, "깊이 6 트리의 경로와 예측이 다르다"

    # Random Forest: 앞에서부터 k그루의 평균
    Zrf = rf.named_steps["prep"].transform(both)
    each = np.array([e.predict_proba(Zrf)[:, 1] for e in rf.named_steps["model"].estimators_])
    stages["rf"] = [each[:k].mean(axis=0) for k in RF_TREES]
    assert abs(stages["rf"][-1][-1] - rf.predict_proba(x)[0, 1]) < 1e-9

    # HistGradientBoosting: 트리 k개를 더한 뒤
    hgb = make_pipeline(HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED,
                        **search["HistGradientBoosting (balanced, 튜닝)"]["best_params"])).fit(X_train, y_train)
    staged = [p[:, 1] for p in hgb.named_steps["model"].staged_predict_proba(hgb.named_steps["prep"].transform(both))]
    stages["hgb"] = [staged[k - 1] for k in HGB_TREES]

    rule = both.apply(rule_based_predict, axis=1).to_numpy(dtype=float)
    first = first_question(X_train, y_tr, np.arange(1500, 8001, 50))
    shape = (len(OVERDUES), len(DEBT), len(INCOME))
    dots = X_test.assign(y=y_test)
    dots = dots[dots["annual_income"].between(INCOME[0], INCOME[-1])]

    # ------------------------------------------------------------ 웹 페이지
    def pack(p):
        return base64.b64encode(np.round(p[:-1] * 200).astype(np.uint8).tobytes()).decode()

    rng = np.random.default_rng(SEED)
    shown = {}
    for c in OVERDUES:
        d = dots[dots["overdue_count_6m"] == c]
        pick = d if len(d) <= 260 else d.iloc[np.sort(rng.choice(len(d), 260, replace=False))]
        shown[c] = {"total": len(d), "pts": [[round(float(a)), round(float(b), 3), int(k)]
                                             for a, b, k in zip(pick["annual_income"], pick["debt_ratio"], pick["y"])]}
    edges = np.arange(1000, 9001, 250)
    inc = X_train["annual_income"]
    data = {
        "nx": len(INCOME), "ny": len(DEBT), "dots": shown, "policy": policy,
        "customer": {FEATURE_KO[f]: float(x[f].values[0]) for f in FEATURES}, "features": [FEATURE_KO[f] for f in FEATURES],
        "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "xsc": x_sc.tolist(), "rules": RULES,
        "maps": {"rule": [pack(rule)], **{k: [pack(p) for p in v] for k, v in stages.items()}},
        "p": {"rule": [float(rule[-1])], **{k: [float(p[-1]) for p in v] for k, v in stages.items()}},
        "steps": {"rule": [0], "lr": LR_STEPS, "dt": DT_DEPTHS, "rf": RF_TREES, "hgb": HGB_TREES},
        "lr": [{"w": w.tolist(), "b": float(b), "loss": float(s)} for w, b, s in hist],
        "path": path, "trees": [round(float(v), 4) for v in each[:, -1]], "hgb": [round(float(p[-1]), 4) for p in staged],
        "first": first, "edges": edges.tolist(),
        "hist0": np.histogram(inc[y_tr == 0], edges)[0].tolist(), "hist1": np.histogram(inc[y_tr == 1], edges)[0].tolist(),
    }
    template = (Path(__file__).with_name("model_visual_template.html")).read_text(encoding="utf-8")
    assert template.count("/*DATA*/null") == 1
    out = ROOT / "docs" / "model_visual.html"
    out.write_text(template.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False)), encoding="utf-8")

    # ------------------------------------------------------------ 그림 1: 경계를 그려 가는 과정 (연체 2회 지도)
    rows = [("lr", "로지스틱 회귀", [1, 3, 5, 6], "{}번 고친 뒤", LR_STEPS, "곧은 경계 하나를\n조금씩 돌리고 옮긴다"),
            ("dt", "결정 트리", [0, 1, 2, 5], "질문 {}단계", DT_DEPTHS, "질문할 때마다\n네모로 자른다"),
            ("rf", "Random Forest", [0, 1, 2, 5], "트리 {}그루 평균", RF_TREES, "제각각인 지도를\n겹쳐 평균 낸다"),
            ("hgb", "HistGradientBoosting", [0, 2, 3, 5], "트리 {}개 더함", HGB_TREES, "흐린 지도를\n조금씩 진하게 고친다")]
    c = int(x["overdue_count_6m"].values[0])
    d = dots[dots["overdue_count_6m"] == c]
    fig, axes = plt.subplots(4, 4, figsize=(15, 13.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.17, right=0.9, top=0.9, bottom=0.07, wspace=0.08, hspace=0.24)
    for r, (key, name, picks, label, steps, how) in enumerate(rows):
        for k, i in enumerate(picks):
            ax, p = axes[r, k], stages[key][i]
            z = p[:-1].reshape(shape)[c]
            im = ax.pcolormesh(INCOME, DEBT, z, cmap=CMAP, vmin=0, vmax=1, shading="nearest", rasterized=True)
            if z.min() < 0.5 < z.max():
                ax.contour(INCOME, DEBT, z, levels=[0.5], colors="#1f1e1b", linewidths=1.6)
            for v, mk, fc in ((0, "o", "white"), (1, "^", "#1f1e1b")):
                q = d[d["y"] == v]
                ax.scatter(q["annual_income"], q["debt_ratio"], marker=mk, s=20, c=fc, edgecolors="#1f1e1b", linewidths=0.7)
            ax.plot(x["annual_income"], x["debt_ratio"], "*", ms=19, c="#ffd23f", mec="#1f1e1b", mew=1.2)
            ax.set_title(f"{label.format(steps[i])} · ★ {p[-1]:.2f}", fontsize=12)
            ax.set_xlim(INCOME[0], INCOME[-1])
            ax.set_ylim(0, 1)
            ax.set_xticks([2000, 4000, 6000, 8000])
        axes[r, 0].set_ylabel("부채 비율")
        fig.text(0.012, axes[r, 0].get_position().y0 + 0.09, f"{name}\n\n{how}", fontsize=12, va="center")
    for ax in axes[3]:
        ax.set_xlabel("연 소득 (만원)")
    fig.suptitle("같은 고객 지도에서 모델마다 경계를 그려 가는 과정 (왼쪽 → 오른쪽)\n"
                 f"최근 6개월 연체 {c}회인 고객만 모은 지도. ▲ 실제 연체   ○ 실제 정상   ★ 고객 {CUSTOMER_ID}   검은 선: 확률 0.5", fontsize=14)
    fig.colorbar(im, cax=fig.add_axes([0.92, 0.3, 0.014, 0.4]), label="모델이 답한 P(연체)")
    save_fig(fig, "explain_learning_map.png")

    # ------------------------------------------------------------ 그림 2: 첫 질문 고르기
    best = min(first, key=lambda a: a["gini"])
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.6), sharex=True)
    mid, width = (edges[:-1] + edges[1:]) / 2, 230
    for v, color, name in ((0, "#8fb3dd", "정상"), (1, "#c0392b", "연체")):
        h = np.histogram(inc[y_tr == v], edges)[0]
        axes[0].bar(mid, h / (y_tr == v).sum() * 100, width, color=color, alpha=0.65, label=f"{name} 고객")
    axes[0].set_ylabel("각 무리에서 차지하는 %")
    axes[0].set_title("연체 고객은 연 소득이 낮은 쪽에 몰려 있다", fontsize=12)
    axes[0].legend()
    axes[1].plot([a["t"] for a in first], [a["gini"] for a in first], color="#2f6fbd", lw=2)
    axes[1].plot(best["t"], best["gini"], "o", ms=9, c="#1f1e1b")
    axes[1].annotate(f"가장 낮은 곳 = 첫 질문\n연 소득 약 {best['t']:,.0f} 이하? (불순도 {best['gini']:.3f})", (best["t"], best["gini"]),
                     xytext=(3300, 0.44), fontsize=11, arrowprops=dict(arrowstyle="->"))
    axes[1].set_ylabel("나눈 뒤 섞인 정도 (지니)")
    axes[1].set_xlabel("나누는 기준값: 연 소득 (만원)")
    axes[1].set_title("기준값을 하나씩 옮겨 보며 가장 덜 섞이는 곳을 찾는다", fontsize=12)
    for ax in axes:
        ax.axvline(best["t"], color="#1f1e1b", ls="--", lw=1)
    save_fig(fig, "explain_first_question.png")

    for k, v in data["p"].items():
        print(f"{k:5s}", " ".join(f"{a:.3f}" for a in v))
    print("첫 질문", best, "| 페이지", out.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:   # 데이터나 앞 단계 결과가 없을 때: traceback 대신 할 일을 알려 준다
        raise SystemExit(f"오류: {e}\n저장소 맨 위에서 `uv run python src/run_all.py`로 앞 단계부터 실행하세요.")
