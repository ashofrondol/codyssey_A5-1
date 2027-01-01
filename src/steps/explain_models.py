"""모델 구조와 동작 원리: 고객 한 명의 실제 입력이 각 모델 안에서 어떻게 숫자로 바뀌는지 따라간다.

- 전처리: 원본 값 → 빈 값 대치(SimpleImputer) → 표준화(StandardScaler)
- Ridge 회귀: 계수 × 표준화 값의 합 + 절편 = 예상 신용 점수
- 로지스틱 회귀: 같은 가중합 z → 시그모이드 1/(1+e^-z) → 임계값 → 승인/보류/거절
- 결정 트리: 질문(분기)을 따라 내려가 도착한 잎의 연체 비율
- Random Forest: 트리 300그루가 각자 낸 확률의 평균
- HistGradientBoosting: 얕은 트리를 100번 더해 가며 점수를 고친다

학습은 새로 하지 않는다. 최종 모델, RF, Ridge는 models/*.joblib을 읽고,
저장하지 않은 결정 트리와 HistGradientBoosting은 run_classification.py가 고른 파라미터
(results/classification.json)로 같은 Train에서 다시 학습한 뒤 Test AUC가 같은지 확인한다.

실행: uv run python src/steps/explain_models.py (run_classification.py, run_policy.py 다음)
     → logs/explain_models.log, figures/explain_*.png
"""

import copy
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.tree import DecisionTreeClassifier, plot_tree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣어 common을 부른다
from common.config import FEATURE_KO, FEATURES, MODEL_DIR, RESULT_DIR, SEED
from common.data import load_data, split_data
from common.preprocess import make_pipeline
from common.utils import Logger, save_fig

CUSTOMER_ID = 3220   # Test에 있는 고객 한 명 (59세, 연 소득 4,095만원, 부채 비율 0.60, 6개월 연체 2회, 실제 연체)
KO = [FEATURE_KO[f] for f in FEATURES]


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def main():
    log = Logger("explain_models.log")
    df = load_data()
    X_train, X_test, yr_train, yr_test, y_train, y_test = split_data(df)
    x = X_test.loc[[CUSTOMER_ID]]
    log(f"=== 따라갈 고객: Test 행 {CUSTOMER_ID} (실제 연체 {int(y_test.loc[CUSTOMER_ID])}, 실제 신용 점수 {yr_test.loc[CUSTOMER_ID]:.0f}) ===")
    log(x.to_string())
    log("")

    final = joblib.load(MODEL_DIR / "overdue_final.joblib")
    rf = joblib.load(MODEL_DIR / "overdue_rf.joblib")
    ridge = joblib.load(MODEL_DIR / "credit_score_ridge.joblib")
    policy = json.load(open(MODEL_DIR / "policy.json", encoding="utf-8"))
    search = json.load(open(RESULT_DIR / "classification.json", encoding="utf-8"))["search"]
    table = {r["모델"]: r for r in json.load(open(RESULT_DIR / "classification.json", encoding="utf-8"))["table"]}

    # ---------------------------------------------------------------- 1. 전처리
    prep = final.named_steps["prep"]
    num = prep.named_transformers_["num"]
    imp, sc = num.named_steps["imputer"], num.named_steps["scaler"]
    x_imp = imp.transform(x)[0]
    x_sc = prep.transform(x)[0]
    log("=== 1. 전처리 (Train에서 배운 값으로 변환만 한다) ===")
    log(f"{'변수':18s} {'원본':>9s} {'대치 후':>9s} {'Train 평균':>11s} {'Train 표준편차':>13s} {'표준화 값':>9s}")
    for j, f in enumerate(FEATURES):
        log(f"{f:18s} {x.values[0, j]:9.2f} {x_imp[j]:9.2f} {sc.mean_[j]:11.4f} {sc.scale_[j]:13.4f} {x_sc[j]:9.4f}")
    log("표준화 값 = (대치 후 값 − Train 평균) ÷ Train 표준편차. 빈 값이 없어서 대치는 값을 바꾸지 않았다.")
    log("")

    # ---------------------------------------------------------------- 2. Ridge
    r_prep, r_model = ridge.named_steps["prep"], ridge.named_steps["model"]
    r_sc = r_prep.transform(x)[0]
    r_contrib = r_model.coef_ * r_sc
    r_pred = r_model.intercept_ + r_contrib.sum()
    log("=== 2. Ridge 회귀: 예상 신용 점수 = 절편 + Σ(계수 × 표준화 값) ===")
    for f, c, v, k in zip(FEATURES, r_model.coef_, r_sc, r_contrib):
        log(f"{f:18s} 계수 {c:8.2f} × 표준화 값 {v:7.4f} = {k:8.2f}")
    log(f"절편 {r_model.intercept_:.2f} + 합 {r_contrib.sum():.2f} = {r_pred:.2f}  (ridge.predict: {ridge.predict(x)[0]:.2f})")
    log("")

    # ---------------------------------------------------------------- 3. 로지스틱 회귀
    lr = final.named_steps["model"]
    contrib = lr.coef_[0] * x_sc
    z = lr.intercept_[0] + contrib.sum()
    p = sigmoid(z)
    band = "승인" if p < policy["t_low"] else ("거절" if p >= policy["t_high"] else "보류")
    log("=== 3. 로지스틱 회귀 (최종 모델): z = 절편 + Σ(계수 × 표준화 값) → P = 1 / (1 + e^-z) ===")
    for f, c, v, k in zip(FEATURES, lr.coef_[0], x_sc, contrib):
        log(f"{f:18s} 계수 {c:8.4f} × 표준화 값 {v:7.4f} = {k:8.4f}")
    log(f"z = 절편 {lr.intercept_[0]:.4f} + 합 {contrib.sum():.4f} = {z:.4f}")
    log(f"P(연체) = 1 / (1 + e^-{z:.4f}) = {p:.4f}  (predict_proba: {final.predict_proba(x)[0, 1]:.4f})")
    log(f"정책: 승인 < {policy['t_low']} ≤ 보류 < {policy['t_high']} ≤ 거절 → {band}")
    log("")

    # ---------------------------------------------------------------- 4. 결정 트리
    dt_params = search["Decision Tree (balanced, 튜닝)"]["best_params"]
    dt_pipe = make_pipeline(DecisionTreeClassifier(class_weight="balanced", random_state=SEED, **dt_params)).fit(X_train, y_train)
    dt = dt_pipe.named_steps["model"]
    dt_sc = dt_pipe.named_steps["prep"].named_transformers_["num"].named_steps["scaler"]
    dt_auc = roc_auc_score(y_test, dt_pipe.predict_proba(X_test)[:, 1])
    log(f"=== 4. 결정 트리 ({dt_params}) ===")
    log(f"Test AUC {dt_auc:.4f} (run_classification.py 결과 {table['Decision Tree (balanced, 튜닝)']['AUC']:.4f})")
    # 트리는 표준화 값으로 질문한다. 사람이 읽기 쉽게 기준값을 원래 단위로 되돌려 보인다: 원래 값 = 표준화 값 × 표준편차 + 평균
    t = dt.tree_
    x_dt = dt_pipe.named_steps["prep"].transform(x)[0]
    node = 0
    path, path_ko = [], []
    while t.children_left[node] != -1:
        j = t.feature[node]
        f = FEATURES[j]
        thr_raw = t.threshold[node] * dt_sc.scale_[j] + dt_sc.mean_[j]
        go_left = x_dt[j] <= t.threshold[node]
        path.append(f"{f} = {x[f].values[0]:g} {'≤' if go_left else '>'} {thr_raw:.6g} → {'왼쪽' if go_left else '오른쪽'}")
        path_ko.append(f"{FEATURE_KO[f]} {x[f].values[0]:g} {'≤' if go_left else '>'} {thr_raw:.6g}")
        node = t.children_left[node] if go_left else t.children_right[node]
    leaf_p = dt_pipe.predict_proba(x)[0, 1]
    for i, s in enumerate(path, 1):
        log(f"  {i}단계: {s}")
    n_leaf = int(t.n_node_samples[node])
    log(f"  도착한 잎: Train 고객 {n_leaf}명이 모인 곳, P(연체) = {leaf_p:.4f} (class_weight로 연체를 무겁게 센 비율)")
    log(f"  트리 전체: 깊이 {dt.get_depth()}, 잎 {dt.get_n_leaves()}개")
    log("")
    # 그림용 복사본: 기준값만 원래 단위로 바꾼다 (예측에는 쓰지 않는다)
    dt_plot = copy.deepcopy(dt)
    thr = dt_plot.tree_.threshold
    feat = dt_plot.tree_.feature
    inner = feat >= 0
    thr[inner] = thr[inner] * dt_sc.scale_[feat[inner]] + dt_sc.mean_[feat[inner]]

    # ---------------------------------------------------------------- 5. Random Forest
    forest = rf.named_steps["model"]
    x_rf = rf.named_steps["prep"].transform(x)
    tree_p = np.array([est.predict_proba(x_rf)[0, 1] for est in forest.estimators_])
    log(f"=== 5. Random Forest: 트리 {len(tree_p)}그루의 확률 평균 ===")
    log(f"트리별 P(연체): 최소 {tree_p.min():.4f}, 중앙값 {np.median(tree_p):.4f}, 최대 {tree_p.max():.4f}, "
        f"0.5 이상이라고 본 트리 {int((tree_p >= 0.5).sum())}그루")
    log(f"평균 {tree_p.mean():.4f} = rf.predict_proba {rf.predict_proba(x)[0, 1]:.4f}")
    log("")

    # ---------------------------------------------------------------- 6. HistGradientBoosting
    hgb_params = search["HistGradientBoosting (balanced, 튜닝)"]["best_params"]
    hgb = make_pipeline(HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED, **hgb_params)).fit(X_train, y_train)
    hgb_auc = roc_auc_score(y_test, hgb.predict_proba(X_test)[:, 1])
    h = hgb.named_steps["model"]
    Xtr_t, Xte_t = hgb.named_steps["prep"].transform(X_train), hgb.named_steps["prep"].transform(X_test)
    x_h = hgb.named_steps["prep"].transform(x)
    raw = np.array([s[0] for s in h.staged_decision_function(x_h)])
    tr_loss = [log_loss(y_train, pp[:, 1]) for pp in h.staged_predict_proba(Xtr_t)]
    te_loss = [log_loss(y_test, pp[:, 1]) for pp in h.staged_predict_proba(Xte_t)]
    log(f"=== 6. HistGradientBoosting ({hgb_params}) ===")
    log(f"Test AUC {hgb_auc:.4f} (run_classification.py 결과 {table['HistGradientBoosting (balanced, 튜닝)']['AUC']:.4f})")
    log("점수(log-odds) = 시작값 + 트리1 + 트리2 + ... 각 트리는 앞까지의 오차를 줄이는 방향으로 learning_rate 0.1만큼만 더한다.")
    for k in [1, 2, 3, 5, 10, 20, 50, 100]:
        log(f"  트리 {k:3d}개 후: 점수 {raw[k - 1]:7.4f}, P(연체) {sigmoid(raw[k - 1]):.4f}, "
            f"Train log loss {tr_loss[k - 1]:.4f}, Test log loss {te_loss[k - 1]:.4f}")
    log(f"  최종 predict_proba: {hgb.predict_proba(x)[0, 1]:.4f}")
    log("  (log loss는 class_weight 없이 잰 값이다. balanced로 학습해 확률이 위로 치우쳐 있어 값 자체는 크다. 줄어드는 모양을 본다)")
    log.close()

    # ================================================================ 그림
    # 그림 1: 전처리
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.axis("off")
    cols = ["변수", "원본 값", "대치 후\n(SimpleImputer)", "Train 평균", "Train 표준편차", "표준화 값\n(StandardScaler)"]
    cells = [[KO[j], f"{x.values[0, j]:g}", f"{x_imp[j]:g}", f"{sc.mean_[j]:.2f}", f"{sc.scale_[j]:.2f}", f"{x_sc[j]:+.3f}"]
             for j in range(len(FEATURES))]
    tb = ax.table(cellText=cells, colLabels=cols, loc="center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(10)
    tb.scale(1, 2.1)
    for k in range(len(cols)):
        tb[0, k].set_facecolor("#DDE6F2")
    for r in range(1, len(FEATURES) + 1):
        tb[r, 5].set_facecolor("#FCE8D5")
    ax.set_title(f"전처리 Pipeline: 고객 {CUSTOMER_ID}의 값이 바뀌는 과정\n"
                 "ColumnTransformer가 숫자 열 6개를 골라 → 빈 값 대치 → (값 - Train 평균) ÷ Train 표준편차", fontsize=11)
    save_fig(fig, "explain_preprocess.png")

    # 그림 2: 선형 모델 (Ridge 회귀, 로지스틱 회귀)
    fig, axes = plt.subplots(1, 3, figsize=(19, 5))
    fig.subplots_adjust(wspace=0.45)
    ax = axes[0]
    order = np.arange(len(FEATURES))[::-1]
    colors = ["#55A868" if v >= 0 else "#C44E52" for v in r_contrib[order]]
    ax.barh([KO[i] for i in order], r_contrib[order], color=colors)
    for yy, v in enumerate(r_contrib[order]):
        ax.annotate(f"{v:+.1f}", (v, yy), xytext=(5 if v >= 0 else -5, 0), textcoords="offset points",
                    va="center", ha="left" if v >= 0 else "right", fontsize=9)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_title(f"Ridge 회귀: 계수 × 표준화 값\n절편 {r_model.intercept_:.1f} + 합 {r_contrib.sum():+.1f} = 예상 점수 {r_pred:.1f}", fontsize=10)
    ax.set_xlabel("신용 점수에 더해지는 양")
    lim = np.abs(r_contrib).max() * 1.5
    ax.set_xlim(-lim, lim)

    ax = axes[1]
    colors = ["#C44E52" if v >= 0 else "#55A868" for v in contrib[order]]
    ax.barh([KO[i] for i in order], contrib[order], color=colors)
    for yy, v in enumerate(contrib[order]):
        ax.annotate(f"{v:+.2f}", (v, yy), xytext=(5 if v >= 0 else -5, 0), textcoords="offset points",
                    va="center", ha="left" if v >= 0 else "right", fontsize=9)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_title(f"로지스틱 회귀 1단계: 계수 × 표준화 값\n절편 {lr.intercept_[0]:.2f} + 합 {contrib.sum():+.2f} = z {z:.2f}", fontsize=10)
    ax.set_xlabel("z에 더해지는 양 (+는 연체 쪽)")
    lim = np.abs(contrib).max() * 1.6
    ax.set_xlim(-lim, lim)

    ax = axes[2]
    zz = np.linspace(-6, 6, 300)
    ax.axhspan(0, policy["t_low"], color="#55A868", alpha=0.12, label=f"승인 (P < {policy['t_low']})")
    ax.axhspan(policy["t_low"], policy["t_high"], color="#CCB974", alpha=0.2, label="보류")
    ax.axhspan(policy["t_high"], 1, color="#C44E52", alpha=0.12, label=f"거절 (P ≥ {policy['t_high']})")
    ax.plot(zz, sigmoid(zz), color="#4C72B0", lw=2, label="P = 1 / (1 + e^-z)")
    ax.plot([z], [p], "ko", ms=8)
    ax.annotate(f"고객 {CUSTOMER_ID}\nz = {z:.2f} → P = {p:.3f}\n→ {band}", (z, p), xytext=(-5.5, 0.55), fontsize=9,
                arrowprops=dict(arrowstyle="->"))
    ax.set_xlabel("z (가중합)")
    ax.set_ylabel("P(연체)")
    ax.set_ylim(0, 1)
    ax.set_title("로지스틱 회귀 2단계: 시그모이드 → 임계값 → 정책", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    save_fig(fig, "explain_linear.png")

    # 그림 3: 결정 트리 (위쪽 3단계)
    fig, ax = plt.subplots(figsize=(20, 7.5))
    plot_tree(dt_plot, max_depth=2, feature_names=KO, class_names=["정상", "연체"], filled=True, impurity=False,
              proportion=True, rounded=True, fontsize=9, ax=ax)
    ax.set_title(f"결정 트리 위쪽 3단계 (전체 깊이 {dt.get_depth()}, 잎 {dt.get_n_leaves()}개, 기준값은 원래 단위로 표시)\n"
                 f"고객 {CUSTOMER_ID}의 경로: " + " → ".join(path_ko[:3]) + f" → ... ({len(path_ko)}단계 뒤 잎, P(연체) {leaf_p:.3f})", fontsize=11)
    save_fig(fig, "explain_tree.png")

    # 그림 4: Random Forest
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(tree_p, bins=np.linspace(0, 1, 21), color="#4C72B0", edgecolor="white")
    ax.axvline(tree_p.mean(), color="#C44E52", lw=2, label=f"평균 = 최종 확률 {tree_p.mean():.3f}")
    ax.set_xlabel("트리 한 그루가 낸 P(연체)")
    ax.set_ylabel("트리 수")
    ax.set_title(f"Random Forest: 고객 {CUSTOMER_ID}에 대해 트리 {len(tree_p)}그루가 낸 확률\n"
                 f"한 그루는 {tree_p.min():.2f}~{tree_p.max():.2f}로 흔들리지만, 평균은 안정적이다", fontsize=10)
    ax.legend()
    save_fig(fig, "explain_forest.png")

    # 그림 5: HistGradientBoosting
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    fig.subplots_adjust(wspace=0.3)
    steps = np.arange(1, len(raw) + 1)
    ax = axes[0]
    ax.plot(steps, sigmoid(raw), color="#C44E52", lw=2)
    ax.axhline(0.5, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("더한 트리 수")
    ax.set_ylabel("P(연체)")
    ax.set_ylim(0, 1)
    ax.set_title(f"고객 {CUSTOMER_ID}: 트리를 더할수록 확률이 고쳐진다\n"
                 f"트리 1개 {sigmoid(raw[0]):.3f} → 10개 {sigmoid(raw[9]):.3f} → 100개 {sigmoid(raw[-1]):.3f}", fontsize=10)
    ax = axes[1]
    ax.plot(steps, tr_loss, label="Train")
    ax.plot(steps, te_loss, label="Test")
    ax.set_xlabel("더한 트리 수")
    ax.set_ylabel("log loss (작을수록 좋음)")
    ax.set_title("전체 고객: 트리를 더할수록 오차가 줄어든다", fontsize=10)
    ax.legend()
    save_fig(fig, "explain_boosting.png")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:   # 데이터나 앞 단계 결과가 없을 때: traceback 대신 할 일을 알려 준다
        raise SystemExit(f"오류: {e}\n저장소 맨 위에서 `uv run python src/run_all.py`로 앞 단계부터 실행하세요.")
