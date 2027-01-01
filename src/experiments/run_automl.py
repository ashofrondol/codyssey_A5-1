"""추가 수행: 직접 만든 작은 AutoML(mini_automl.py)을 돌려 지금의 GridSearchCV 결과와 비교한다.

1. 정답 공식 점수: 데이터를 만든 공식(잡음 제외)을 그대로 쓰면 몇 점인가 → 더 오를 여지가 있는지 본다
2. 분류: 탐색 방법 4가지 × seed 5개, 같은 예산
3. 지금 최종 모델과의 차이 (Test 부트스트랩)
4. 중첩 교차검증: 탐색이 본 CV 점수가 부풀려졌는지 확인
5. 회귀: 같은 도구를 credit_score에 적용
Test는 방법을 고르는 데 쓰지 않는다. 고르는 기준은 끝까지 Train 안의 CV 점수다.

실행: uv run python src/experiments/run_automl.py   (run_classification.py, run_regression.py를 먼저 실행해야 한다)
→ logs/automl.log, results/automl.json, figures/automl_search.png
"""

import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣어 common을 부른다
from common.config import MODEL_DIR, RESULT_DIR, SEED
from common.data import load_data, split_data
from common.utils import Logger, df_to_markdown, save_fig
from mini_automl import SPACES, STRATEGIES, MiniAutoML, _fold, cost, decode

BUDGET = 200                 # 로지스틱 회귀 200번 분량의 비용
SEEDS = [0, 1, 2, 3, 4]
NAMES = {"random": "무작위", "halving": "Successive Halving", "tpe": "TPE (Optuna 방식)",
         "flow2": "FLOW2+ECI (FLAML 방식)"}


def formula_score(X):
    """data_gen.py의 credit_score 식에서 잡음만 뺀 값."""
    return 300 + X["annual_income"] / 100 * 3 - X["overdue_count_6m"] * 50 - X["debt_ratio"] * 100


def rmse(a, b):
    return float(np.sqrt(mean_squared_error(a, b)))


def run_one(task, strategy, seed, X, y, X_test, y_test):
    """탐색 한 번. 여러 개를 동시에 돌리므로 안쪽은 CPU 1개만 쓴다."""
    m = MiniAutoML(task, strategy, BUDGET, seed, n_jobs=1).fit(X, y)
    metric = roc_auc_score if task == "clf" else rmse
    curve, top = [], -np.inf
    for t in m.ev_.trials:
        if t.frac == 1 and t.score > top:
            top = t.score
            curve.append((t.at, abs(top)))
    return {"strategy": strategy, "seed": seed, "configs": len(m.ev_.trials), "by_algo": {a: sum(t.algo == a for t in m.ev_.trials) for a in SPACES[task]}, "full": len(m.ev_.full()),
            "algo": m.best_.algo, "cfg": m.best_.cfg, "cv": abs(m.best_.score), "cv_ens": abs(m.ensemble_score_),
            "test": metric(y_test, m.predict_best(X_test)), "test_ens": metric(y_test, m.predict_ensemble(X_test)),
            "members": [(t.algo, round(float(w), 2)) for t, w, _ in m.members_],
            "best_by_algo": {a: max((t.score for t in m.ev_.full() if t.algo == a), default=None) for a in SPACES[task]},
            "curve": curve}


def summarize(runs):
    d = pd.DataFrame(runs)
    rows = {}
    for s in STRATEGIES:
        g = d[d.strategy == s]
        if len(g):
            rows[NAMES[s]] = {"채점 횟수": f"{g.configs.mean():.0f}", "전체 데이터로": f"{g.full.mean():.0f}", "CV 평균": g.cv.mean(), "CV 최저": g.cv.min(),
                              "CV 최고": g.cv.max(), "고른 모델": ", ".join(f"{a} {n}" for a, n in g.algo.value_counts().items()),
                              "Test 평균": g.test.mean(), "앙상블 CV 평균": g.cv_ens.mean(), "앙상블 Test 평균": g.test_ens.mean()}
    out = pd.DataFrame(rows).T
    out.index.name = "탐색 방법"
    return out


def nested(X, y, strategy="flow2"):
    """바깥 5-fold의 학습 부분에서만 탐색하고, 탐색이 못 본 바깥 검증 부분으로 채점한다."""
    outer = StratifiedKFold(5, shuffle=True, random_state=SEED + 1)

    def one(tr, va):
        m = MiniAutoML("clf", strategy, BUDGET, SEED, n_jobs=1).fit(X.iloc[tr], y.iloc[tr])
        return (m.best_.score, roc_auc_score(y.iloc[va], m.predict_best(X.iloc[va])),
                m.ensemble_score_, roc_auc_score(y.iloc[va], m.predict_ensemble(X.iloc[va])),
                roc_auc_score(y.iloc[va], -formula_score(X.iloc[va])),
                roc_auc_score(y.iloc[tr], -formula_score(X.iloc[tr])))
    return np.array(Parallel(n_jobs=5)(delayed(one)(tr, va) for tr, va in outer.split(X, y)))


def check_cost(log, X, y):
    """비용 단위가 실제 시간과 같은 순서인지 확인한다."""
    rng, rows = np.random.default_rng(SEED), []
    n = len(X)
    tr, va = np.arange(int(n * 0.8)), np.arange(int(n * 0.8), n)
    for algo, space in SPACES["clf"].items():
        for _ in range(6):
            cfg = decode(space, rng.random(len(space)))
            t0 = time.perf_counter()
            _fold("clf", algo, cfg, X, y, tr, va)
            rows.append((algo, cost(algo, cfg), time.perf_counter() - t0))
    d = pd.DataFrame(rows, columns=["algo", "cost", "sec"])
    log("=== 비용 단위 확인 (설정 24개, fold 하나, 시간은 실행마다 달라진다) ===")
    log(f"비용과 실제 시간의 순위 상관(Spearman): {d.cost.corr(d.sec, method='spearman'):.2f}")
    log(df_to_markdown(d.groupby("algo")[["cost", "sec"]].mean(), ".3f"))
    log("")


def main():
    df = load_data()
    X_train, X_test, r_train, r_test, y_train, y_test = split_data(df)
    final_path = MODEL_DIR / "overdue_final.joblib"
    if not final_path.exists() or not (RESULT_DIR / "classification.json").exists():
        raise FileNotFoundError("models/overdue_final.joblib 또는 results/classification.json이 없습니다.")
    final = joblib.load(final_path)
    now = json.loads((RESULT_DIR / "classification.json").read_text(encoding="utf-8"))
    log = Logger("automl.log")

    # 1) 정답 공식
    f_train, f_test = -formula_score(X_train), -formula_score(X_test)
    p_now = final.predict_proba(X_test)[:, 1]
    ceiling = {"train_auc": roc_auc_score(y_train, f_train), "test_auc": roc_auc_score(y_test, f_test),
               "test_rmse": rmse(r_test, -f_test), "now_test_auc": roc_auc_score(y_test, p_now),
               "now_cv_auc": now["cv_auc"][now["final_model"]][0]}
    log("=== 1. 정답 공식 점수: 잡음을 뺀 생성 공식을 그대로 쓰면 ===")
    log(f"공식의 AUC: Train {ceiling['train_auc']:.4f}, Test {ceiling['test_auc']:.4f}")
    log(f"지금 최종 모델({now['final_model']}): CV AUC {ceiling['now_cv_auc']:.4f}, Test AUC {ceiling['now_test_auc']:.4f}")
    log("남은 오차는 생성 코드가 넣은 잡음이라, 입력 6개로는 어떤 모델도 평균적으로 이 점수를 넘을 수 없다.")
    log("(표본이 유한하므로 특정 Test에서는 소수점 넷째 자리에서 앞설 수 있다.)")
    log("")

    check_cost(log, X_train, y_train)

    # 2) 분류
    jobs = [(s, k) for s in STRATEGIES for k in SEEDS]
    runs = Parallel(n_jobs=-2)(delayed(run_one)("clf", s, k, X_train, y_train, X_test, y_test) for s, k in jobs)
    table = summarize(runs)
    log(f"=== 2. 분류: 탐색 방법 비교 (예산 {BUDGET}, seed {len(SEEDS)}개, 5-fold CV AUC) ===")
    log(df_to_markdown(table, ".4f"))
    log("Test 열은 결과 보고용이다. 방법과 모델은 CV로만 고른다.")
    log("")
    log("모델 종류별로 찾은 최고 CV AUC (모든 탐색을 합쳐서)")
    by_algo = {a: max(r["best_by_algo"][a] for r in runs if r["best_by_algo"][a] is not None) for a in SPACES["clf"]}
    for a, v in by_algo.items():
        log(f"  {a:9s} {v:.4f}")
    log("")

    log("모델 종류별 채점 횟수 (seed 5개 평균)")
    log(df_to_markdown(pd.DataFrame({NAMES[s]: pd.DataFrame([r["by_algo"] for r in runs if r["strategy"] == s]).mean()
                                     for s in STRATEGIES}).T.rename_axis("탐색 방법"), ".0f"))
    log("")

    # 3) CV가 가장 높은 실행 하나를 '자동으로 고른 모델'로 삼아 지금 모델과 비교
    pick = max(runs, key=lambda r: r["cv"])
    log("=== 3. 자동으로 고른 모델 vs 지금 최종 모델 ===")
    log(f"CV가 가장 높은 실행: {NAMES[pick['strategy']]} seed {pick['seed']} → {pick['algo']} {pick['cfg']}")
    m = MiniAutoML("clf", pick["strategy"], BUDGET, pick["seed"]).fit(X_train, y_train)
    p_auto, p_ens = m.predict_best(X_test), m.predict_ensemble(X_test)
    d = [roc_auc_score(y_train.iloc[va], m.best_.oof[va]) -
         roc_auc_score(y_train.iloc[va], clone(final).fit(X_train.iloc[tr], y_train.iloc[tr]).predict_proba(X_train.iloc[va])[:, 1])
         for tr, va in m.ev_.folds]
    log(f"같은 fold끼리의 CV 차이 (자동 - 지금): {', '.join(f'{v:+.4f}' for v in d)} | 평균 {np.mean(d):+.5f}")
    yt, rng = y_test.to_numpy(), np.random.default_rng(SEED)
    boot = []
    for _ in range(2000):
        i = rng.integers(0, len(yt), len(yt))
        base = roc_auc_score(yt[i], p_now[i])
        boot.append((base, roc_auc_score(yt[i], p_auto[i]) - base, roc_auc_score(yt[i], p_ens[i]) - base))
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    compare = {}
    for name, cv, p, j in [("지금 최종 모델 (GridSearchCV)", ceiling["now_cv_auc"], p_now, None),
                           ("자동으로 고른 모델 1개", pick["cv"], p_auto, 1),
                           ("자동 앙상블", pick["cv_ens"], p_ens, 2)]:
        a = roc_auc_score(yt, p)
        compare[name] = {"cv": cv, "test": a, "diff_ci": None if j is None else [lo[j], hi[j]]}
        tail = f"(95% 구간 {lo[0]:.4f} ~ {hi[0]:.4f})" if j is None else \
            f"(지금 모델과의 차이 {a - compare['지금 최종 모델 (GridSearchCV)']['test']:+.4f}, 95% 구간 {lo[j]:+.4f} ~ {hi[j]:+.4f})"
        log(f"{name}: CV AUC {cv:.4f}, Test AUC {a:.4f} {tail}")
    log(f"앙상블 구성: {pick['members']}")
    log("")

    # 4) 중첩 교차검증
    n = nested(X_train, y_train)
    mean = n.mean(0)
    log("=== 4. 중첩 교차검증 (FLOW2+ECI, 바깥 5-fold) ===")
    log("바깥 fold는 고객 구성이 달라 쉬운 정도도 다르다. 그래서 같은 고객에게 정답 공식이 받는 점수와의 차이로 비교한다.")
    log(f"{'':14s} {'탐색이 본 CV':>12s} {'처음 보는 고객':>12s}")
    log(f"{'고른 모델 1개':14s} {mean[0]:12.4f} {mean[1]:12.4f}")
    log(f"{'앙상블':14s} {mean[2]:12.4f} {mean[3]:12.4f}")
    log(f"{'정답 공식':14s} {mean[5]:12.4f} {mean[4]:12.4f}")
    gap = {"best_seen": mean[0] - mean[5], "best_new": mean[1] - mean[4],
           "ens_seen": mean[2] - mean[5], "ens_new": mean[3] - mean[4]}
    log(f"공식과의 차이: 고른 모델 {gap['best_seen']:+.4f} → {gap['best_new']:+.4f}, "
        f"앙상블 {gap['ens_seen']:+.4f} → {gap['ens_new']:+.4f}")
    log("")

    # 5) 회귀
    jobs = [(s, k) for s in STRATEGIES for k in SEEDS]
    reg = Parallel(n_jobs=-2)(delayed(run_one)("reg", s, k, X_train, r_train, X_test, r_test) for s, k in jobs)
    rtable = summarize(reg)
    log("=== 5. 회귀: credit_score (RMSE, 작을수록 좋다) ===")
    log(df_to_markdown(rtable, ".3f"))
    now_reg = json.loads((RESULT_DIR / "regression.json").read_text(encoding="utf-8"))["table"]
    ridge = next(r for r in now_reg if r["모델"] == "Ridge" and r["Alpha"] == 1)
    log(f"지금 Ridge(alpha=1): Test RMSE {ridge['RMSE']:.3f}, 정답 공식: Test RMSE {ceiling['test_rmse']:.3f} (생성 코드의 잡음 표준편차 30)")
    log.close()

    RESULT_DIR.mkdir(exist_ok=True)
    with open(RESULT_DIR / "automl.json", "w", encoding="utf-8") as f:
        json.dump({"budget": BUDGET, "ceiling": ceiling, "clf_runs": runs, "best_by_algo": by_algo, "picked": pick,
                   "compare": compare, "fold_diff": d, "nested": gap, "reg_runs": reg, "reg_now_rmse": ridge["RMSE"]},
                  f, ensure_ascii=False, indent=2, default=float)

    # 그림: 비용에 따른 최고 CV 점수 / 방법별 Test 점수
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    grid = np.linspace(1, BUDGET, 300)
    colors = {"random": "#7f7f7f", "halving": "#DD8452", "tpe": "#55A868", "flow2": "#4C72B0"}
    for s in STRATEGIES:
        ys = []
        for r in (r for r in runs if r["strategy"] == s):
            c = np.array(r["curve"])
            k = np.searchsorted(c[:, 0], grid, side="right") - 1
            ys.append(np.where(k >= 0, c[np.maximum(k, 0), 1], np.nan))
        ys = np.array(ys)
        ok = ~np.isnan(ys).any(0)     # seed 5개가 모두 점수를 가진 뒤부터 그린다
        axes[0].plot(grid[ok], ys[:, ok].mean(0), color=colors[s], label=NAMES[s])
        axes[0].fill_between(grid[ok], ys[:, ok].min(0), ys[:, ok].max(0), color=colors[s], alpha=0.12)
    axes[0].axhline(ceiling["now_cv_auc"], color="k", ls="--", lw=1, label="지금 최종 모델의 CV AUC")
    axes[0].set(xlabel=f"쓴 비용 (1 = 로지스틱 회귀 5-fold 한 번, 예산 {BUDGET})", ylabel="그때까지의 최고 CV AUC",
                title="탐색 방법별 진행 (선: seed 5개 평균, 띠: 최저~최고)", ylim=(0.945, 0.955))
    axes[0].legend(fontsize=8, loc="lower right")
    for i, s in enumerate(STRATEGIES):
        g = [r for r in runs if r["strategy"] == s]
        axes[1].scatter([i - 0.1] * len(g), [r["test"] for r in g], color=colors[s], label="고른 모델 1개" if i == 0 else None)
        axes[1].scatter([i + 0.1] * len(g), [r["test_ens"] for r in g], color=colors[s], marker="^",
                        label="앙상블" if i == 0 else None)
    axes[1].axhline(ceiling["test_auc"], color="#C44E52", lw=1, label="정답 공식")
    axes[1].axhline(ceiling["now_test_auc"], color="k", ls="--", lw=1, label="지금 최종 모델")
    axes[1].set_xticks(range(len(STRATEGIES)), [NAMES[s].replace(" (", "\n(") for s in STRATEGIES])
    axes[1].set(ylabel="Test AUC", title="Test 점수 (점 하나 = seed 하나)")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.3)
    save_fig(fig, "automl_search.png")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:
        raise SystemExit(f"오류: {e}\n저장소 맨 위에서 `uv run python src/run_all.py`로 앞 단계부터 실행하세요.")
