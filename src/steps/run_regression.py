"""2단계: 신용 점수 예측 (회귀) — Ridge(L2)와 Lasso(L1).

1. Alpha 0.01, 0.1, 1, 10, 100마다 Ridge/Lasso를 Train으로 학습하고 Test로 RMSE, MAE, R²를 잰다.
2. Alpha별 계수(가중치) 변화를 그래프로 그린다. 표준화한 변수의 계수라 서로 크기를 비교할 수 있다.
3. 5-fold CV(GridSearchCV)로 Alpha를 고르고, 고른 모델을 models/에 저장한다.
4. 예측값은 0~1000으로 자른다(np.clip). 명세의 출력 범위와 같다.

실행: uv run python src/steps/run_regression.py → logs/regression.log, figures/regression_*.png, results/regression.json
"""

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, cross_validate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣어 common을 부른다
from common.config import FEATURE_KO, FEATURES, MODEL_DIR, RESULT_DIR
from common.data import cv_splitter, load_data, split_data
from common.metrics import reg_metrics
from common.preprocess import make_pipeline
from common.utils import PLAIN_FORMATTER, Logger, df_to_markdown, save_fig

ALPHAS = [0.01, 0.1, 1, 10, 100]


def predict_score(model, X):
    """신용 점수 예측값을 0~1000 범위로 자른다."""
    return np.clip(model.predict(X), 0, 1000)


def main():
    log = Logger("regression.log")
    df = load_data()
    X_train, X_test, y_train, y_test, _, _ = split_data(df)
    cv = cv_splitter(stratified=False)

    rows, coefs = [], {"Ridge": [], "Lasso": []}
    ols = make_pipeline(LinearRegression()).fit(X_train, y_train)
    m = reg_metrics(y_test, predict_score(ols, X_test))
    rows.append({"모델": "LinearRegression (규제 없음)", "Alpha": "-", **m, "0인 계수": int(np.sum(ols[-1].coef_ == 0))})
    ols_coef = ols[-1].coef_

    for name, cls in [("Ridge", Ridge), ("Lasso", Lasso)]:
        for a in ALPHAS:
            model = cls(alpha=a, max_iter=100_000) if cls is Lasso else cls(alpha=a)
            pipe = make_pipeline(model).fit(X_train, y_train)   # 전처리 fit도 X_train에서만
            pred = predict_score(pipe, X_test)
            m = reg_metrics(y_test, pred)
            coef = pipe[-1].coef_
            coefs[name].append(coef)
            rows.append({"모델": name, "Alpha": a, **m, "0인 계수": int(np.sum(coef == 0))})

    table = pd.DataFrame(rows).set_index("모델")
    log("=== Alpha별 Test 성능 (2,000건, 예측값 0~1000으로 자름) ===")
    log(df_to_markdown(table, ".3f"))
    log("")

    log("=== Alpha별 계수 (표준화한 변수 1 표준편차당 점수 변화) ===")
    for name in ["Ridge", "Lasso"]:
        cdf = pd.DataFrame(coefs[name], index=[f"alpha={a}" for a in ALPHAS], columns=FEATURES).T
        cdf.insert(0, "규제 없음", ols_coef)
        cdf.index.name = name
        log(df_to_markdown(cdf, ".2f"))
        log("")

    # 원래 단위로 되돌린 계수와 생성 공식 비교 (LinearRegression)
    scaler = ols[0].named_transformers_["num"].named_steps["scaler"]
    raw = ols_coef / scaler.scale_
    log("=== 원래 단위 계수 (LinearRegression) vs 생성 공식 ===")
    truth = {"annual_income": 0.03, "overdue_count_6m": -50, "debt_ratio": -100}
    for f, c in zip(FEATURES, raw):
        log(f"{f:18s} 학습 {c:10.4f}   생성 공식 {truth.get(f, 0):>8}")
    log(f"절편(원래 단위): {ols[-1].intercept_ - np.sum(ols_coef * scaler.mean_ / scaler.scale_):.2f}   생성 공식 300")
    log("")

    # 5-fold CV로 Alpha 고르기 (Train 안에서만)
    log("=== 5-fold CV로 Alpha 선택 (Train 8,000건 안에서만) ===")
    best = {}
    for name, cls in [("Ridge", Ridge), ("Lasso", Lasso)]:
        model = cls(max_iter=100_000) if cls is Lasso else cls()
        gs = GridSearchCV(make_pipeline(model), {"model__alpha": ALPHAS}, cv=cv,
                          scoring="neg_root_mean_squared_error", n_jobs=-1)
        gs.fit(X_train, y_train)
        cvres = pd.DataFrame(gs.cv_results_)
        for a, s, sd in zip(ALPHAS, -cvres["mean_test_score"], cvres["std_test_score"]):
            log(f"{name} alpha={a:<6} CV RMSE {s:.3f} ± {sd:.3f}")
        pred = predict_score(gs.best_estimator_, X_test)
        best[name] = {"alpha": gs.best_params_["model__alpha"], "cv_rmse": -gs.best_score_, **reg_metrics(y_test, pred)}
        log(f"→ {name} 최적 alpha={best[name]['alpha']}, Test RMSE {best[name]['RMSE']:.3f}, MAE {best[name]['MAE']:.3f}, R² {best[name]['R2']:.4f}")
        if name == "Ridge":
            best_ridge = gs.best_estimator_
    log("")

    # 0~1000 범위 확인
    raw_pred = best_ridge.predict(X_test)
    log(f"Ridge 예측값 범위(자르기 전): {raw_pred.min():.1f} ~ {raw_pred.max():.1f}, 0 미만 {int((raw_pred < 0).sum())}건, 1000 초과 {int((raw_pred > 1000).sum())}건")
    resid = y_test.values - predict_score(best_ridge, X_test)
    log(f"잔차 표준편차: {resid.std():.2f} (생성 코드의 노이즈 표준편차 30)")
    log("")
    log("=== 예측 예시 (Test 앞 5명) ===")
    ex = X_test.head(5).copy()
    ex["실제 credit_score"] = y_test.head(5).values
    ex["예측 credit_score"] = predict_score(best_ridge, X_test.head(5)).round(1)
    log(ex.to_string())

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(best_ridge, MODEL_DIR / "credit_score_ridge.joblib")
    log(f"\n저장: models/credit_score_ridge.joblib (Ridge alpha={best['Ridge']['alpha']})")

    RESULT_DIR.mkdir(exist_ok=True)
    with open(RESULT_DIR / "regression.json", "w", encoding="utf-8") as f:
        json.dump({"table": table.reset_index().to_dict(orient="records"),
                   "coefs": {k: np.array(v).tolist() for k, v in coefs.items()},
                   "best": best}, f, ensure_ascii=False, indent=2, default=float)

    # 그림 1: 계수 경로
    # 위: 전체 눈금, 아래: 0 근처 확대(나이·소비 점수·카드 수의 계수 ±0.2가 0이 되는 모습)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    for col, name in enumerate(["Ridge", "Lasso"]):
        arr = np.array(coefs[name])
        for row in range(2):
            ax = axes[row, col]
            for j, f in enumerate(FEATURES):
                ax.plot(ALPHAS, arr[:, j], marker="o", label=FEATURE_KO[f])
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(PLAIN_FORMATTER)
            ax.set_xticks(ALPHAS)
            ax.axhline(0, color="k", lw=0.8)
            ax.grid(alpha=0.3)
        axes[0, col].set_title(f"{name} ({'L2' if name == 'Ridge' else 'L1'}) 계수 변화")
        axes[1, col].set_ylim(-0.35, 0.35)
        axes[1, col].set_title(f"{name}: 0 근처 확대 (-0.35 ~ 0.35)")
        axes[1, col].set_xlabel("Alpha (규제 강도, 로그 눈금)")
    axes[0, 0].set_ylabel("계수 (표준화한 변수 1 표준편차당 점수)")
    axes[1, 0].set_ylabel("계수 (확대)")
    axes[0, 1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9)
    save_fig(fig, "regression_coef_path.png")

    # 그림 1-2: Alpha를 1,000,000까지 넓혀 본 계수 경로 (Ridge가 언제 줄어드는지 보이려고)
    wide = np.logspace(-2, 6, 33)
    log("")
    log("=== 넓은 Alpha 범위의 계수 (Ridge는 0에 '가까워질' 뿐, Lasso는 정확히 0) ===")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, name, cls in [(axes[0], "Ridge", Ridge), (axes[1], "Lasso", Lasso)]:
        arr = []
        for a in wide:
            model = cls(alpha=a, max_iter=100_000) if cls is Lasso else cls(alpha=a)
            arr.append(make_pipeline(model).fit(X_train, y_train)[-1].coef_)
        arr = np.array(arr)
        for a in [1e2, 1e3, 1e4, 1e5, 1e6]:
            i = int(np.argmin(np.abs(wide - a)))
            log(f"{name} alpha={a:>9,.0f}: " + ", ".join(f"{f} {c:7.2f}" for f, c in zip(FEATURES, arr[i]))
                + f"  (정확히 0인 계수 {int(np.sum(arr[i] == 0))}개)")
        for j, f in enumerate(FEATURES):
            ax.plot(wide, arr[:, j], label=FEATURE_KO[f])
        for a in ALPHAS:
            ax.axvline(a, color="gray", lw=0.5, ls=":")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(PLAIN_FORMATTER)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xlabel("Alpha (로그 눈금, 점선 = 명세의 0.01~100)")
        ax.set_title(f"{name}: Alpha 0.01 ~ 1,000,000")
        ax.grid(alpha=0.3)
        ax.tick_params(axis="x", labelrotation=30)
    axes[0].set_ylabel("계수 (표준화한 변수 1 표준편차당 점수)")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9)
    save_fig(fig, "regression_coef_path_wide.png")

    # 그림 2: 실제 vs 예측
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    p = predict_score(best_ridge, X_test)
    ax.scatter(y_test, p, s=6, alpha=0.4)
    lim = [0, 750]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("실제 credit_score")
    ax.set_ylabel("예측 credit_score")
    ax.set_title(f"Ridge (alpha={best['Ridge']['alpha']}) Test: RMSE {best['Ridge']['RMSE']:.1f}, R² {best['Ridge']['R2']:.3f}")
    save_fig(fig, "regression_pred_vs_actual.png")
    log.close()


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:   # 데이터나 앞 단계 결과가 없을 때: traceback 대신 할 일을 알려 준다
        raise SystemExit(f"오류: {e}\n저장소 맨 위에서 `uv run python src/run_all.py`로 앞 단계부터 실행하세요.")
