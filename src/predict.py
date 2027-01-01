"""저장한 모델로 새 고객을 판정한다. (학습 없이 models/*.joblib만 읽는다)

예시:
    uv run python src/predict.py --age 35 --annual_income 3200 --spending_score 60 \
        --debt_ratio 0.85 --credit_card_count 4 --overdue_count_6m 2

출력: 예상 신용 점수(0~1000), 연체 확률(0~1), 정책(승인/보류/거절)

다른 코드에서 쓸 때 (예: A5-2의 SHAP 분석):
    import joblib
    rf = joblib.load("models/overdue_rf.joblib")        # Pipeline(prep → RandomForest)
    X_scaled = rf.named_steps["prep"].transform(X)       # 전처리된 입력
    forest = rf.named_steps["model"]                     # shap.TreeExplainer(forest)에 넣는 모델
"""

import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd

from common.config import FEATURES, MODEL_DIR


def load_models():
    return {
        "ridge": joblib.load(MODEL_DIR / "credit_score_ridge.joblib"),
        "final": joblib.load(MODEL_DIR / "overdue_final.joblib"),
        "rf": joblib.load(MODEL_DIR / "overdue_rf.joblib"),
        "policy": json.load(open(MODEL_DIR / "policy.json", encoding="utf-8")),
    }


def decide(p, policy):
    if p < policy["t_low"]:
        return "승인"
    if p >= policy["t_high"]:
        return "거절"
    return "보류"


def judge(customers, models=None):
    """customers: FEATURES 6개 열을 가진 DataFrame → 판정 결과 DataFrame."""
    models = models or load_models()
    X = customers[FEATURES]
    out = customers.copy()
    out["예상 신용 점수"] = np.clip(models["ridge"].predict(X), 0, 1000).round(1)
    out["P(연체) 최종 모델"] = models["final"].predict_proba(X)[:, 1].round(4)
    out["P(연체) RF"] = models["rf"].predict_proba(X)[:, 1].round(4)
    out["정책"] = [decide(p, models["policy"]) for p in out["P(연체) 최종 모델"]]
    return out


# 옵션별 (자료형, 기본값, 허용 범위, 학습 데이터 범위). 허용 범위 밖은 에러, 학습 범위 밖은 경고.
OPTIONS = {
    "age": (int, 40, (0, 120), (20, 69)),
    "annual_income": (float, 5000.0, (0, None), (1500, 12058)),   # 만원. CSV에도 실수로 저장된다
    "spending_score": (int, 50, (0, 100), (1, 99)),
    "debt_ratio": (float, 0.5, (0, 1), (0, 1)),
    "credit_card_count": (int, 5, (0, None), (1, 9)),
    "overdue_count_6m": (int, 0, (0, None), (0, 4)),
}


def main():
    ap = argparse.ArgumentParser(description="저장한 모델로 고객 한 명의 대출 판정")
    for f, (typ, default, _, _) in OPTIONS.items():
        ap.add_argument(f"--{f}", type=typ, default=default)
    args = ap.parse_args()
    for f, (_, _, (lo, hi), (tlo, thi)) in OPTIONS.items():
        v = getattr(args, f)
        if v < lo or (hi is not None and v > hi):
            ap.error(f"--{f} {v}: 가능한 범위는 {lo} 이상" + (f" {hi} 이하" if hi is not None else "") + "입니다")
        if not tlo <= v <= thi:
            print(f"경고: --{f} {v}는 학습 데이터 범위({tlo}~{thi}) 밖이라 예측을 믿기 어렵습니다.")
    customer = pd.DataFrame([{f: getattr(args, f) for f in FEATURES}])
    try:
        models = load_models()
    except FileNotFoundError as e:
        sys.exit(f"오류: 저장한 모델이 없습니다 ({e.filename}).\n먼저 저장소 맨 위에서 `uv run python src/run_all.py`를 실행하세요.")
    res = judge(customer, models).iloc[0]
    pol = models["policy"]
    print("입력:", ", ".join(f"{f}={res[f]:g}" for f in FEATURES))
    print(f"예상 신용 점수: {res['예상 신용 점수']}")
    print(f"연체 확률 ({pol['model_name']}): {res['P(연체) 최종 모델']:.4f}")
    print(f"연체 확률 (Random Forest): {res['P(연체) RF']:.4f}")
    print(f"정책: {res['정책']}  (승인 < {pol['t_low']} ≤ 보류 < {pol['t_high']} ≤ 거절)")


if __name__ == "__main__":
    main()
