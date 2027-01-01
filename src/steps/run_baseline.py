"""1단계: 규칙 기반 베이스라인.

if-else 규칙 6개(src/common/baseline.py)로 연체 여부를 예측하고 Accuracy, Precision, Recall, F1-Score, AUC를 잰다.
규칙은 데이터에서 배우는 것이 없으므로 Train/Test 양쪽에서 재 보고, ML과의 비교에는 Test 값을 쓴다.

실행: uv run python src/steps/run_baseline.py → logs/baseline.log, results/baseline.json
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣어 common을 부른다
from common.baseline import RULES, predict_frame, rule_hits, spec_example_predict, which_rule
from common.config import RESULT_DIR
from common.data import load_data, split_data
from common.metrics import clf_metrics
from common.utils import Logger


def fmt(m):
    return ", ".join(f"{k} {v:.4f}" for k, v in m.items())


def main():
    log = Logger("baseline.log")
    df = load_data()
    X_train, X_test, _, _, y_train, y_test = split_data(df)

    log("=== 규칙 목록 (위에서부터 차례로 검사, 하나라도 걸리면 연체(1)) ===")
    for name, desc in RULES:
        log(f"{name}: {desc}")
    log("")

    results = {}
    for split, X, y in [("train", X_train, y_train), ("test", X_test, y_test)]:
        pred = predict_frame(X)
        score = X.apply(rule_hits, axis=1)          # 걸린 규칙 수 0~6 → AUC용 점수
        m_hard = clf_metrics(y, pred)               # AUC = 0/1 예측으로 계산
        m_score = clf_metrics(y, pred, score=score) # AUC = 걸린 규칙 수로 계산
        results[split] = {"hard": m_hard, "score_auc": m_score["AUC"], "positive_rate": float(pred.mean())}
        log(f"=== 규칙 기반 베이스라인 ({split}, {len(X):,}건) ===")
        log(fmt(m_hard))
        log(f"연체로 판정한 비율: {pred.mean() * 100:.2f}% (실제 연체 비율 {y.mean() * 100:.2f}%)")
        log(f"AUC(걸린 규칙 수를 점수로 사용): {m_score['AUC']:.4f}")
        log("")

    log("=== 규칙별 기여 (Test, 처음 걸린 규칙 기준) ===")
    first = which_rule(X_test)
    tab = pd.DataFrame({"rule": first, "y": y_test.values})
    summary = tab.groupby("rule")["y"].agg(["count", "sum", "mean"]).rename(
        columns={"count": "걸린 고객", "sum": "그중 실제 연체", "mean": "적중률(Precision)"})
    log(summary.round(3).to_string())
    log("※ R6처럼 적중률이 전체 연체 비율(약 12%)보다도 낮은 규칙은 연체를 골라내지 못하고 정상 고객만 거절한다.")
    log("")

    log("=== 참고: 명세 결과 예시의 규칙 4개 (Test) ===")
    pred_ex = predict_frame(X_test, spec_example_predict)
    m_ex = clf_metrics(y_test, pred_ex)
    log(fmt(m_ex))
    log(f"연체로 판정한 비율: {pred_ex.mean() * 100:.2f}%")
    results["spec_example_test"] = m_ex
    results["rule_summary_test"] = summary.reset_index().to_dict(orient="records")
    log.close()

    RESULT_DIR.mkdir(exist_ok=True)
    with open(RESULT_DIR / "baseline.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=float)


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:   # 데이터나 앞 단계 결과가 없을 때: traceback 대신 할 일을 알려 준다
        raise SystemExit(f"오류: {e}\n저장소 맨 위에서 `uv run python src/run_all.py`로 앞 단계부터 실행하세요.")
