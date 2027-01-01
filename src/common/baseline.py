"""규칙 기반 베이스라인: 사람이 정한 if-else 규칙만으로 연체 여부를 예측한다.

규칙은 데이터를 보고 맞춘 것이 아니라, 은행 심사에서 흔히 쓰는 상식으로 먼저 정했다.
(데이터를 보고 규칙을 고치면 그 자체가 "사람이 하는 학습"이 되어 비교가 불공정해진다.)
"""

import numpy as np
import pandas as pd

# (규칙 이름, 설명) — 로그와 docs/02_results.md에 그대로 쓴다.
RULES = [
    ("R1", "최근 6개월 연체 3회 이상"),
    ("R2", "연체 2회 이상이면서 부채 비율 50% 초과"),
    ("R3", "연 소득 2,500만원 미만 (저소득)"),
    ("R4", "부채 비율 80% 초과이면서 연 소득 4,000만원 미만"),
    ("R5", "연체 1회 이상이면서 연 소득 3,500만원 미만"),
    ("R6", "카드 8장 이상이면서 소비 점수 80 초과 (과소비)"),
]


def rule_based_predict(row):
    """고객 한 명(row)에 대해 연체(1)/정상(0)을 돌려준다. 규칙 6개를 위에서부터 차례로 본다."""
    if row["overdue_count_6m"] >= 3:                                   # R1
        return 1
    elif row["overdue_count_6m"] >= 2 and row["debt_ratio"] > 0.5:     # R2
        return 1
    elif row["annual_income"] < 2500:                                  # R3
        return 1
    elif row["debt_ratio"] > 0.8 and row["annual_income"] < 4000:      # R4
        return 1
    elif row["overdue_count_6m"] >= 1 and row["annual_income"] < 3500: # R5
        return 1
    elif row["credit_card_count"] >= 8 and row["spending_score"] > 80: # R6
        return 1
    else:
        return 0                                                       # 어느 규칙에도 안 걸리면 정상


def rule_hits(row):
    """걸린 규칙의 개수(0~6). AUC를 계산할 '점수'로 쓴다. 많이 걸릴수록 위험하다고 본다."""
    return sum([
        row["overdue_count_6m"] >= 3,
        row["overdue_count_6m"] >= 2 and row["debt_ratio"] > 0.5,
        row["annual_income"] < 2500,
        row["debt_ratio"] > 0.8 and row["annual_income"] < 4000,
        row["overdue_count_6m"] >= 1 and row["annual_income"] < 3500,
        row["credit_card_count"] >= 8 and row["spending_score"] > 80,
    ])


def spec_example_predict(row):
    """명세 결과 예시의 규칙 4개를 그대로 옮긴 것 (비교용)."""
    if row["overdue_count_6m"] >= 3:
        return 1
    if row["debt_ratio"] > 0.7:
        return 1
    if row["annual_income"] < 3000:
        return 1
    if row["credit_card_count"] > 7:
        return 1
    return 0


def predict_frame(X, func=rule_based_predict):
    """표 전체에 규칙 함수를 한 행씩 적용한다."""
    return np.asarray(X.apply(func, axis=1), dtype=int)


def which_rule(X):
    """각 행이 처음 걸린 규칙 이름 (없으면 '정상'). 규칙별 기여를 보려고 쓴다."""
    def first(row):
        checks = [
            row["overdue_count_6m"] >= 3,
            row["overdue_count_6m"] >= 2 and row["debt_ratio"] > 0.5,
            row["annual_income"] < 2500,
            row["debt_ratio"] > 0.8 and row["annual_income"] < 4000,
            row["overdue_count_6m"] >= 1 and row["annual_income"] < 3500,
            row["credit_card_count"] >= 8 and row["spending_score"] > 80,
        ]
        for (name, _), hit in zip(RULES, checks):
            if hit:
                return name
        return "정상"
    return pd.Series(X.apply(first, axis=1), index=X.index)
