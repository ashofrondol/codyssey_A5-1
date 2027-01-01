"""보너스 1: BaseEstimator를 상속한 나만의 전처리 클래스 (파생변수 생성기).

Scikit-learn의 약속은 단순하다.
- __init__은 하이퍼파라미터를 그대로 저장만 한다 (get_params/set_params, clone이 이것에 기대어 동작한다).
- fit(X, y)는 데이터에서 배울 것을 배우고 self를 돌려준다. 배운 값은 이름 끝에 _를 붙인다.
- transform(X)는 배운 값으로 X를 바꾼다.
이 약속만 지키면 Pipeline, GridSearchCV, cross_val_score 안에 그대로 넣을 수 있다.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class FinanceFeatureEngineer(BaseEstimator, TransformerMixin):
    """원본 6개 변수에서 은행 직원이 흔히 보는 파생변수를 만든다.

    - debt_amount      = 연 소득 × 부채 비율 (부채 금액, 만원)
    - disposable_income = 연 소득 × (1 − 부채 비율) (빚을 빼고 남는 소득)
    - has_overdue      = 최근 6개월 연체가 한 번이라도 있으면 1
    - age_group        = "20대", "30대", ... (범주형 문자열 → 뒤에서 One-Hot 인코딩)

    원본 CSV는 바꾸지 않는다. 파이프라인 안에서 메모리의 표에만 열을 더한다.

    Parameters
    ----------
    add_age_group : bool
        True면 범주형 변수 age_group을 만든다. 범주형 인코딩 단계를 실제로 쓰게 하려는 장치다.
    """

    def __init__(self, add_age_group=True):
        self.add_age_group = add_age_group

    def fit(self, X, y=None):
        # 이 변환은 데이터에서 배우는 값이 없다(공식이 고정). 그래도 fit에서 입력 열 이름을 기억해 둔다.
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = X.copy()
        X["debt_amount"] = X["annual_income"] * X["debt_ratio"]
        X["disposable_income"] = X["annual_income"] * (1 - X["debt_ratio"])
        X["has_overdue"] = (X["overdue_count_6m"] > 0).astype(int)
        if self.add_age_group:
            decade = (X["age"] // 10 * 10).astype(int)
            X["age_group"] = decade.astype(str) + "대"
        return X

    def get_feature_names_out(self, input_features=None):
        names = list(self.feature_names_in_) + ["debt_amount", "disposable_income", "has_overdue"]
        if self.add_age_group:
            names.append("age_group")
        return np.asarray(names, dtype=object)


def apply_engineer(X, add_age_group=True):
    """테스트·설명용: 파생변수를 붙인 표를 돌려준다."""
    return FinanceFeatureEngineer(add_age_group=add_age_group).fit_transform(pd.DataFrame(X))
