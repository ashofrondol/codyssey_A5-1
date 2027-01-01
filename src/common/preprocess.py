"""공통 전처리: ColumnTransformer + Pipeline.

회귀와 분류는 **같은 전처리 함수**를 쓰고, 맨 끝의 모델만 바꾼다.

    Pipeline
    ├── (선택) FinanceFeatureEngineer   파생변수 + 범주형 age_group
    ├── ColumnTransformer
    │   ├── 수치형: SimpleImputer(median) → StandardScaler
    │   └── 범주형: SimpleImputer(most_frequent) → OneHotEncoder
    ├── (선택) SMOTE                    imblearn Pipeline일 때만, 학습할 때만 동작
    └── 모델 (Ridge, Lasso, LogisticRegression, RandomForest ...)

데이터 누수 방지의 핵심: 이 Pipeline 전체를 X_train으로 fit한다.
그러면 Imputer의 중앙값, Scaler의 평균·표준편차, OneHotEncoder의 범주 목록이 모두 Train에서만 계산된다.
GridSearchCV/cross_val_score 안에서는 fold마다 Pipeline을 새로 fit하므로 검증 fold도 보지 않는다.
"""

import numpy as np
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common.features import FinanceFeatureEngineer


def build_preprocessor():
    """수치형/범주형을 열의 자료형으로 골라 서로 다른 전처리를 한다.

    열 이름 대신 자료형으로 고르므로, 파생변수가 붙든 안 붙든 같은 함수를 쓸 수 있다.
    원본 6개 변수만 넣으면 범주형 열이 0개라 범주형 가지는 아무 일도 하지 않는다.
    """
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),   # 빈 값 → Train 중앙값
        ("scaler", StandardScaler()),                     # (x − Train 평균) / Train 표준편차
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        [
            ("num", numeric, make_column_selector(dtype_include=np.number)),
            ("cat", categorical, make_column_selector(dtype_include=object)),
        ],
        verbose_feature_names_out=False,
    )


def make_pipeline(model, engineer=False, sampler=None):
    """전처리 + 모델을 한 줄로 묶는다.

    engineer=True  : 보너스 1의 파생변수 생성기를 맨 앞에 넣는다.
    sampler=SMOTE(): imblearn Pipeline을 쓴다. 샘플러는 fit(학습) 때만 동작하고
                     predict/predict_proba(평가) 때는 건너뛴다 → Test Set에는 적용되지 않는다.
    """
    steps = []
    if engineer:
        steps.append(("engineer", FinanceFeatureEngineer()))
    steps.append(("prep", build_preprocessor()))
    if sampler is not None:
        steps.append(("sampler", sampler))
        steps.append(("model", model))
        return ImbPipeline(steps)
    steps.append(("model", model))
    return Pipeline(steps)
