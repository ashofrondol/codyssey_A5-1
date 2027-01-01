"""데이터 읽기와 Train/Test 분할.

회귀와 분류가 **같은 행**을 Train/Test로 쓰도록 분할을 한 곳에서 한다.
그래야 "같은 고객 데이터에서 문제 유형만 바꿨을 때"를 공정하게 비교할 수 있다.
"""

import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from common.config import CLF_TARGET, CV_FOLDS, DATA_PATH, FEATURES, REG_TARGET, SEED, TEST_SIZE


def load_data(path=DATA_PATH):
    """finance_data.csv를 읽는다. 파일은 고치지 않는다(명세: 임의 수정 금지)."""
    if not path.exists():
        raise FileNotFoundError(f"{path}가 없습니다. 먼저 저장소 맨 위에서 `uv run python src/data_gen.py`를 실행하세요.")
    return pd.read_csv(path)


def split_data(df):
    """8:2 층화 분할(stratified split). 연체 비율이 Train과 Test에서 같아지도록 is_overdue로 층을 나눈다.

    반환값: X_train, X_test, 회귀 타겟(train, test), 분류 타겟(train, test)
    X에는 FEATURES 6개만 들어간다. credit_score는 분류 입력에 넣지 않는다(정답 누수, README "결정 3" 참고).
    """
    train_idx, test_idx = train_test_split(
        df.index, test_size=TEST_SIZE, random_state=SEED, stratify=df[CLF_TARGET]
    )
    train, test = df.loc[train_idx], df.loc[test_idx]
    return (
        train[FEATURES], test[FEATURES],
        train[REG_TARGET], test[REG_TARGET],
        train[CLF_TARGET], test[CLF_TARGET],
    )


def cv_splitter(stratified=True):
    """5-fold 교차검증. 모든 스크립트가 같은 fold를 쓴다.

    분류는 fold마다 연체 비율이 같도록 StratifiedKFold, 회귀는 타겟이 연속값이라 KFold를 쓴다.
    """
    if stratified:
        return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    return KFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
