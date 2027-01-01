"""모든 스크립트가 함께 쓰는 설정: 경로, 시드, 변수 이름."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # 저장소 맨 위 (이 파일은 src/common/ 안에 있다)
DATA_PATH = ROOT / "finance_data.csv"   # data_gen.py가 만드는 파일 (명세 코드 그대로라 맨 위 폴더에 생긴다)
LOG_DIR = ROOT / "logs"
FIG_DIR = ROOT / "figures"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"

SEED = 42          # 명세: random_state=42 고정
TEST_SIZE = 0.2    # 명세: Train/Test 8:2
CV_FOLDS = 5       # 명세: 5-fold 권장

# 입력 변수 6개. 회귀와 분류가 똑같이 쓴다.
FEATURES = [
    "age",
    "annual_income",
    "spending_score",
    "debt_ratio",
    "credit_card_count",
    "overdue_count_6m",
]
REG_TARGET = "credit_score"   # 회귀 타겟 (0~1000)
CLF_TARGET = "is_overdue"     # 분류 타겟 (0/1)

# 그림과 로그에 쓰는 한글 이름
FEATURE_KO = {
    "age": "나이",
    "annual_income": "연 소득",
    "spending_score": "소비 점수",
    "debt_ratio": "부채 비율",
    "credit_card_count": "카드 수",
    "overdue_count_6m": "6개월 연체 횟수",
}
