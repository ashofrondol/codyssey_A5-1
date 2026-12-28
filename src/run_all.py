"""모든 단계를 처음부터 순서대로 실행한다 (데이터 생성 → 탐색 → 베이스라인 → 점검 → 회귀 → 분류 → 정책 → 보너스 → 모델 동작 그림).

실행: uv run python src/run_all.py (저장소 맨 위 폴더에서)

src/compare_frameworks.py는 XGBoost를 선택 그룹 compare로 설치해 실행하는 비교 실험이라 여기에 넣지 않았다(docs/04_frameworks.md).
"""

import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent   # 스크립트가 있는 src/
ROOT = SRC.parent                       # 저장소 맨 위: finance_data.csv, logs/, figures/ 등이 생기는 곳

STEPS = [
    "data_gen.py",
    "explore_data.py",
    "run_baseline.py",
    "check_pipeline.py",
    "run_regression.py",
    "run_classification.py",
    "run_policy.py",
    "run_bonus.py",
    "explain_models.py",
]


def main():
    for step in STEPS:
        t0 = time.time()
        print(f"\n########## {step} ##########", flush=True)
        # 맨 위 폴더에서 실행해야 data_gen.py가 finance_data.csv를 맨 위에 만든다
        subprocess.run([sys.executable, str(SRC / step)], check=True, cwd=ROOT)
        print(f"---------- {step}: {time.time() - t0:.0f}초", flush=True)


if __name__ == "__main__":
    main()
