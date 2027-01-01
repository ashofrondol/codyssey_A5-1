"""모든 단계를 처음부터 순서대로 실행한다 (데이터 생성 → 탐색 → 베이스라인 → 점검 → 회귀 → 분류 → 정책 → 보너스 → 모델 동작 그림).

실행: uv run python src/run_all.py (저장소 맨 위 폴더에서)

src/experiments/의 비교 실험(프레임워크 비교, AutoML, 계보 그림)은 필수 과정이 아니라서 여기에 넣지 않았다.
"""

import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent   # 스크립트가 있는 src/
ROOT = SRC.parent                       # 저장소 맨 위: finance_data.csv, logs/, figures/ 등이 생기는 곳

STEPS = [
    "data_gen.py",
    "steps/explore_data.py",
    "steps/run_baseline.py",
    "steps/check_pipeline.py",
    "steps/run_regression.py",
    "steps/run_classification.py",
    "steps/run_policy.py",
    "steps/run_bonus.py",
    "steps/explain_models.py",
    "steps/visualize_models.py",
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
