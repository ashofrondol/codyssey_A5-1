"""모든 단계를 처음부터 순서대로 실행한다 (데이터 생성 → 탐색 → 베이스라인 → 점검 → 회귀 → 분류 → 정책 → 보너스).

실행: uv run python run_all.py
"""

import subprocess
import sys
import time

STEPS = [
    "data_gen.py",
    "explore_data.py",
    "run_baseline.py",
    "check_pipeline.py",
    "run_regression.py",
    "run_classification.py",
    "run_policy.py",
    "run_bonus.py",
]


def main():
    for step in STEPS:
        t0 = time.time()
        print(f"\n########## {step} ##########", flush=True)
        subprocess.run([sys.executable, step], check=True)
        print(f"---------- {step}: {time.time() - t0:.0f}초", flush=True)


if __name__ == "__main__":
    main()
