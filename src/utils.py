"""스크립트 공용 도구: 로그(화면 + 파일), 그림 설정."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from .config import FIG_DIR, LOG_DIR

# 한글 글꼴. 마이너스 기호는 일반 하이픈으로 그려 글자가 깨지지 않게 한다.
plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False


class Logger:
    """log("...")는 화면에 출력하고 logs/<이름>에도 같은 줄을 쓴다."""

    def __init__(self, name):
        LOG_DIR.mkdir(exist_ok=True)
        self.path = LOG_DIR / name
        self.f = open(self.path, "w", encoding="utf-8")

    def __call__(self, msg=""):
        print(msg, flush=True)
        self.f.write(str(msg) + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def plain_number(x, _pos=None):
    """로그 축 눈금을 10^-2 같은 수식 대신 0.01, 100 같은 일반 숫자로 쓴다.

    수식 표기는 U+2212 마이너스를 써서 AppleGothic에서 네모로 깨진다.
    """
    if x >= 1:
        return f"{x:,.0f}" if float(x).is_integer() else f"{x:g}"
    return f"{x:.10f}".rstrip("0").rstrip(".")


PLAIN_FORMATTER = FuncFormatter(plain_number)


def save_fig(fig, name):
    FIG_DIR.mkdir(exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def df_to_markdown(df, floatfmt=".4f"):
    """pandas DataFrame을 마크다운 표 문자열로 바꾼다 (tabulate 없이)."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |"]
    lines.append("|" + "---|" * (len(cols) + 1))
    for idx, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append(format(v, floatfmt))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)
