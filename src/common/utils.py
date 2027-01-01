"""스크립트 공용 도구: 로그(화면 + 파일), 그림 설정."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

from common.config import FIG_DIR, LOG_DIR

# 영문·숫자·기호(<, [ ] 등)는 Arial, 한글은 AppleGothic으로 그린다(글자마다 앞 글꼴에 없으면 다음 글꼴).
# AppleGothic만 쓰면 <=, [ ]가 〈=, 〔 〕처럼 보인다. 마이너스 기호는 일반 하이픈으로 그려 깨지지 않게 한다.
# Ubuntu에는 Arial·AppleGothic이 없으므로 NanumGothic(fonts-nanum)과 DejaVu Sans로 그린다.


def pick_fonts(*names):
    """설치된 글꼴만 순서대로 남긴다."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    return [n for n in names if n in installed] + ["DejaVu Sans"]


plt.rcParams["font.family"] = pick_fonts("Arial", "AppleGothic", "NanumGothic")
plt.rcParams["axes.unicode_minus"] = False


class Logger:
    """log("...")는 화면에 출력하고 logs/<이름>에도 같은 줄을 쓴다."""

    def __init__(self, name):
        LOG_DIR.mkdir(exist_ok=True)
        self.path = LOG_DIR / name
        self.f = None   # 첫 줄을 쓸 때 연다: 시작하자마자 실패하면 이전 로그가 지워지지 않는다

    def __call__(self, msg=""):
        print(msg, flush=True)
        if self.f is None:
            self.f = open(self.path, "w", encoding="utf-8")
        self.f.write(str(msg) + "\n")
        self.f.flush()

    def close(self):
        if self.f is not None:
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
