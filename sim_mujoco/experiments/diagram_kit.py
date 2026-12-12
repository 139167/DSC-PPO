"""Small box-and-arrow toolkit for the system / flow diagrams, with Chinese labels.

The diagrams are the only figures with Chinese text; they need a CJK font, which is looked
up among the usual families (and the Windows font directory of WSL) at run time.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK = "#1b2631"
LINE = "#34495e"
MUTED = "#3d4a5c"
PROCESS = ("#eef3f7", "#34495e")  # face, edge of a processing step
DATA = ("#fff6dc", "#a97b12")  # configuration / data
DISTURBANCE = ("#fdecea", "#b23a1e")
CRITERION = ("#e6f4ea", "#1e7145")
FEEDBACK = ("#f1eef7", "#5e3c99")

CJK_FAMILIES = (
    "Noto Sans SC", "Noto Sans CJK SC", "Source Han Sans SC", "Source Han Sans CN",
    "WenQuanYi Zen Hei", "Microsoft YaHei", "SimHei", "PingFang SC", "Hiragino Sans GB", "Heiti SC",
)
CJK_FILES = (
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "/mnt/c/Windows/Fonts/NotoSansSC-VF.ttf",
    "/mnt/c/Windows/Fonts/simhei.ttf",
    "/mnt/c/Windows/Fonts/msyh.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
)


def cjk_font() -> str:
    """Family name of an installed Chinese font (registers a font file if needed)."""
    installed = {font.name for font in matplotlib.font_manager.fontManager.ttflist}
    for name in CJK_FAMILIES:
        if name in installed:
            return name
    for path in CJK_FILES:
        if Path(path).exists():
            matplotlib.font_manager.fontManager.addfont(path)
            return matplotlib.font_manager.FontProperties(fname=path).get_name()
    raise RuntimeError(
        "No Chinese font was found; install one (for example Noto Sans CJK SC) to draw the diagrams."
    )


def canvas(width: float, height: float):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title: str, lines=(), style=PROCESS, title_size=10.2, line_size=8.6, dashed=False):
    """Rounded box with a title line and detail lines, centred."""
    face, edge = style
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.3,rounding_size=1.4",
            facecolor=face, edgecolor=edge, linewidth=1.15, linestyle="--" if dashed else "-",
        )
    )
    lines = list(lines)
    block = 4.6 * (0.62 * len(lines))  # vertical room for the detail lines
    top = y + h / 2 + block / 2 + 1.6
    ax.text(x + w / 2, top, title, ha="center", va="center", fontsize=title_size, color=INK)
    for index, line in enumerate(lines):
        ax.text(x + w / 2, top - 4.6 - index * 4.6, line, ha="center", va="center", fontsize=line_size, color=MUTED)


def arrow(ax, start, end, color=LINE, lw=1.25, ls="-", rad=0.0, label=None, label_at=0.5, label_offset=(0.0, 1.8), label_size=8.3, both=False):
    """Arrow between two points; ``label`` is written on a white patch at the midpoint."""
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops=dict(
            arrowstyle="<|-|>" if both else "-|>",
            color=color,
            lw=lw,
            linestyle=ls,
            shrinkA=0,
            shrinkB=0,
            mutation_scale=13,
            connectionstyle=f"arc3,rad={rad}",
        ),
    )
    if label:
        sx, sy = start
        ex, ey = end
        mx, my = sx + (ex - sx) * label_at, sy + (ey - sy) * label_at
        ax.text(
            mx + label_offset[0], my + label_offset[1], label,
            ha="center", va="center", fontsize=label_size, color=color,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.2),
        )


def note(ax, x, y, text, color="#b23a1e", size=9.2, ha="left", weight="normal"):
    ax.text(x, y, text, ha=ha, va="center", fontsize=size, color=color, fontweight=weight)
