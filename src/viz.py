"""Shared figure style so every chart in the project reads as one system.

Palette: validated reference palette (categorical order fixed, never cycled;
sequential = one blue hue light->dark; diverging = blue <-> red with grey midpoint).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from config import FIG

CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
# income groups are ordinal -> blue ramp steps (start no lighter than step 250)
INCOME_ORDER = ["Low income", "Lower middle income", "Upper middle income", "High income"]
INCOME_COL = dict(zip(INCOME_ORDER, ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]))
REGION_ORDER = ["Sub-Saharan Africa", "South Asia", "Middle East & North Africa", "Latin America & Caribbean",
                "East Asia & Pacific", "Europe & Central Asia", "North America"]
REGION_COL = dict(zip(REGION_ORDER, CAT))
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fe"] + SEQ)
DIV_CMAP = LinearSegmentedColormap.from_list("div", ["#0e3d7e", "#338ced", "#efefef", "#ec4647", "#8f1d1e"])

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelcolor": TEXT2, "axes.edgecolor": "#bdbdbd", "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "lines.linewidth": 2, "legend.frameon": False,
    "text.color": TEXT, "axes.prop_cycle": plt.cycler(color=CAT),
})


def save(fig, name: str, source: str = "Source: UNESCO UIS (Nov 2026 release); World Bank WDI/WGI.") -> str:
    fig.text(0.0, -0.02, source, fontsize=7.5, color=TEXT2, ha="left", va="top", transform=fig.transFigure)
    path = FIG / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def direct_labels(ax, ends: dict, colors: dict, min_gap: float, x: float, fontsize=8.5):
    """Place end-of-line labels, nudging apart so they never collide."""
    items = sorted(ends.items(), key=lambda kv: kv[1])
    placed = []
    for name, y in items:
        if placed and y - placed[-1][1] < min_gap:
            y = placed[-1][1] + min_gap
        placed.append((name, y))
    for name, y in placed:
        ax.annotate(name, (x, y), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=fontsize, color=TEXT)
        ax.plot([x], [ends[name]], "o", ms=4, color=colors[name], clip_on=False)
