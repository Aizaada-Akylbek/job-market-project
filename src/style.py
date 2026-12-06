"""Shared chart style for the final report (validated categorical palette, thin marks, quiet axes)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
HOLIDAY = "#f2a600"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "legend.frameon": False, "legend.fontsize": 8.5,
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def subtitle(ax, text):
    ax.set_title(ax.get_title(loc="left"), loc="left", pad=20)
    ax.text(0, 1.015, text, transform=ax.transAxes, fontsize=8.5, color=TEXT2, va="bottom")
