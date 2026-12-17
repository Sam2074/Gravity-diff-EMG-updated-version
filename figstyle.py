"""Minimal plotting style used by make_figures.py (font sizes, outward ticks, open frame, 400-dpi output)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def apply_figure_style(sizes=(10, 9, 8)):
    big, mid, small = sizes
    plt.rcParams.update({"font.size": mid, "axes.titlesize": big, "axes.labelsize": mid, "xtick.labelsize": small,
                         "ytick.labelsize": small, "legend.fontsize": small, "legend.frameon": False,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                         "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 400,
                         "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})

def panel_letter(ax, letter, dx=-0.18, dy=1.02, case="lower", fontsize=None):
    ax.text(dx, dy, letter.upper() if case == "upper" else letter.lower(), transform=ax.transAxes, va="bottom",
            ha="left", fontweight="bold", fontsize=fontsize or plt.rcParams["axes.titlesize"] + 1)

def goodness_arrow(ax, text="higher = better", loc="upper left", axis="y", fontsize=None):
    lower = text.startswith("lower")
    arrow = ("\u2193" if lower else "\u2191") if axis == "y" else ("\u2190" if lower else "\u2192")
    right, top = "right" in loc, "upper" in loc
    ax.text(0.98 if right else 0.02, 0.98 if top else 0.02, f"{arrow} {text}", transform=ax.transAxes,
            ha="right" if right else "left", va="top" if top else "bottom", color="#555555",
            fontsize=fontsize or plt.rcParams["xtick.labelsize"])

def save(fig, name):
    fig.savefig(name); plt.close(fig); print("saved", name)

def check_and_save(fig, name, **_):
    save(fig, name)
