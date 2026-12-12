"""Shared plotting style: palette, type sizes and millimetre layout helpers. Panels are drawn at printed size."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

MM = 1 / 25.4
FS = 7.1        # smallest text size
TITLE_PT = 7.5  # in-panel title

# neutrals
INK = "#1d1f23"
INK2 = "#4f535a"
RULE = "#7d8188"
GREY = "#a7abb1"
LIGHT = "#d3d6da"
PALE = "#eef0f2"

# features: power in blues, threshold counts in warm colours
SBP = "#28598c"           # SBP 250-5000 Hz
SBP_300 = "#102a44"       # SBP 300-1000 Hz
SBP_250_5000 = "#9dbbdc"  # 250-3000 Hz power series in Fig. 5
TWO = "#b04a24"           # two counts
TX3 = "#d9823f"           # -3 sigma count
TX45 = "#e0b84f"          # -4.5 sigma count
TX45_EDGE = "#bf9a1d"

DASH, DOT = (0, (3.2, 1.6)), (0, (1, 1.3))


def setup():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7.5, "axes.labelsize": 8.0, "axes.titlesize": 8.0,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.edgecolor": RULE, "axes.labelcolor": INK, "axes.linewidth": 0.6, "axes.titlecolor": INK,
        "xtick.color": RULE, "ytick.color": RULE, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
        "axes.spines.top": False, "axes.spines.right": False, "axes.labelpad": 2.5,
        "lines.linewidth": 1.4, "lines.markersize": 4.0, "lines.solid_capstyle": "round",
        "legend.frameon": False, "legend.handlelength": 1.4, "legend.borderaxespad": 0.2,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.dpi": 600, "figure.dpi": 150, "mathtext.default": "regular", "mathtext.fontset": "custom",
        "mathtext.rm": "sans", "mathtext.it": "sans:italic", "mathtext.bf": "sans:bold",
    })


def figure_mm(w_mm, h_mm):
    return plt.figure(figsize=(w_mm * MM, h_mm * MM))


def ax_mm(fig, x, y, w, h, **kw):
    """Axes placed in millimetres from the figure's top-left corner."""
    W, H = fig.get_size_inches() / MM
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H], **kw)


def title(fig, text, x_mm=1.0, y_mm=1.0):
    W, H = fig.get_size_inches() / MM
    return fig.text(x_mm / W, 1 - y_mm / H, text, fontsize=TITLE_PT, color=INK, ha="left", va="top", linespacing=1.15)


def outward(ax, pts=3, which=("left", "bottom")):
    for s in which:
        ax.spines[s].set_position(("outward", pts))


def refline(ax, v, axis="y", **kw):
    kw = {"color": RULE, "lw": 0.6, "zorder": 0.5, **kw}
    return ax.axhline(v, **kw) if axis == "y" else ax.axvline(v, **kw)


def band(ax, lo, hi, axis="y", color=PALE, **kw):
    kw = {"lw": 0, "zorder": 0, **kw}
    return ax.axhspan(lo, hi, color=color, **kw) if axis == "y" else ax.axvspan(lo, hi, color=color, **kw)


def save(fig, here, name="panel"):
    fig.savefig(os.path.join(here, name + ".pdf"))
    fig.savefig(os.path.join(here, name + ".png"), dpi=600)
    plt.close(fig)
