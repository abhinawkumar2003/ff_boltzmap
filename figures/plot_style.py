"""
Shared plotting settings for BoltzMap figures.

Defines figure dimensions, color palettes, typography, axis formatting
and panel labels for consistent presentation across figures.

Figures are saved in PDF and PNG formats by default.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

MM = 1.0 / 25.4
SINGLE_COL = 89 * MM
ONE_HALF_COL = 120 * MM
DOUBLE_COL = 183 * MM
MAX_HEIGHT = 247 * MM

# Color palette
BLUE = "#3B6FB0"
VERMILLION = "#D55E00"
GREEN = "#009E73"
PALETTE = [BLUE, VERMILLION, GREEN, "#CC79A7", "#E69F00", "#56B4E9"]


def apply() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 7,
        "axes.titlesize": 7,
        "axes.labelsize": 7,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,

        "axes.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.axisbelow": True,
        "axes.labelpad": 2.0,

        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.0,
        "ytick.major.size": 2.0,
        "xtick.major.pad": 1.5,
        "ytick.major.pad": 1.5,

        "lines.linewidth": 0.75,
        "lines.markersize": 2.5,
        "patch.linewidth": 0.5,

        "legend.frameon": False,
        "legend.handlelength": 1.2,
        "legend.handletextpad": 0.5,
        "legend.labelspacing": 0.3,
        "legend.borderpad": 0.0,

        "figure.dpi": 200,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.01,
        "savefig.facecolor": "white",

        # Preserve editable text in vector graphics
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def panel_letter(fig, x: float, y: float, letter: str, header: str | None = None):
    """Lower-case bold panel letter in figure coordinates, optional header text."""
    fig.text(x, y, letter, fontsize=8, fontweight="bold", ha="left", va="baseline")
    if header:
        fig.text(x + 0.017, y, header, fontsize=7, ha="left", va="baseline")


def tidy(ax, n_xticks: int = 4, n_yticks: int = 3):
    """Sparse, outward-tick axes with the top/right rules removed."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(n_xticks, prune=None))
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(n_yticks))
    return ax


def save(fig, stem, formats=("pdf", "png")):
    for ext in formats:
        fig.savefig(f"{stem}.{ext}")


def use_arial(math: bool = True) -> None:
    """
    Use Arial for text and mathematical expressions.

    Adjust subscript and superscript positioning and scaling
    for consistent typography across figures.

    Call after apply().
    """
    plt.rcParams.update({"font.family": ["Arial", "Helvetica", "DejaVu Sans"]})
    if not math:
        return
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial",
                         "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
                         "mathtext.fallback": "stixsans"})
    try:
        from matplotlib import _mathtext
    except ImportError:          # private module moved: keep matplotlib's own placement
        return
    if not hasattr(_mathtext, "TruetypeFonts"):
        return

    def _xheight(self, fontname, fontsize, dpi):
        return self.get_metrics(fontname, mpl.rcParams["mathtext.default"], "x",
                                fontsize, dpi).iceberg

    _mathtext.TruetypeFonts.get_xheight = _xheight
    # Scale subscripts and superscripts
    _mathtext.SHRINK_FACTOR = 5.0 / 7.0
