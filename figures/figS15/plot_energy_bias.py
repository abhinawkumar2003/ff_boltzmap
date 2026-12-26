"""
Plot paired potential energy bias during COM-restrained MD.

The energy difference is averaged over surviving configurations
at each relaxation time. Error bars represent 95% block-bootstrap
confidence intervals.

Run with

    python -m figures.figS15.plot_energy_bias
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from figures import plot_style as style


ROOT = Path(__file__).resolve().parents[2]

OUT = ROOT / "outputs" / "figS15"
DATA = OUT / "paired_energy_bias.csv"

WIDTH = 3.25
HEIGHT = 2.625
DPI = 600

TIERS = [
    (1, "#009E73", "COM penalty"),
    (16, "#D55E00", r"$K$ = 16"),
    (64, "#CC79A7", r"$K$ = 64"),
    (256, "#7B3294", r"$K$ = 256"),
]

LINE_WIDTH = 0.9
MARKER_SIZE = 4.0
CAP_SIZE = 2.4
ERROR_WIDTH = 0.9


def configure_style():
    """Configure typography and axis formatting."""

    style.apply()
    style.use_arial()

    plt.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.linewidth": 1.0,
        "axes.spines.left": True,
        "axes.spines.right": True,
        "axes.spines.top": True,
        "axes.spines.bottom": True,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.pad": 3.0,
        "ytick.major.pad": 3.0,
        "legend.fontsize": 10,
        "legend.frameon": False,
        "savefig.dpi": DPI,
        "savefig.bbox": "standard",
        "savefig.pad_inches": 0,
        "pdf.fonttype": 42,
    })


def plot_bias(ax, data):
    """Plot paired mean energy differences and confidence intervals."""

    ax.axhline(
        0,
        color="#6E6E6E",
        linewidth=0.5,
        zorder=0.4,
    )

    for K, color, _ in TIERS:

        subset = data.loc[data["K"] == K].sort_values("t_ps")

        time = subset["t_ps"].to_numpy()
        mean = subset["mean_kJ_per_mol"].to_numpy()
        lower = subset["ci95_lo_kJ_per_mol"].to_numpy()
        upper = subset["ci95_hi_kJ_per_mol"].to_numpy()

        error = np.vstack([
            mean - lower,
            upper - mean,
        ])

        ax.errorbar(
            time,
            mean,
            yerr=error,
            fmt="o-",
            color=color,
            linewidth=LINE_WIDTH,
            markersize=MARKER_SIZE,
            markerfacecolor=color,
            markeredgecolor="none",
            elinewidth=ERROR_WIDTH,
            capsize=CAP_SIZE,
            capthick=ERROR_WIDTH,
            zorder=3,
        )

    ax.set_xlim(-0.1, 2.1)
    ax.set_ylim(-2.361, 37.580)

    ax.set_xticks(
        [0, 0.5, 1.0, 1.5, 2.0],
        ["0.0", "0.5", "1.0", "1.5", "2.0"],
    )

    ax.set_yticks([0, 8, 16, 24, 32])

    ax.tick_params(top=False, right=False)

    ax.set_axisbelow(True)


def add_legend(fig):
    """Place the four selection levels inside the plotting area."""

    width_pt = WIDTH * 72
    height_pt = HEIGHT * 72

    for i, (_, color, label) in enumerate(TIERS):

        y = 178.842 - 12.0 * i

        line = Line2D(
            [142.0 / width_pt,
             153.34 / width_pt,
             164.68 / width_pt],
            [y / height_pt] * 3,
            transform=fig.transFigure,
            color=color,
            linewidth=LINE_WIDTH,
            marker="o",
            markevery=[1],
            markersize=MARKER_SIZE,
            markeredgewidth=0,
            solid_capstyle="butt",
        )

        fig.add_artist(line)

        fig.text(
            168.715 / width_pt,
            (y - 3.58) / height_pt,
            label,
            fontsize=10,
            ha="left",
            va="baseline",
        )


def main():

    configure_style()

    data = pd.read_csv(DATA)

    fig = plt.figure(
        figsize=(WIDTH, HEIGHT),
        dpi=DPI,
    )

    # Panel dimensions in points.
    ax = fig.add_axes([
        27.851 / 234,
        24.788 / 189,
        204.233 / 234,
        162.295 / 189,
    ])

    plot_bias(ax, data)

    fig.text(
        129.968 / 234,
        3.522 / 189,
        "Restrained MD time (ps)",
        fontsize=10,
        ha="center",
        va="baseline",
    )

    fig.text(
        10.608 / 234,
        105.935 / 189,
        r"Paired bias (kJ mol$^{-1}$)",
        rotation=90,
        rotation_mode="anchor",
        fontsize=10,
        ha="center",
        va="baseline",
    )

    add_legend(fig)

    stem = OUT / "paired_energy_bias"

    style.save(fig, str(stem))

    plt.close(fig)

    print(f"Figure size: {WIDTH * 25.4:.3f} x "
          f"{HEIGHT * 25.4:.3f} mm")

    print(f"Saved {stem}.pdf")
    print(f"Saved {stem}.png")


if __name__ == "__main__":
    main()
