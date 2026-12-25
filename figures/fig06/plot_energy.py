"""
Plot potential-energy distributions and the evolution of
generated configurations during COM-restrained molecular dynamics.

Panel (a) compares reference and directly generated configurations.
Panel (b) reports the percentages of configurations below and above
the maximum reference energy and those for which MD failed.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from figures import plot_style as style


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "fig06"
DATA = OUT / "energy_relaxation.npz"

MM = 1.0 / 25.4

# Figure dimensions in millimetres
WIDTH = 178.0
HEIGHT = 65.0

# Colors
REFERENCE = "#3B6FB0"
REFERENCE_FILL = "#CEDBEB"
GENERATED = "#D55E00"
ABOVE = "#F5D7BF"
FAILED = "#BBBBBB"

BAR_WIDTH = 0.72


def configure_style():
    """Set the typography and line widths."""
    style.apply()
    style.use_arial()

    plt.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "axes.linewidth": 1.0,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.pad": 3,
        "ytick.major.pad": 3,
        "axes.labelpad": 3,
        "axes.grid": False,
        "savefig.bbox": "standard",
        "savefig.pad_inches": 0,
        "path.simplify": False,
    })


def axes_mm(fig, left, bottom, width, height):
    """Create an axis using dimensions in millimetres."""
    return fig.add_axes([
        left / WIDTH,
        bottom / HEIGHT,
        width / WIDTH,
        height / HEIGHT,
    ])


def plot_distributions(ax, data):
    """Plot the potential-energy probability densities."""
    edges = data["edges"]
    ref = data["density_reference"]
    gen = data["density_generated"]

    ax.stairs(
        ref,
        edges,
        fill=True,
        facecolor=REFERENCE_FILL,
        edgecolor=REFERENCE,
        linewidth=0.9,
    )

    ax.stairs(
        gen,
        edges,
        color=GENERATED,
        linewidth=1.1,
    )

    ax.set_xlim(-300, 200)
    ax.set_ylim(0, 0.025)

    ax.set_xticks([-200, -100, 0, 100, 200])
    ax.set_yticks([0, 0.01, 0.02])
    ax.set_yticklabels(["0", "0.01", "0.02"])

    ax.set_xlabel("Potential energy (kJ mol⁻¹)")
    ax.set_ylabel("Density (mol kJ⁻¹)")

    handles = [
        Patch(
            facecolor=REFERENCE_FILL,
            edgecolor=REFERENCE,
            linewidth=0.9,
            label="Reference MD",
        ),
        Line2D(
            [0], [0],
            color=GENERATED,
            linewidth=1.6,
            label="No selection",
        ),
    ]

    ax.legend(
        handles=handles,
        loc="upper right",
        frameon=False,
        handlelength=1.7,
        handletextpad=0.5,
        labelspacing=0.25,
        borderaxespad=0.5,
    )


def plot_relaxation(ax, data):
    """Plot the population of each energy class during restrained MD."""
    times = data["plot_time_ps"]
    below, above, failed = data["plot_percentages"]

    x = np.arange(len(times))

    ax.bar(
        x, below,
        width=BAR_WIDTH,
        color=GENERATED,
        edgecolor="none",
    )

    ax.bar(
        x, above,
        bottom=below,
        width=BAR_WIDTH,
        color=ABOVE,
        edgecolor="none",
    )

    ax.bar(
        x, failed,
        bottom=below + above,
        width=BAR_WIDTH,
        color=FAILED,
        edgecolor="none",
    )

    ax.set_xlim(-0.5, len(times) - 0.5)
    ax.set_ylim(0, 100)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{t:g}" for t in times])
    ax.set_yticks([0, 20, 40, 60, 80])

    ax.set_xlabel("Time (ps)")
    ax.set_ylabel("CG configurations (%)")

    handles = [
        Patch(
            facecolor=GENERATED,
            label="Below reference maximum",
        ),
        Patch(
            facecolor=ABOVE,
            label="Above reference maximum",
        ),
        Patch(
            facecolor=FAILED,
            label="Failed",
        ),
    ]

    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0, 1.025),
        ncol=2,
        frameon=False,
        handlelength=0.9,
        handletextpad=0.4,
        columnspacing=0.9,
        labelspacing=0.25,
        borderaxespad=0,
    )


def main():
    configure_style()

    fig = plt.figure(
        figsize=(WIDTH * MM, HEIGHT * MM)
    )

    ax_a = axes_mm(fig, 14.0, 10.0, 70.25, 48.0)
    ax_b = axes_mm(fig, 98.5, 10.0, 79.0, 39.6)

    with np.load(DATA) as data:
        plot_distributions(ax_a, data)
        plot_relaxation(ax_b, data)

    for x, letter, title in [
        (0.6, "(a)", "As decoded"),
        (88.0, "(b)", "Restrained MD"),
    ]:
        fig.text(
            x / WIDTH, 60.0 / HEIGHT,
            letter,
            fontsize=12,
            fontweight="bold",
            ha="left",
            va="baseline",
        )

        fig.text(
            (x + 7.0) / WIDTH, 60.0 / HEIGHT,
            title,
            fontsize=11,
            ha="left",
            va="baseline",
        )

    stem = OUT / "restrained_4ps_noselection"

    style.save(fig, str(stem))
    plt.close(fig)

    print(f"Saved {stem}.pdf")
    print(f"Saved {stem}.png")


if __name__ == "__main__":
    main()
