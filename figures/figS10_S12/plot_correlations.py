"""Plot selected internal-coordinate distributions and MI."""

KDE_WINDOWS = [(1.2948026958820504, 1.526041552995319), (1.3061307003529676, 1.5032270392647975), (108.6608031603782, 132.11881138955076), (91.91560394927586, 128.4403704723957)]

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from figures import plot_style as style

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "figS10_S12"

MM = 1 / 25.4
W, H = 178.0, 111.0

COLORS = ["#b0b0b0", "#1a9e6f", "#e8703a", "#cc79a7"]

TIERS = [
    "No selection",
    "COM penalty",
    r"$K=16$",
    r"$K=64$",
]

MARGINAL_LABELS = [
    ("CG-CD2 bond", r"SC1$_N$ + SC3$_N$"),
    ("CD1-CE1 bond", r"SC1$_N$ + SC2$_N$"),
    ("CB-CG-CD2 angle", r"SC1$_N$ + SC3$_N$"),
    ("N-CA-CB angle", r"BB$_N$ + SC1$_N$"),
]

MI_LABELS = [
    "Angles\nCG-CD1-CE1 ×\nCD1-CE1-CZ\nfrom SC2$_N$",
    "Dihedrals\nN-CA-CB-CG ×\nCA-CB-CG-CD2\nSC1$_N$ × SC3$_N$",
    "Dihedrals\nCA-CB-CG-CD1 ×\nCA-CB-CG-CD2\nSC1$_N$ × SC3$_N$",
    "Dihedrals\nN-CA-C-O ×\nN-CA-C-N(2)\nBB$_N$ × BB$_C$",
]

MARGINAL_YMAX = [23.0, 23.0, 0.22, 0.215]

MI_YLIM = [
    (0.223405, 0.447045),
    (0.179667, 0.419508),
    (0.305838, 1.993229),
    (0.561724, 1.146583),
]

MI_YTICKS = [
    (0.25, 0.30, 0.35, 0.40),
    (0.2, 0.3, 0.4),
    (0.5, 1.0, 1.5),
    (0.6, 0.8, 1.0),
]


def kde_fixed(values, h, x):
    """Gaussian KDE evaluated at a specified bandwidth."""
    y = np.zeros(len(x))

    for i in range(0, len(values), 2000):
        z = (
            x[:, None] - values[None, i:i + 2000]
        ) / h

        y += np.exp(-0.5 * z**2).sum(axis=1)

    return y / (len(values) * h * np.sqrt(2 * np.pi))


def density_curves(values, window):
    lo, hi = window
    span = hi - lo

    grid = np.linspace(
        lo - 0.2 * span,
        hi + 0.2 * span,
        600,
    )

    curves, bandwidths = [], []

    for v in values:
        inside = v[(v >= lo) & (v <= hi)]

        h = np.std(inside, ddof=1) * len(inside)**(-0.2)

        curves.append(kde_fixed(v, h, grid))
        bandwidths.append(h)

    return grid, np.array(curves), np.array(bandwidths)


def main():
    style.apply()
    style.use_arial()

    plt.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 10,
        "axes.linewidth": 1,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "savefig.bbox": "standard",
    })

    fig = plt.figure(figsize=(W * MM, H * MM))

    xs = [13.18, 54.31, 101.02, 142.16]
    width = 33.94

    def panel(i, top, height):
        return fig.add_axes([
            xs[i] / W,
            (H - top - height) / H,
            width / W,
            height / H,
        ])

    data = np.load(OUT / "crossbead_distributions.npz")

    grids, densities, bandwidths = [], [], []

    for i in range(4):
        ax = panel(i, 11.1, 36.0)

        grid, density, h = density_curves(
            data["values"][i], KDE_WINDOWS[i]
        )

        grids.append(grid)
        densities.append(density)
        bandwidths.append(h)

        for j, color in enumerate(COLORS):
            ax.plot(
                grid, density[j + 1],
                color=color, lw=1.4,
            )

        ax.plot(
            grid, density[0],
            color="black", ls="--", lw=1.3,
        )

        ax.set_xlim(grid[0], grid[-1])
        ax.set_ylim(0, MARGINAL_YMAX[i])

        if i < 2:
            ax.set_xticks([1.3, 1.4, 1.5])
            ax.set_yticks([0, 10, 20])
            ax.set_xlabel("Bond length (Å)")
        else:
            ax.set_xticks(
                [110, 120, 130] if i == 2 else [90, 110, 130]
            )
            ax.set_yticks([0, 0.1, 0.2])
            ax.set_xlabel("Bond angle (deg)")

        if i == 0:
            ax.set_ylabel(r"Density (Å$^{-1}$)")
        elif i == 2:
            ax.set_ylabel(r"Density (deg$^{-1}$)")

        ax.text(
            0.95, 0.96,
            "\n".join(MARGINAL_LABELS[i]),
            transform=ax.transAxes,
            ha="right", va="top",
            fontsize=10,
        )

        ax.text(
            0, 1.05, f"({chr(97 + i)})",
            transform=ax.transAxes,
            ha="right", fontsize=12, fontweight="bold",
        )

    for i in range(4):
        ax = panel(i, 63.37, 41.0)

        mi = data["mi_values"][i]

        ax.axhline(mi[0], color="black", ls="--", lw=1.3)

        ax.plot(
            np.arange(4), mi[1:],
            color="#3d3d3d", lw=0.9,
        )

        for j, color in enumerate(COLORS):
            ax.plot(
                j, mi[j + 1],
                marker="o", color=color,
                ms=4, mew=0,
            )

        ax.set_xlim(-0.25, 3.25)
        ax.set_ylim(*MI_YLIM[i])
        ax.set_yticks(MI_YTICKS[i])
        ax.set_xticks(np.arange(4))

        ax.set_xticklabels([
            "No sel.", "COM", r"$K=16$", r"$K=64$"
        ])

        if i == 0:
            ax.set_ylabel("MI (nats)")

        ax.text(
            0.95, 0.96 if i == 0 else 0.04,
            MI_LABELS[i],
            transform=ax.transAxes,
            ha="right",
            va="top" if i == 0 else "bottom",
            fontsize=10,
        )

        ax.text(
            0, 1.05, f"({chr(101 + i)})",
            transform=ax.transAxes,
            ha="right", fontsize=12, fontweight="bold",
        )

    handles = [
        Line2D(
            [0], [0], color="black",
            ls="--", lw=1.3, label="Reference MD",
        )
    ]

    for color, label in zip(COLORS, TIERS):
        handles.append(Line2D(
            [0], [0], color=color,
            lw=1.4, marker="o", ms=4,
            label=label,
        ))

    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
    )

    np.savez_compressed(
        OUT / "crossbead_kde.npz",
        grid=np.array(grids),
        density=np.array(densities),
        bandwidth=np.array(bandwidths),
    )

    stem = OUT / "crossbead_correlations"

    fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None})
    fig.savefig(stem.with_suffix(".png"), dpi=600)

    plt.close(fig)

    print(f"Saved {stem}.pdf")
    print(f"Saved {stem}.png")


if __name__ == "__main__":
    main()
