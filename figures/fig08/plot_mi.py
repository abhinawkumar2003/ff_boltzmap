"""Plot average cross-bead mutual information across selection tiers."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from figures import plot_style as style

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/fig08"

TIERS = ("ref", "nosel", "com", "k16", "k64")

TITLES = (
    "reference MD",
    "no selection",
    "COM penalty\n($K$ = 1)",
    "+ energy sel.\n$K$ = 16",
    "+ energy sel.\n$K$ = 64",
)

BODY, NOTE = 6.5, 6.0
INK = "#222222"
GRAY = "#D3D3D3"


def configure_style():
    style.apply()

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.fallback": "stixsans",
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.edgecolor": INK,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "savefig.bbox": "standard",
        "savefig.pad_inches": 0,
    })


def bead_label(name):
    stem, term = name.split("_")
    return rf"{stem}$_\mathrm{{{term.upper()}}}$"


def draw(matrices, beads):

    off = np.triu_indices(8, 1)
    vmax = np.ceil(matrices["ref"][off].max() * 1000 - 1e-9) / 1000

    cmap = matplotlib.colormaps["Blues"].copy()
    cmap.set_bad(GRAY)

    labels = [bead_label(b) for b in beads]

    fig = plt.figure(figsize=(504 / 72, 150 / 72))

    gs = fig.add_gridspec(
        1, 6,
        width_ratios=[1] * 5 + [0.09],
        left=0.075, right=0.915,
        bottom=0.215, top=0.825,
        wspace=0.22,
    )

    for k, (tier, title) in enumerate(zip(TIERS, TITLES)):
        ax = fig.add_subplot(gs[0, k])

        im = ax.imshow(
            np.ma.masked_array(
                matrices[tier],
                mask=np.eye(8, dtype=bool),
            ),
            cmap=cmap,
            vmin=0,
            vmax=vmax,
            interpolation="nearest",
        )

        for b in range(8):
            ax.add_patch(Rectangle(
                (b - 0.5, b - 0.5), 1, 1,
                fill=False, ec=INK, lw=0.45, zorder=3,
            ))

        ax.set_xticks(range(8))
        ax.set_yticks(range(8))
        ax.set_xticklabels(labels, fontsize=NOTE, rotation=90)
        ax.set_yticklabels(
            labels if k == 0 else [""] * 8,
            fontsize=NOTE,
        )
        ax.tick_params(length=0, pad=1.5)
        ax.set_title(title, fontsize=BODY, pad=3)

    cax = fig.add_subplot(gs[0, -1])
    cb = fig.colorbar(im, cax=cax, extend="max")

    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(
        labelsize=NOTE, length=2, width=0.5, pad=1.5
    )
    cb.set_label(
        "average MI (nats)", fontsize=NOTE, labelpad=3
    )

    print(f"Color scale: 0–{vmax:.3f} nats")

    return fig


def main():
    configure_style()

    with np.load(OUT / "mi_matrices.npz") as z:
        beads = z["beads"]
        matrices = {
            tier: z[f"cell__{tier}"] for tier in TIERS
        }

    fig = draw(matrices, beads)
    style.save(fig, str(OUT / "cross_bead_mi"))
    plt.close(fig)

    off = np.triu_indices(8, 1)
    ref = matrices["ref"][off]

    print("\nCross-bead MI agreement with reference")
    print(f"{'Tier':12s} {'Pearson r':>12s} {'RMSE (nats)':>14s}")

    for tier in TIERS[1:]:
        v = matrices[tier][off]
        r = np.corrcoef(ref, v)[0, 1]
        rmse = np.sqrt(np.mean((v - ref)**2))
        print(f"{tier:12s} {r:12.4f} {rmse:14.6f}")

    print("\nSaved", OUT / "cross_bead_mi.pdf")


if __name__ == "__main__":
    main()
