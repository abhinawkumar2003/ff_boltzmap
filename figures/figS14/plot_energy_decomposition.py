"""
Plot the potential-energy components of the reference MD and of the
directly generated (pure flow) structures (Figure S14).

Data: the 10,000 CG frames of the main text (source frames 0, 5, ...,
49,995). The reference set has all 10,000 frames; the generated set has
9,999, because the decode of CG frame 21,775 has non-finite coordinates.
Energies are ff15ipq + GBn2 (OpenMM, kJ/mol), with the Lennard-Jones and
Coulomb parts of the non-bonded energy separated:

    data/energies/energy_components_split_reference_10k.csv
    data/energies/energy_components_split_generated_10k.csv

compute_split_energy.py recomputes the LJ and Coulomb columns into
outputs/figS14/; plot those with --energies outputs/figS14.

Seven panels: (a) Total, (b) Bond, (c) Angle, (d) Dihedral, (e) LJ,
(f) Coulomb, (g) GB, with the legend in the free eighth slot.

Histogram rules (as in the paper):
  * window: the full reference range, stretched to the generated set's
    central 99 % but by no more than 2 reference spans on either side,
    plus 3 % padding (robust_window);
  * 120 equal bins across the window;
  * values outside the window are skipped, and each value inside weighs
    1 / (N x bin width) with N the whole set, so the area inside a panel
    is the share of the set inside the window;
  * y limit 1.12 x the highest bin of either set.

Outputs (outputs/figS14/):
    energy_decomposition.pdf, energy_decomposition.png
    energy_decomposition_summary.csv   window and share outside it
"""

import argparse
import csv
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from figures import plot_style


ROOT = Path(__file__).resolve().parents[2]

DATA = Path(os.environ.get("BOLTZMAP_DATA", ROOT / "data"))

OUT = ROOT / "outputs" / "figS14"

# Panel order: letter, CSV column, panel name
COMPONENTS = [
    ("a", "total", "Total"),
    ("b", "bond", "Bond"),
    ("c", "angle", "Angle"),
    ("d", "dihedral", "Dihedral"),
    ("e", "lj", "LJ"),
    ("f", "coulomb", "Coulomb"),
    ("g", "gb", "GB"),
]

PCT = 99.0          # central band of the generated set that may stretch the window
EXPAND = 2.0        # at most this many reference spans beyond the reference range
N_BINS = 120
YLIM_FACTOR = 1.12

MISSING_DECODE = 21775

STYLE = {
    "Reference": dict(color=plot_style.BLUE, fill=True),
    "Generated": dict(color=plot_style.VERMILLION, fill=False),
}

FILL_ALPHA = 0.30
STEP_LW = 0.7
KEY_LW = 0.9

# Type sizes (pt)
FS = dict(tick=7.5, name=9.0, axis=8.5, legend=8.5, letter=10.0)

# Layout (mm, measured from the top-left corner of the page)
W, H = 85.0, 164.97
FRAME_W, FRAME_H = 27.29, 25.45
COL_X = (11.99, 56.58)                      # left edge of each column's frames
ROW_TOP = (5.46, 47.46, 89.45, 131.40)      # top edge of each row's frames
LETTER_DX = 11.3                            # panel letter left of the frame
LEGEND_CENTRE = (65.6, 143.9)


def robust_window(series, pct, expand):
    """Axis window anchored on the reference distribution."""

    ref = series["Reference"]

    lo, hi = float(ref.min()), float(ref.max())

    span = hi - lo or 1.0

    lo_cap, hi_cap = lo - expand * span, hi + expand * span

    tail = (100 - pct) / 2

    for label, v in series.items():
        if label == "Reference" or v.size == 0:
            continue
        a, b = np.percentile(v, [tail, 100 - tail])
        lo = min(lo, max(float(a), lo_cap))
        hi = max(hi, min(float(b), hi_cap))

    pad = 0.03 * (hi - lo)

    return lo - pad, hi + pad


def load(energy_dir):
    """Reference and generated energies of the 10,000 CG frames."""

    frames = np.arange(0, 50000, 5)

    sets = {}

    for label, kind in (("Reference", "reference"), ("Generated", "generated")):

        table = pd.read_csv(
            energy_dir / f"energy_components_split_{kind}_10k.csv"
        )

        assert table["frame"].is_unique

        sets[label] = table

    assert np.array_equal(sets["Reference"]["frame"].to_numpy(), frames)

    missing = sorted(set(frames) - set(sets["Generated"]["frame"]))

    assert missing == [MISSING_DECODE], missing

    for table in sets.values():
        cols = [c for _, c, _ in COMPONENTS]
        assert np.isfinite(table[cols].to_numpy(float)).all()

    return sets


def set_style():
    """House style, Arial text, page = canvas."""

    plot_style.apply()

    plot_style.use_arial()

    plt.rcParams.update({"savefig.bbox": "standard", "savefig.pad_inches": 0.0})


def panel(fig, i, letter, column, name, sets, summary):
    """Draw one energy component."""

    row, col = divmod(i, 2)

    left = COL_X[col] / W
    bottom = 1 - (ROW_TOP[row] + FRAME_H) / H

    ax = fig.add_axes([left, bottom, FRAME_W / W, FRAME_H / H])

    values = {
        label: table[column].to_numpy(dtype=float)
        for label, table in sets.items()
    }

    lo, hi = robust_window(values, PCT, EXPAND)

    edges = np.linspace(lo, hi, N_BINS + 1)

    peak = 0.0

    for label, v in values.items():

        style = STYLE[label]

        inside = v[(v >= lo) & (v <= hi)]

        weights = np.full(inside.size, 1.0 / (v.size * (edges[1] - edges[0])))

        if style["fill"]:
            ax.hist(inside, bins=edges, weights=weights, histtype="stepfilled",
                    facecolor=style["color"], alpha=FILL_ALPHA,
                    edgecolor="none")

        counts, _, _ = ax.hist(inside, bins=edges, weights=weights,
                               histtype="step", edgecolor=style["color"],
                               linewidth=STEP_LW)

        peak = max(peak, float(counts.max()))

        summary.append({
            "panel": letter,
            "component": name,
            "set": label,
            "n": v.size,
            "window_lo": lo,
            "window_hi": hi,
            "below_window": int((v < lo).sum()),
            "above_window": int((v > hi).sum()),
            "fraction_outside": float(((v < lo) | (v > hi)).mean()),
        })

    ax.text(-LETTER_DX / FRAME_W, 1.10, letter, transform=ax.transAxes,
            fontsize=FS["letter"], fontweight="bold", ha="left",
            va="baseline")

    ax.text(0.03, 1.06, name, transform=ax.transAxes, fontsize=FS["name"],
            ha="left", va="baseline")

    ax.set_xlabel(r"$E$ (kJ mol$^{-1}$)", fontsize=FS["axis"])
    ax.set_ylabel("Probability density", fontsize=FS["axis"])

    ax.set_xlim(lo, hi)
    ax.set_ylim(0, YLIM_FACTOR * peak)

    plot_style.tidy(ax)

    ax.tick_params(labelsize=FS["tick"])


def main():

    parser = argparse.ArgumentParser(description="Figure S14")

    parser.add_argument(
        "--energies", type=Path, default=DATA / "energies",
        help="folder with energy_components_split_*_10k.csv "
             "(default: data/energies)",
    )

    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    print(f"Energies from {args.energies}\n")

    sets = load(args.energies)

    set_style()

    fig = plt.figure(figsize=(W * plot_style.MM, H * plot_style.MM))

    summary = []

    for i, (letter, column, name) in enumerate(COMPONENTS):
        panel(fig, i, letter, column, name, sets, summary)

    handles = [
        Line2D([], [], color=STYLE[label]["color"], linewidth=KEY_LW,
               label=label)
        for label in sets
    ]

    fig.legend(handles=handles, loc="center", ncols=1, fontsize=FS["legend"],
               bbox_to_anchor=(LEGEND_CENTRE[0] / W, 1 - LEGEND_CENTRE[1] / H))

    stem = OUT / "energy_decomposition"

    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.png", dpi=600)

    plt.close(fig)

    with open(OUT / "energy_decomposition_summary.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    print(f"{'':3s}{'component':10s}{'window (kJ/mol)':>24s}"
          f"{'reference out':>15s}{'generated out':>15s}")

    for k in range(0, len(summary), 2):
        r, g = summary[k], summary[k + 1]
        print(f"{r['panel']:3s}{r['component']:10s}"
              f"{r['window_lo']:11.2f} {r['window_hi']:11.2f}"
              f"{100 * r['fraction_outside']:14.2f}%"
              f"{100 * g['fraction_outside']:14.2f}%")

    print(f"\nSaved {stem}.pdf, {stem}.png and "
          f"{OUT / 'energy_decomposition_summary.csv'}")


if __name__ == "__main__":
    main()
