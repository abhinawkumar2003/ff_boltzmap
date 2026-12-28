"""
Plot backbone and Phe-2 side-chain free-energy surfaces of the
reference MD, the directly generated (pure flow) structures, and the
generated structures reweighted to the Boltzmann distribution
(Figure S17).

Frames: all 50,000 frames of the single-molecule reference MD and the
pure-flow decodes of the same 50,000 CG frames. A generated structure is
usable if its coordinates, its energy and its log q are finite
(49,987 of 50,000).

Reweighting (pooled over all usable structures):

    ln w = -beta U - ln q

with U the potential energy (ff15ipq + GBn2, kJ/mol) and ln q the
flow's log-probability of the structure. To keep a handful of
structures from carrying all the weight, ln w is capped at its 99.5th
percentile (--clip).

Rows: (a) Ramachandran (phi_2, psi_1) and (b) Phe-2 rotamer
(chi_1, chi_2 of residue 2, not folded). Each panel is a 48 x 48
histogram on [-180, 180] degrees, drawn as
dG = -RT ln(P / P_max) (0-4.5 kcal/mol, 300 K) with contours at 1, 2
and 3 kcal/mol. The labels give the Jensen-Shannon divergence (nats)
from the reference MD and, for the reweighted panels, the Kish ESS.

Outputs (outputs/figS17/):
    rama_rotamer_reweighted.pdf, rama_rotamer_reweighted.png
    rama_rotamer_reweighted_data.npz   histograms, free energies, JS, ESS
"""

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import netCDF4
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator

from figures.fig05.compute_dihedrals import dihedral, free_energy, js


ROOT = Path(__file__).resolve().parents[2]

DATA = Path(os.environ.get("BOLTZMAP_DATA", ROOT / "data"))

OUT = ROOT / "outputs" / "figS17"

REFERENCE = DATA / "reference/single_50k/traj_single_ff_50000frames.nc"

DECODES = (
    DATA / "decodes/pure_flow_50k"
    / "backmapped_single_mol_BAT_cg_trajectory_all_50000_all_all.npz"
)

ENERGIES = DATA / "energies/energy_components_generated_50k.csv"

INDICES = DATA / "caches/dihedral_indices.npz"

BETA = 1.0 / (0.008314462618 * 300.0)    # 1/(kJ/mol)

NB = 48
GMAX = 4.5                              # kcal/mol, top of the colour scale

EDGES = np.linspace(-180, 180, NB + 1)

# Rows: x angle, y angle, x label, y label, row name
MAPS = [
    ("phi2", "psi1", r"$\phi_2$", r"$\psi_1$", "Ramachandran"),
    ("chi1_2", "chi2_2", r"$\chi_1$", r"$\chi_2$", "Phe-2 rotamer"),
]

MM = 1 / 25.4


def angles(X, indices):
    """The dihedral angles (degrees) of every structure in X."""

    return {name: dihedral(X, indices[name]) for name in indices}


def kish_ess(lw, mask):
    """Kish ESS, 1 / sum w^2, of the normalised weights exp(lw[mask])."""

    w = np.exp(lw[mask] - lw[mask].max())
    w = w / w.sum()

    return 1.0 / np.sum(w ** 2)


def histogram(x, y, mask, lw=None):
    """Normalised 48 x 48 histogram, optionally weighted by exp(lw)."""

    m = mask & np.isfinite(x) & np.isfinite(y)

    w = np.exp(lw[m] - lw[m].max()) if lw is not None else None

    H, _, _ = np.histogram2d(x[m], y[m], bins=[EDGES, EDGES], weights=w)

    return H / H.sum()


def load(clip):
    """Angles of both ensembles and the capped log weights."""

    with np.load(INDICES) as z:
        indices = {name: z[name] for name in z.files}

    with netCDF4.Dataset(REFERENCE) as nc:
        XR = np.array(nc.variables["coordinates"][:]).astype(np.float64)

    archive = np.load(DECODES)

    assert np.array_equal(archive["frame_index"], np.arange(len(XR)))

    XG = archive["coords"].astype(np.float64)

    log_q = archive["log_prob"].astype(np.float64)

    table = pd.read_csv(ENERGIES)

    U = np.full(len(XG), np.nan)
    U[table["frame"].to_numpy(int)] = table["total_kJ_per_mol"].to_numpy(float)

    usable = (np.isfinite(XG).all(axis=(1, 2)) & np.isfinite(U)
              & np.isfinite(log_q))

    lw = np.where(usable, -BETA * U - log_q, -np.inf)

    cap = np.percentile(lw[usable], clip)

    n_capped = int((lw[usable] > cap).sum())

    lw_capped = np.minimum(lw, cap)

    print(f"reference {len(XR)} frames; generated {int(usable.sum())} "
          f"usable of {len(XG)}")
    print(f"log-weight cap at P{clip:g}: caps {n_capped} structures "
          f"({100 * n_capped / usable.sum():.3f}%)")
    print(f"ESS uncapped {kish_ess(lw, usable):.1f} -> capped "
          f"{kish_ess(lw_capped, usable):.1f} of {int(usable.sum())}")

    gen = angles(XG, indices)

    cases = {
        "Reference MD": (angles(XR, indices), None, np.ones(len(XR), bool)),
        "No selection": (gen, None, usable),
        f"Reweighted, P{clip:g}": (gen, lw_capped, usable),
    }

    return cases


def set_style():
    """Type and line settings of the figure."""

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 7,
        "axes.linewidth": 0.5,
        "axes.labelsize": 6.5,
        "axes.titlesize": 6.5,
        "xtick.labelsize": 5.5,
        "ytick.labelsize": 5.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 1.8,
        "ytick.major.size": 1.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def main():

    parser = argparse.ArgumentParser(description="Figure S17")

    parser.add_argument(
        "--clip", type=float, default=99.5,
        help="cap ln w at this percentile of the usable structures "
             "(default 99.5, the paper's)",
    )

    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    cases = load(args.clip)

    names = list(cases)

    set_style()

    fig, axes = plt.subplots(2, 3, figsize=(120 * MM, 74 * MM), dpi=600)

    fig.patch.set_facecolor("white")

    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("white")

    centres = 0.5 * (EDGES[1:] + EDGES[:-1])

    P_all = np.zeros((2, 3, NB, NB))
    JS_all = np.full((2, 2), np.nan)

    for ri, (a1, a2, xl, yl, row_name) in enumerate(MAPS):

        ref_angles, _, ref_mask = cases["Reference MD"]

        P_ref = histogram(ref_angles[a1], ref_angles[a2], ref_mask)

        for ci, name in enumerate(names):

            ax = axes[ri, ci]

            ang, lw, mask = cases[name]

            P = histogram(ang[a1], ang[a2], mask, lw)

            P_all[ri, ci] = P

            dG = free_energy(P)

            im = ax.pcolormesh(EDGES, EDGES, dG.T, cmap=cmap, vmin=0,
                               vmax=GMAX, shading="flat", rasterized=True)

            ax.contour(centres, centres, dG.T, levels=[1, 2, 3],
                       colors="white", linewidths=0.35, alpha=0.8)

            ax.set_xlim(-180, 180)
            ax.set_ylim(-180, 180)
            ax.set_aspect("equal")

            ax.xaxis.set_major_locator(MultipleLocator(90))
            ax.yaxis.set_major_locator(MultipleLocator(90))

            if name != "Reference MD":

                JS_all[ri, ci - 1] = js(P, P_ref)

                label = f"JS {js(P, P_ref):.4f}"

                if lw is not None:
                    label += f"\nESS {kish_ess(lw, mask):.0f} of {int(mask.sum()):,}"

                ax.text(0.97, 0.04, label, transform=ax.transAxes,
                        ha="right", va="bottom", fontsize=5.6, color="white",
                        linespacing=1.25,
                        path_effects=[pe.withStroke(linewidth=1.1,
                                                    foreground="#3a3a3a")])

            if ri == 0:
                ax.set_title(name, loc="left", pad=3)

            ax.set_xlabel(f"{xl} (°)", labelpad=1.5)

            if ci == 0:
                ax.set_ylabel(f"{row_name}\n{yl} (°)", fontsize=6.5,
                              labelpad=1.5)

        axes[ri, 0].text(-0.42, 1.14, "ab"[ri],
                         transform=axes[ri, 0].transAxes, fontsize=8,
                         fontweight="bold", va="top")

        print(f"{row_name}: JS no selection {JS_all[ri, 0]:.4f}, "
              f"reweighted {JS_all[ri, 1]:.4f} (nats)")

    fig.subplots_adjust(left=0.115, right=0.875, top=0.925, bottom=0.095,
                        wspace=0.30, hspace=0.34)

    cax = fig.add_axes([0.900, 0.28, 0.018, 0.44])

    cb = fig.colorbar(im, cax=cax)

    cb.set_label("$\\Delta G$ (kcal mol$^{-1}$)", fontsize=6, labelpad=3)
    cb.ax.tick_params(labelsize=5.6, width=0.5, length=2)
    cb.outline.set_linewidth(0.5)

    stem = OUT / "rama_rotamer_reweighted"

    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", facecolor="white", bbox_inches="tight")

    plt.close(fig)

    _, lw, mask = cases[names[2]]

    dG_all = np.array([
        [np.ma.filled(free_energy(P_all[r, c]), np.nan) for c in range(3)]
        for r in range(2)
    ])

    np.savez_compressed(
        f"{stem}_data.npz",
        P=P_all,
        dG_kcal=dG_all,
        JS=JS_all,
        ess=kish_ess(lw, mask),
        n_usable=int(mask.sum()),
        clip_percentile=args.clip,
        edges=EDGES,
        rows=np.array([m[4] for m in MAPS]),
        columns=np.array(names),
    )

    print(f"\nSaved {stem}.pdf, {stem}.png and {stem}_data.npz")


if __name__ == "__main__":
    main()
