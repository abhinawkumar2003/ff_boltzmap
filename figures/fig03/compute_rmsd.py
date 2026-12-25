#!/usr/bin/env python3
"""
Calculate per-atom RMSD and bead center-of-mass deviations for teacher-forced backmapping predictions.

Atomic displacements are calculated relative to the corresponding reference configurations without structural alignment.

Per-atom RMSD values are calculated over 10,000 configurations.
Confidence intervals are estimated using block bootstrap resampling.

The distribution of bead center-of-mass deviations is characterized using histograms and Gaussian kernel density estimation.
"""

import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("BOLTZMAP_DATA", ROOT / "data"))

OUT = ROOT / "outputs" / "fig03"
OUT.mkdir(parents=True, exist_ok=True)

REF_PDB = DATA / "topology" / "FF_emin.pdb"
REF_TRAJ = OUT / "ref_stride5_10k.nc"
PRED_DIR = OUT / "pdb"



FILES = {"BB_N": "bbn", "BB_C": "bbc", "SC1_N": "sc1n", "SC1_C": "sc1c",
         "SC2_N": "sc2n", "SC2_C": "sc2c", "SC3_N": "sc3n", "SC3_C": "sc3c"}
ATOMS = {"BB": "N C O CA H HA H1 H2 H3 OXT", "SC1": "CB HB2 HB3 CG CD1 HD1",
         "SC2": "CE1 HE1 CZ HZ", "SC3": "CD2 HD2 CE2 HE2"}
ORDER = ["BB_N", "BB_C", "SC1_N", "SC1_C", "SC2_N", "SC2_C", "SC3_N", "SC3_C"]   # as y.py
BLOCK, N_BOOT, SEED = 500, 4000, 20261111
HIST_BINS = np.linspace(0, 2.0, 45)
XK = np.linspace(0, 2.0, 300)


def selection(label):
    bead, term = label.split("_")
    return f"name {ATOMS[bead]} and resid {1 if term == 'N' else 2}"


def distances(label):
    """(atom names, d [frames x atoms], COM deviation [frames], checks) for one bead."""
    import MDAnalysis as mda
    import warnings
    warnings.filterwarnings("ignore")
    sim = mda.Universe(str(REF_PDB), str(REF_TRAJ))
    pred = mda.Universe(str(PRED_DIR / f"multi_model_output_{FILES[label]}.pdb"))
    n = len(sim.trajectory)
    if n != 10000 or len(pred.trajectory) != n:
        raise SystemExit(f"{label}: {len(pred.trajectory)} models vs {n} reference frames "
                         f"(expected 10,000 each)")
    s, p = sim.select_atoms(selection(label)), pred.select_atoms(selection(label))
    # FF_emin.pdb calls the third ammonium H of residue 1 "H", the decoded PDBs "H1" (same slot,
    # 9th atom of the residue); y.py pairs the atoms by order and relabels it H1
    ref_names = ["H1" if (a == "H" and label == "BB_N") else a for a in s.names]
    same = (ref_names == list(p.names) and list(s.resids) == list(p.resids)
            and list(s.indices) == list(p.indices) and np.array_equal(s.masses, p.masses))
    d = np.empty((n, len(s)))
    com = np.empty(n)
    for i in range(n):
        sim.trajectory[i]
        pred.trajectory[i]
        d[i] = np.linalg.norm(p.positions - s.positions, axis=1)
        com[i] = np.linalg.norm(p.center_of_mass() - s.center_of_mass())
    return label, list(s.names), d, com, same, s.masses.copy()


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with Pool(8) as pool:
        res = {r[0]: r[1:] for r in pool.map(distances, ORDER)}
    rng = np.random.default_rng(SEED)
    out, lines, tops = {}, [], []
    for label in ORDER:                                   # RNG drawn in y.py's order
        names, d, com, same, masses = res[label]
        if not same:
            raise SystemExit(f"{label}: reference and prediction selections differ")
        n = d.shape[0]
        msd = (d ** 2).mean(0)
        nb = n // BLOCK
        bmsd = (d[:nb * BLOCK] ** 2).reshape(nb, BLOCK, -1).mean(1)
        boot = np.sqrt(bmsd[rng.integers(0, nb, size=(N_BOOT, nb))].mean(1))
        rmsd = np.sqrt(msd)
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        shown = ["H1" if (a == "H" and label == "BB_N") else a for a in names]
        lines.append(f"{label:6s} RMSD [95% CI]: " + ", ".join(
            f"{a} {r:.3f} [{lo_:.3f},{hi_:.3f}]" for a, r, lo_, hi_ in zip(shown, rmsd, lo, hi)))
        tops.append(float(np.max(hi)))
        counts, _ = np.histogram(com, bins=HIST_BINS, density=True)
        valid = com[(com >= 0) & (com <= 2.0)]
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(valid, bw_method="scott")
        out.update({f"{label}/atoms": np.array(names), f"{label}/shown": np.array(shown),
                    f"{label}/d": d, f"{label}/com": com, f"{label}/rmsd": rmsd,
                    f"{label}/ci_lo": lo, f"{label}/ci_hi": hi, f"{label}/masses": masses,
                    f"{label}/hist": counts, f"{label}/kde": kde(XK),
                    f"{label}/kde_bw": np.array(np.sqrt(kde.covariance[0, 0])),
                    f"{label}/n_valid": np.array(len(valid))})
    hist_peak = max(max(out[f"{b}/hist"].max(), out[f"{b}/kde"].max()) for b in ORDER)
    lines.append(f"Shared bar  y-limit : {max(tops) * 1.30:.2f} Å")
    lines.append(f"Shared hist x-limit : {min(max(out[f'{b}/com'].max() for b in ORDER) * 1.1, 2.0):.2f} Å")
    lines.append(f"Shared hist y-limit : {hist_peak * 1.12:.2f}")
    for label in ORDER:
        com = out[f"{label}/com"]
        lines.append(f"{label:6s} COM RMSD {np.sqrt(np.mean(com ** 2)):.3f} A (median deviation "
                     f"{np.median(com):.3f}; {int((com > 2.0).sum())} frames > 2 A, outside the "
                     f"plotted range; max {com.max():.2f})")
    np.savez_compressed(
        OUT / "fig03_clean_data.npz",
        order=np.array(ORDER),
        hist_bins=HIST_BINS,
        xk=XK,
        block=np.array(BLOCK),
        n_boot=np.array(N_BOOT),
        seed=np.array(SEED),
        n_frames=np.array(n),
        **out
    )

    txt = "\n".join(lines) + "\n"

    (OUT / "rmsd_summary.txt").write_text(txt)

    print(txt)


if __name__ == "__main__":
    sys.exit(main())
