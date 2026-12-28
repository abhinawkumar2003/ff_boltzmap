"""
Calculate the effective sample sizes (ESS) and kept-structure energies
of Table 1 for every selection stage and every run.

Table 1 has five rows (selection stages) and four runs per row: the
paper's own decode (marked with a dagger in the paper) and three
independent replicate decodes r1-r3 of the same 10,000 CG frames.

    row              paper run                    replicate runs
    pure flow        decodes/pure_flow_50k        replicates/noselection_r{1,2,3}
    bead level K=1   decodes/com_k1_50k           replicates/bead_r{1,2,3}
    K = 16           decodes/molsel_k16_10k       replicates/k16_r{1,2,3}
    K = 64           decodes/molsel_k64_10k       replicates/k64_r{1,2,3}_s{1,2}
    K = 256          decodes/molsel_k256_10k      replicates/k256_r{1,2,3}

Frames
------
The 10,000 CG frames are the source frames 0, 5, ..., 49,995 of the
50,000-frame CG trajectory. Source frames 21775, 34005 and 36865 are
dropped from every row: the paper's pure-flow decode has no usable
weight for them (one structure has non-finite coordinates, two have
log q = -inf). A run then uses the remaining frames on which its weight
is finite (9,997 for every run except the three pure-flow replicates).

Plain-Boltzmann log weight of the kept structure (one per frame)
-----------------------------------------------------------------
    pure flow:  ln w = -beta U - ln q
    K = 1:      ln w = -beta U - S + kappa sum_b E_b
    K > 1:      ln w = LSE_j A_j - ln K + kappa sum_b E_b(x_J)

with A_j = -beta U_j - S_j the stored candidate log weights
(log_w_cand), J the decode's own selected candidate, S the bead-level
selection term, kappa = 2e4 A^-2 and E_b = |COM_b(x) - R_b|^2 the
squared distance of bead b's centre of mass from its CG site. beta is
1/kT at 300 K. For the paper decodes kappa E_b is calculated from the
kept coordinates; the replicate decodes store it (kE_cand).

ESS (Kish, (sum w)^2 / sum w^2) of the weights of one run
--------------------------------------------------------
    raw       the weights as they are
    Ionides   weights capped at sqrt(N) x mean weight (Ionides 2008)
    P99.00    weights capped at the 100 (1 - 1 / sqrt(9,997)) = 98.99985
              percentile of the run's log weights (one cap for all runs)

U - U_ref is the median potential energy (ff15ipq + GBn2, kJ/mol) of
the kept structures minus the median of the reference MD over the
10,000 source frames (-213.361 kJ/mol).

Output: outputs/ess/ess_runs.csv, one line per row and run.
"""

import csv
import os
from pathlib import Path

import numpy as np
import pandas as pd
from openmm import app
from scipy.special import logsumexp

import ess_tools
import mapping


ROOT = Path(__file__).resolve().parents[2]

DATA = Path(os.environ.get("BOLTZMAP_DATA", ROOT / "data"))

OUT = ROOT / "outputs" / "ess"

SRC = np.arange(0, 50000, 5)

DROP = (21775, 34005, 36865)

TABLE = ~np.isin(SRC, DROP)

N_TABLE = int(TABLE.sum())

PCT = 100.0 * (1.0 - np.sqrt(N_TABLE) / N_TABLE)

KAPPA = 2.0e4

BETA = ess_tools.beta_from_temperature(300.0)

ROWS = [
    ("pure_flow", "Pure flow (no selection)", 1, "noselection"),
    ("bead_k1", "Bead level, K = 1", 1, "bead"),
    ("k16", "K = 16", 16, "k16"),
    ("k64", "K = 64", 64, "k64"),
    ("k256", "K = 256", 256, "k256"),
]

PURE_FLOW = (
    DATA / "decodes" / "pure_flow_50k"
    / "backmapped_single_mol_BAT_cg_trajectory_all_50000_all_all.npz"
)

BEAD_K1 = (
    DATA / "decodes" / "com_k1_50k"
    / "backmapped_single_mol_BAT_cg_trajectory_all_50000_all"
)


def molsel_base(K):
    """File stem of the paper's K-candidate decode."""

    return (
        DATA / "decodes" / f"molsel_k{K}_10k"
        / f"molsel_single_BAT_cg_trajectory_all_50000_K{K}_weight"
    )


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def load_energy(kind):
    """Total potential energy (kJ/mol) at the 10,000 source frames."""

    frame, total = [], []

    with open(DATA / "energies" / f"energy_components_{kind}_50k.csv") as fh:
        for row in csv.DictReader(fh):
            frame.append(int(float(row["frame"])))
            total.append(float(row["total_kJ_per_mol"]))

    by_frame = dict(zip(frame, total))

    return np.array([by_frame.get(int(s), np.nan) for s in SRC])


def bead_groups():
    """Atom groups and element masses of the 8 beads of FF_emin.pdb."""

    top = app.PDBFile(str(DATA / "topology" / "FF_emin.pdb")).topology

    return mapping.topology_atom_groups(top), mapping.element_masses(top)


def kappa_E_bead(X, R, groups, masses):
    """kappa |COM_b(x) - R_b|^2 per structure and bead, shape (n, 8)."""

    X = np.asarray(X, float)

    com = np.stack(
        [
            (X[:, g] * masses[g][None, :, None]).sum(1) / masses[g].sum()
            for g in groups
        ],
        1,
    )

    out = KAPPA * np.square(com - R).sum(-1)

    out[~np.isfinite(X.reshape(len(X), -1)).all(1)] = np.nan

    return out


def molecule_log_weight(log_w_cand, kE_kept):
    """LSE_j A_j - ln K + kappa sum E of the kept candidate.

    Non-finite candidates count as zero weight; a frame without any
    finite candidate gets zero weight (-inf).
    """

    K = log_w_cand.shape[0]

    A = np.where(np.isfinite(log_w_cand), log_w_cand, -np.inf)

    with np.errstate(invalid="ignore", divide="ignore"):
        lw = logsumexp(A, axis=0) - np.log(K)

    finite = np.isfinite(lw)

    with np.errstate(invalid="ignore"):
        return np.where(finite, lw + kE_kept, -np.inf)


def table_ess(lw):
    """Raw, Ionides-capped and P99.00-capped Kish ESS of finite log weights."""

    lw = np.asarray(lw, float)

    ln_tau = logsumexp(lw) - 0.5 * np.log(lw.size)

    cap = np.percentile(lw, PCT)

    return (
        ess_tools.kish_ess(lw),
        ess_tools.kish_ess(np.minimum(lw, ln_tau)),
        ess_tools.kish_ess(np.minimum(lw, cap)),
    )


# ---------------------------------------------------------------------------
# paper runs: (log weight, kept U) per source frame
# ---------------------------------------------------------------------------

def paper_pure_flow(R, groups, masses):
    """One flow sample per frame: ln w = -beta U - ln q."""

    archive = np.load(PURE_FLOW)

    U = load_energy("generated")

    log_q = np.asarray(archive["log_prob"], float)[SRC]

    lw = -BETA * U - log_q

    lw[np.isinf(lw)] = np.nan

    return lw, U


def paper_bead_k1(R, groups, masses):
    """Bead-level selection (K = 1): ln w = -beta U - S + kappa sum E."""

    log_probs = pd.read_csv(f"{BEAD_K1}_log_probs.csv")

    assert np.array_equal(log_probs["orig_index"].to_numpy(), np.arange(50000))

    S = log_probs["decoded_log_prob"].to_numpy(float)[SRC]

    U = np.load(DATA / "caches" / "energies_k1.npy")

    X = np.load(f"{BEAD_K1}_coords.npy", mmap_mode="r")[SRC]

    kE = kappa_E_bead(X, R, groups, masses).sum(1)

    lw = molecule_log_weight((-BETA * U - S)[None, :], kE)

    return lw, U


def paper_molsel(K, R, groups, masses):
    """K-candidate selection: the decode's own survivor and its weight."""

    base = molsel_base(K)

    z = np.load(f"{base}_candidates.npz")

    selected = np.asarray(z["selected"], int)

    assert np.array_equal(np.asarray(z["orig_index"]) * 5, SRC)

    X = np.load(f"{base}_coords.npy")

    kE = kappa_E_bead(X, R, groups, masses).sum(1)

    lw = molecule_log_weight(np.asarray(z["log_w_cand"], float), kE)

    U = np.asarray(z["U_cand"], float)[selected, np.arange(SRC.size)]

    return lw, U


# ---------------------------------------------------------------------------
# replicate runs
# ---------------------------------------------------------------------------

def replicate(prefix, rep):
    """One replicate decode (its shards joined): (log weight, kept U)."""

    folders = sorted((DATA / "replicates").glob(f"{prefix}_r{rep}_s[0-9]"))

    if not folders:
        folders = [DATA / "replicates" / f"{prefix}_r{rep}"]

    parts = [np.load(d / "candidates.npz") for d in folders]

    order = np.argsort(
        np.concatenate([p["orig_index"] for p in parts]), kind="stable"
    )

    def joined(key, axis):
        return np.concatenate([p[key] for p in parts], axis=axis)

    src = joined("source_frame", 0)[order]

    assert np.array_equal(src, SRC)

    selected = joined("selected", 0)[order].astype(int)

    log_w_cand = joined("log_w_cand", 1)[:, order].astype(float)

    U_cand = joined("U_cand", 1)[:, order].astype(float)

    kE_cand = joined("kE_cand", 1)[:, order].astype(float)

    frames = np.arange(SRC.size)

    U = U_cand[selected, frames]

    if prefix == "noselection":
        lw = log_w_cand[0].copy()
        lw[np.isneginf(lw)] = np.nan
    else:
        lw = molecule_log_weight(log_w_cand, kE_cand[selected, frames])

    return lw, U


# ---------------------------------------------------------------------------

def main():

    OUT.mkdir(parents=True, exist_ok=True)

    groups, masses = bead_groups()

    R = np.load(DATA / "caches" / "cg50k.npy")[SRC].astype(float)

    u_ref = float(np.median(load_energy("reference")))

    print(f"Reference median U: {u_ref:.6f} kJ/mol")
    print(f"Frames: {N_TABLE:,}; P cap percentile: {PCT:.5f}")
    print()

    lines = []

    for key, stage, K, prefix in ROWS:

        if key == "pure_flow":
            paper = paper_pure_flow(R, groups, masses)
        elif key == "bead_k1":
            paper = paper_bead_k1(R, groups, masses)
        else:
            paper = paper_molsel(K, R, groups, masses)

        runs = [("paper", paper)] + [
            (f"r{rep}", replicate(prefix, rep)) for rep in (1, 2, 3)
        ]

        for run, (lw, U) in runs:

            mask = TABLE & np.isfinite(lw)

            raw, ionides, pct = table_ess(lw[mask])

            du = float(np.median(U[mask])) - u_ref

            lines.append({
                "row": key,
                "stage": stage,
                "run": run,
                "n_frames": int(mask.sum()),
                "raw_ess": raw,
                "ionides_ess": ionides,
                "p99_ess": pct,
                "u_minus_uref": du,
            })

            print(
                f"{stage:26s} {run:6s} n={int(mask.sum()):5d}  "
                f"raw {raw:7.3f}  Ionides {ionides:7.3f}  "
                f"P99 {pct:8.3f}  U-Uref {du:+8.3f}"
            )

    out_file = OUT / "ess_runs.csv"

    with open(out_file, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(lines[0]))
        writer.writeheader()
        for line in lines:
            writer.writerow({
                k: (repr(v) if isinstance(v, float) else v)
                for k, v in line.items()
            })

    print(f"\nSaved {out_file}")


if __name__ == "__main__":
    main()
