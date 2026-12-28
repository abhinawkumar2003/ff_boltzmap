"""
Calculate potential energy distributions for different levels
of configurational selection during backmapping.

The distributions include reference MD, direct flow generation,
bead-level COM-penalty selection and molecule-level energy selection
with K = 16 and K = 64 candidates.

By default, molecule-level distributions are calculated using
the conditional selection probabilities of all candidates.

Use --selected-only to analyze the actual selected configurations
with equal weights.

All potential energies are expressed in kJ/mol.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax


ROOT = Path(__file__).resolve().parents[2]

DATA = Path(os.environ.get("BOLTZMAP_DATA", ROOT / "data"))

OUT = ROOT / "outputs" / "fig07"

SRC = np.arange(0, 50000, 5)

LO = -270.0
HI = -80.0
BIN_WIDTH = 2.5

EDGES = np.arange(LO, HI + BIN_WIDTH / 2, BIN_WIDTH)


def load_energy(kind):
    """Read single-molecule potential energies at source stride 5."""

    filename = (
        DATA / "energies"
        / f"energy_components_{kind}_50k.csv"
    )

    table = pd.read_csv(filename)

    energy = table.set_index(
        "frame", verify_integrity=True
    )["total_kJ_per_mol"]

    return energy.reindex(SRC).to_numpy(dtype=float)


def molecule_selection(K, selected_only=False):
    """Return candidate energies and their selection weights."""

    folder = DATA / "decodes" / f"molsel_k{K}_10k"

    filename = folder / (
        f"molsel_single_BAT_cg_trajectory_all_50000"
        f"_K{K}_weight_candidates.npz"
    )

    with np.load(filename) as z:

        U = z["U_cand"].astype(float)
        log_w = z["log_w_cand"].astype(float)
        selected = z["selected"].astype(int)
        orig_index = z["orig_index"]

    if U.shape != (K, len(SRC)):
        raise ValueError(f"Unexpected candidate shape: {U.shape}")

    if not np.array_equal(orig_index, np.arange(len(SRC))):
        raise ValueError("Candidate frame order is inconsistent")

    if selected_only:

        energy = U[selected, np.arange(len(SRC))]

        if not np.isfinite(energy).all():
            raise ValueError("Non-finite selected energies")

        return energy, None

    valid = np.isfinite(log_w) & np.isfinite(U)

    if not valid.any(axis=0).all():
        raise ValueError("A frame has no valid candidate")

    log_w = np.where(valid, log_w, -np.inf)

    weights = softmax(log_w, axis=0)

    return U.ravel(), weights.ravel()


def clean(energy, weights=None):
    """Remove non-finite energies and invalid weights."""

    valid = np.isfinite(energy)

    if weights is None:
        return energy[valid], None

    valid &= np.isfinite(weights) & (weights > 0)

    return energy[valid], weights[valid]


def median_energy(energy, weights=None):
    """Calculate the ordinary or weighted median energy."""

    if weights is None:
        return float(np.median(energy))

    order = np.argsort(energy)

    cumulative = np.cumsum(weights[order])

    index = np.searchsorted(
        cumulative,
        cumulative[-1] / 2
    )

    return float(energy[order[index]])


def distribution(energy, weights, reference_max):
    """Calculate histogram density and energy statistics."""

    energy, weights = clean(energy, weights)

    median = median_energy(energy, weights)

    if weights is None:
        weights = np.ones_like(energy)

    total = weights.sum()

    counts, _ = np.histogram(
        energy,
        bins=EDGES,
        weights=weights
    )

    density = counts / (total * np.diff(EDGES))

    inside = (energy >= LO) & (energy <= HI)

    above = energy > reference_max

    stats = {
        "median_kJ_per_mol": median,
        "on_axis_percent": 100 * weights[inside].sum() / total,
        "above_ref_max_percent": 100 * weights[above].sum() / total,
        "total_weight": total,
    }

    return density, stats


def main():

    parser = argparse.ArgumentParser(
        description="Calculate backmapped energy distributions."
    )

    parser.add_argument(
        "--selected-only",
        action="store_true",
        help="Use one selected configuration per CG frame"
    )

    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    reference = load_energy("reference")
    generated = load_energy("generated")

    com = np.load(DATA / "caches" / "energies_k1.npy")

    if not np.isfinite(reference).all():
        raise ValueError("Missing reference energies")

    if com.shape != reference.shape or not np.isfinite(com).all():
        raise ValueError("Invalid COM-penalty energies")

    reference_max = reference.max()

    tiers = {
        "reference": (reference, None),
        "no_selection": (generated, None),
        "com": (com, None),
        "k16": molecule_selection(16, args.selected_only),
        "k64": molecule_selection(64, args.selected_only),
    }

    mode = (
        "selected_only" if args.selected_only
        else "selection_mixture"
    )

    print(f"Selection mode: {mode}")
    print(f"Reference maximum: {reference_max:.6f} kJ/mol")
    print(f"Histogram bins: {len(EDGES) - 1}")

    results = {
        "edges": EDGES,
        "reference_max": reference_max,
        "mode": mode,
    }

    rows = []

    print(
        f"\n{'Tier':18s}"
        f"{'Median':>14s}"
        f"{'On axis (%)':>16s}"
        f"{'Above ref (%)':>18s}"
    )

    for name, (energy, weights) in tiers.items():

        density, stats = distribution(
            energy,
            weights,
            reference_max
        )

        results[name] = density

        rows.append({"tier": name, **stats})

        print(
            f"{name:18s}"
            f"{stats['median_kJ_per_mol']:14.6f}"
            f"{stats['on_axis_percent']:16.6f}"
            f"{stats['above_ref_max_percent']:18.6f}"
        )

    suffix = "_selected" if args.selected_only else ""

    npz = OUT / f"energy_tiers{suffix}.npz"
    csv = OUT / f"energy_tiers{suffix}.csv"

    np.savez_compressed(npz, **results)

    pd.DataFrame(rows).to_csv(csv, index=False)

    print(f"\nSaved {npz}")
    print(f"Saved {csv}")


if __name__ == "__main__":
    main()
