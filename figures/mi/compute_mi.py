"""Compute within-decoder and full-molecule BAT mutual information."""

import os

for var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[var] = "1"

import argparse
from pathlib import Path

import numpy as np

import bat_coordinates as bat
import mutual_information as mi

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"

TIERS = ("ref", "nosel", "com", "k16", "k64")


def compute_within(rows, workers):
    """Figure S8: teacher-forced samples for the six decoders."""
    tf = bat.load_teacher_forced()

    output = {}

    for decoder in ("BB_n", "BB_c", "SC1_n", "SC1_c", "SC2", "SC3"):

        beads = (
            [decoder + "_c", decoder + "_n"]
            if decoder in ("SC2", "SC3")
            else [decoder]
        )

        samples = []
        targets = []

        for bead in beads:
            coords = [r for r in rows if r["bead"] == bead]
            cols = [r["col"] for r in coords]

            s, t = tf[bead]
            samples.append(s[:, cols])
            targets.append(t[:, cols])

        F = {
            "ref": np.concatenate(targets),
            "tf": np.concatenate(samples),
        }

        circ = np.array([r["circular"] for r in coords])

        print(decoder, F["ref"].shape, flush=True)

        M = mi.pairwise_matrices(F, circ, workers)

        for key, matrix in M.items():
            output[f"{decoder}__{key}"] = matrix

        output[f"{decoder}__labels"] = np.array(
            [r["name"] for r in coords]
        )

    path = OUT / "figS08" / "within_bead_mi.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **output)
    print("Saved", path)


def bead_average(M, bead_idx):
    """Average MI between coordinates belonging to each bead pair."""
    cells = np.empty((8, 8))

    for i in range(8):
        for j in range(8):
            block = M[np.ix_(bead_idx == i, bead_idx == j)]
            cells[i, j] = np.nanmean(block)

    return cells


def compute_full(rows, workers):
    """Figures 8 and S9: full 103-coordinate MI matrices."""
    ensembles, keep = bat.load_ensembles()

    circ = np.array([r["circular"] for r in rows])
    bead_idx = np.array([r["bead_idx"] for r in rows])

    output = dict(
        frames=keep,
        beads=np.array(bat.BEADS),
        bead_idx=bead_idx,
        name=np.array([r["name"] for r in rows]),
        id=np.array([r["id"] for r in rows]),
    )

    path = OUT / "fig08" / "mi_matrices.npz"
    path.parent.mkdir(parents=True, exist_ok=True)

    for tier in TIERS:

        X = ensembles[tier]

        values = np.column_stack([
            bat.internal_coordinate(
                X, r["kind"], r["atoms"], r["prim_atoms"]
            )
            for r in rows
        ])

        assert values.shape == (len(keep), 103)
        assert np.isfinite(values).all()

        print(f"Computing {tier}: {values.shape}", flush=True)

        M = mi.pairwise_matrices(
            {tier: values}, circ, workers
        )[tier]

        output[f"MI__{tier}"] = M
        output[f"cell__{tier}"] = bead_average(M, bead_idx)

        np.savez_compressed(path, **output)

        print(f"Completed {tier}", flush=True)

    print("Saved", path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--scope", choices=("within", "full", "all"),
        default="all"
    )
    args = parser.parse_args()

    rows = bat.decoder_coordinates()

    if args.scope in ("within", "all"):
        compute_within(rows, args.workers)

    if args.scope in ("full", "all"):
        compute_full(rows, args.workers)


if __name__ == "__main__":
    main()
