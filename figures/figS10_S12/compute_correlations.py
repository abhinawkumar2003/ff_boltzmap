"""
Calculate mutual information for selected within-bead and cross-bead
coordinate pairs across backmapping and selection strategies.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import bat_coordinates as bat
import mutual_information as mi

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "outputs" / "figS10_S12"

TIERS = {
    "reference": "ref",
    "no_selection": "nosel",
    "com_penalty": "com",
    "k16": "k16",
    "k64": "k64",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    ensembles, keep = bat.load_ensembles()
    coordinates = bat.heavy_atom_coordinates()

    labels = np.array([
        f"{c['kind'][:4]} {c['name']} [{c['bead']}]"
        for c in coordinates
    ])

    circular = np.array([
        c["circular"] for c in coordinates
    ])

    bead_idx = np.array([
        bat.BEADS.index(c["bead"])
        for c in coordinates
    ])

    pairs = pd.read_csv(HERE / "selected_pairs.csv")

    for row in pairs.itertuples():
        if labels[row.i] != row.coord_A:
            raise ValueError(f"Coordinate mismatch: {row.coord_A}")

        if labels[row.j] != row.coord_B:
            raise ValueError(f"Coordinate mismatch: {row.coord_B}")

    selected = {
        kind: list(
            pairs.loc[pairs.table == kind, ["i", "j"]]
            .itertuples(index=False, name=None)
        )
        for kind in mi.TABLES
    }

    values = {
        name: bat.coordinate_matrix(X, coordinates)
        for name, X in ensembles.items()
    }

    n, d = values["ref"].shape

    print(f"Frames: {n}")
    print(f"Coordinates: {d}")
    print("Preparing coordinates...", flush=True)

    prepared = mi.prepare_all(
        values, circular, args.workers
    )

    print("Computing MI and uncertainties...", flush=True)

    results = mi.protocol(
        prepared,
        TIERS,
        n,
        d,
        bead_idx,
        args.workers,
        sigma_rows=selected,
    )

    print(f"Significance threshold: {results['thr']:.6f} nats")

    for kind in mi.TABLES:
        result = results[kind]

        df = pairs.loc[pairs.table == kind].copy()
        df["ref_mi"] = result["ref"]
        df["ref_sigma"] = result["sd"]

        for tier, vals in result["tiers"].items():
            df[f"{tier}_mi"] = vals

            df[f"{tier}_verdict"] = [
                mi.verdict_full(v, m, s)
                for v, m, s in zip(
                    vals, result["ref"], result["sd"]
                )
            ]

        file = OUT / f"{kind}_bead.csv"
        df.to_csv(file, index=False)

        print(f"\n{kind.upper()}-BEAD")
        print(df[
            ["coord_A", "coord_B", "ref_mi",
             "ref_sigma", "no_selection_mi",
             "com_penalty_mi", "k16_mi", "k64_mi"]
        ].to_string(index=False))

        print(f"Saved {file}")

    np.savez_compressed(
        OUT / "mi_statistics.npz",
        frames_used=5 * keep,
        labels=labels,
        bead_of_coord=bead_idx,
        circular=circular,
        reference_matrix=results["Mref"],
        null=results["null"],
        threshold=results["thr"],
        within_pairs=np.array(selected["within"]),
        cross_pairs=np.array(selected["cross"]),
        within_half_mi=results["within"]["half"],
        cross_half_mi=results["cross"]["half"],
    )


if __name__ == "__main__":
    main()
