"""
Prepare selected internal-coordinate distributions and mutual
information values for Figure S10.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import bat_coordinates as bat

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "figS10_S12"

TIERS = ("ref", "nosel", "com", "k16", "k64")

MARGINALS = [
    (22, "CG-CD2 bond"),
    (16, "CD1-CE1 bond"),
    (20, "CB-CG-CD2 angle"),
    (6, "N-CA-CB angle"),
]

MI_PAIRS = [
    ("within", 14, 15),
    ("cross", 12, 24),
    ("cross", 13, 24),
    ("cross", 5, 36),
]


def main():
    ensembles, keep = bat.load_ensembles()
    coordinates = bat.heavy_atom_coordinates()

    values = np.empty((4, len(TIERS), len(keep)))

    for p, (index, label) in enumerate(MARGINALS):
        coord = coordinates[index]

        for t, tier in enumerate(TIERS):
            v = bat.internal_coordinate(
                ensembles[tier],
                coord["kind"],
                coord["atoms"],
            )

            if coord["kind"] == "angle":
                v = np.degrees(v)

            values[p, t] = v

        print(label, coord["name"], values[p].shape)

    tables = {
        kind: pd.read_csv(OUT / f"{kind}_bead.csv")
        for kind in ("within", "cross")
    }

    mi_values = []
    mi_sigma = []
    mi_labels = []

    for kind, i, j in MI_PAIRS:
        df = tables[kind]

        row = df.loc[
            (df["i"] == i) & (df["j"] == j)
        ].iloc[0]

        mi_values.append([
            row["ref_mi"],
            row["no_selection_mi"],
            row["com_penalty_mi"],
            row["k16_mi"],
            row["k64_mi"],
        ])

        mi_sigma.append(row["ref_sigma"])
        mi_labels.append([row["coord_A"], row["coord_B"]])

        print(row["coord_A"], "×", row["coord_B"])

    np.savez_compressed(
        OUT / "crossbead_distributions.npz",
        frames_used=5 * keep,
        tiers=np.array(TIERS),
        marginal_labels=np.array([v[1] for v in MARGINALS]),
        marginal_indices=np.array([v[0] for v in MARGINALS]),
        values=values,
        mi_values=np.array(mi_values),
        mi_sigma=np.array(mi_sigma),
        mi_labels=np.array(mi_labels),
    )


if __name__ == "__main__":
    main()
