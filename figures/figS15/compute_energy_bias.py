"""
Calculate paired potential energy differences during restrained
molecular dynamics relaxation.

For each surviving configuration, the reference potential energy
is subtracted from the potential energy of the corresponding
backmapped configuration at each MD checkpoint.

Confidence intervals are estimated using block bootstrap resampling
with blocks of eight configurations and 2,000 resamples.

All energies are expressed in kJ/mol.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

DATA = Path(os.environ.get("BOLTZMAP_DATA", ROOT / "data"))

MD_DIR = DATA / "md" / "refine10k_restrained2ps"

REF_CSV = (
    DATA / "energies" / "energy_components_reference_50k.csv"
)

OUT = ROOT / "outputs" / "figS15"

K_VALUES = (1, 16, 64, 256)

BLOCK_SIZE = 8
N_BOOT = 2000
DT_PS = 0.001


def reference_energies():
    """Read reference energies indexed by source frame."""

    table = pd.read_csv(REF_CSV)

    return table.set_index(
        "frame", verify_integrity=True
    )["total_kJ_per_mol"]


def paired_energy(K, reference):
    """Calculate paired energy differences for surviving structures."""

    filename = MD_DIR / f"k{K}_refined10k.npz"

    with np.load(filename) as z:

        src = z["src"]
        checkpoints = z["checkpoints"]

        ok = z["seen"] & ~z["failed"]

        U = z["U_t"][:, ok]

        U_ref = reference.loc[src[ok]].to_numpy(dtype=float)

        if not np.isfinite(U_ref).all():
            raise ValueError("Missing or non-finite reference energies")

        gap = U - U_ref[None, :]

    return checkpoints, gap, int(ok.sum()), len(src)


def bootstrap_mean(x, seed):
    """Calculate the mean and its 95% block-bootstrap interval."""

    x = x[np.isfinite(x) & (np.abs(x) < 1e5)]

    if len(x) == 0:
        raise ValueError("No valid paired energy differences")

    n_blocks = max(len(x) // BLOCK_SIZE, 1)

    rng = np.random.default_rng(seed)

    # Only complete blocks enter the bootstrap when available.
    boot = np.array([
        np.concatenate([
            x[k * BLOCK_SIZE:(k + 1) * BLOCK_SIZE]
            for k in rng.integers(0, n_blocks, n_blocks)
        ]).mean()
        for _ in range(N_BOOT)
    ])

    lo, hi = np.percentile(boot, [2.5, 97.5])

    return x.mean(), lo, hi, len(x)


def main():

    OUT.mkdir(parents=True, exist_ok=True)

    reference = reference_energies()

    rows = []

    for K in K_VALUES:

        checkpoints, gap, n_survivors, n_frames = paired_energy(
            K, reference
        )

        print(f"\nK = {K}")
        print(f"Surviving configurations: {n_survivors}/{n_frames}")

        print(
            f"{'Time (ps)':>10}"
            f"{'Mean':>12}"
            f"{'CI lower':>12}"
            f"{'CI upper':>12}"
        )

        for i, step in enumerate(checkpoints):

            mean, lo, hi, n = bootstrap_mean(
                gap[i], seed=i
            )

            time_ps = step * DT_PS

            print(
                f"{time_ps:10.2f}"
                f"{mean:12.5f}"
                f"{lo:12.5f}"
                f"{hi:12.5f}"
            )

            rows.append({
                "K": K,
                "t_ps": time_ps,
                "md_steps": int(step),
                "mean_kJ_per_mol": mean,
                "ci95_lo_kJ_per_mol": lo,
                "ci95_hi_kJ_per_mol": hi,
                "n_survivors": n_survivors,
                "n_in_mean": n,
                "n_discarded": n_frames - n_survivors,
                "n_frames": n_frames,
            })

    results = pd.DataFrame(rows)

    outfile = OUT / "paired_energy_bias.csv"

    results.to_csv(outfile, index=False)

    print(f"\nSaved {outfile}")


if __name__ == "__main__":
    main()
