"""
Calculate potential-energy distributions and relaxation statistics
for directly backmapped diphenylalanine configurations.

The initial ensemble contains 10,000 coarse-grained configurations
sampled at stride five. Restrained MD energies exclude the
center-of-mass restraint contribution.
"""

import csv
import os
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("BOLTZMAP_DATA", ROOT / "data"))
OUT = ROOT / "outputs" / "fig06"

ENERGY_DIR = DATA / "energies"
MD_DIR = DATA / "md" / "refine10k_restrained4ps_nosel"

SRC = np.arange(0, 50000, 5)
N_FRAMES = len(SRC)

CHECKPOINTS = np.array([
    0, 20, 40, 100, 200, 400, 500,
    1000, 2000, 3000, 4000
])

PLOT_STEPS = np.array([
    0, 20, 40, 100, 200, 400,
    1000, 2000, 3000, 4000
])


ENERGY_MIN = -300.0
ENERGY_MAX = 200.0
BIN_WIDTH = 5.0


def energy_histogram(energies, edges):
    """
    Calculate the probability density using all finite configurations
    for normalization, including energies outside the displayed range.
    """
    values = energies[np.isfinite(energies)]

    if values.size == 0:
        raise ValueError("No finite potential energies")

    counts = np.histogram(values, bins=edges)[0]
    density = counts / (values.size * np.diff(edges))

    return density


def read_energies(filename):
    """Read total potential energies indexed by source frame."""
    energies = {}

    with open(ENERGY_DIR / filename, newline="") as f:
        for row in csv.DictReader(f):
            frame = int(row["frame"])

            if frame in energies:
                raise ValueError(f"Duplicate frame {frame}")

            energies[frame] = float(row["total_kJ_per_mol"] or "nan")

    return np.array([energies.get(i, np.nan) for i in SRC])


def load_restrained_md():
    """Combine the interleaved MD checkpoint records."""
    rec = np.full((N_FRAMES, len(CHECKPOINTS)), np.nan)
    why = np.full(N_FRAMES, "", dtype="U40")
    seen = np.zeros(N_FRAMES, dtype=bool)

    for shard in range(8):
        file = MD_DIR / f"rec_nosel_shard{shard}of8.npz"

        with np.load(file) as z:
            idx = z["idx"]

            if not np.array_equal(z["checkpoints"], CHECKPOINTS):
                raise ValueError(f"Unexpected checkpoints in {file}")

            if not np.array_equal(idx, np.arange(shard, N_FRAMES, 8)):
                raise ValueError(f"Unexpected shard indices in {file}")

            if not np.array_equal(z["src"], SRC[idx]):
                raise ValueError(f"Source frame mismatch in {file}")

            if float(z["dt_fs"]) != 1.0:
                raise ValueError(f"Unexpected timestep in {file}")

            if seen[idx].any():
                raise ValueError("Duplicate MD records")

            rec[idx] = z["rec"]
            why[idx] = z["why"]
            seen[idx] = True

    if not seen.all():
        raise ValueError("Missing MD records")

    return rec, why


def classify(rec, why, generated, ref_max):
    """
    Classify configurations at each checkpoint according to
    their physical potential energy and simulation status.
    """
    energy = rec.copy()

    # At zero time use the original decoded energies.
    energy[:, 0] = generated

    valid = np.isfinite(energy)

    for i, reason in enumerate(why):
        if not np.isfinite(generated[i]):
            valid[i, :] = False

        elif reason == "start":
            valid[i, 1:] = False

        elif reason == "OpenMMException":
            missing = np.flatnonzero(~np.isfinite(rec[i]))

            if not len(missing) or missing[0] == 0:
                raise ValueError(f"Unexpected MD failure at frame {SRC[i]}")

            valid[i, missing[0]:] = False

        elif reason == "md":
            valid[i, -1] = False

        elif reason != "":
            raise ValueError(f"Unknown failure reason: {reason}")

    below = (valid & (energy <= ref_max)).sum(axis=0)
    above = (valid & (energy > ref_max)).sum(axis=0)
    failed = (~valid).sum(axis=0)

    counts = np.stack([below, above, failed])
    percentages = 100.0 * counts / N_FRAMES

    if not np.all(counts.sum(axis=0) == N_FRAMES):
        raise ValueError("Inconsistent population counts")

    return counts, percentages


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    ref = read_energies("energy_components_reference_50k.csv")
    gen = read_energies("energy_components_generated_50k.csv")

    if not np.isfinite(ref).all():
        raise ValueError("Missing reference energies")

    ref_max = ref.max()
    finite = np.isfinite(gen)

    print("Reference configurations:", len(ref))
    print("Finite generated configurations:", finite.sum())
    print("Missing source frames:", SRC[~finite])

    print("\nPotential energies (kJ/mol)")
    print(f"Reference median: {np.median(ref):.6f}")
    print(f"Generated median: {np.median(gen[finite]):.6f}")
    print(f"Reference maximum: {ref_max:.6f}")
    print("Generated above 200 kJ/mol:",
          np.sum(gen[finite] > 200))

    edges = np.arange(
        ENERGY_MIN, ENERGY_MAX + 1e-9, BIN_WIDTH
    )

    density_ref = energy_histogram(ref, edges)
    density_gen = energy_histogram(gen, edges)

    print("\nHistogram probability mass")
    print(f"Reference: {np.sum(density_ref * BIN_WIDTH):.8f}")
    print(f"Generated: {np.sum(density_gen * BIN_WIDTH):.8f}")

    rec, why = load_restrained_md()

    print("\nMD termination status")
    names, numbers = np.unique(why, return_counts=True)

    for name, number in zip(names, numbers):
        print(f"{name or 'Completed':25s} {number}")

    counts, pct = classify(rec, why, gen, ref_max)

    keep = np.isin(CHECKPOINTS, PLOT_STEPS)
    times = CHECKPOINTS[keep] / 1000.0

    print("\nRestrained MD populations (%)")
    print(f"{'Time (ps)':>10} {'Below':>10} "
          f"{'Above':>10} {'Failed':>10}")

    for t, values in zip(times, pct[:, keep].T):
        print(f"{t:10.2f} {values[0]:10.2f} "
              f"{values[1]:10.2f} {values[2]:10.2f}")

    outfile = OUT / "energy_relaxation.npz"

    np.savez_compressed(
        outfile,
        source_frames=SRC,
        edges=edges,
        density_reference=density_ref,
        density_generated=density_gen,
        reference_median=np.median(ref),
        generated_median=np.median(gen[finite]),
        reference_energy=ref,
        generated_energy=gen,
        reference_max=ref_max,
        reference_min=ref.min(),
        checkpoints=CHECKPOINTS,
        time_ps=CHECKPOINTS / 1000.0,
        counts=counts,
        percentages=pct,
        plot_time_ps=times,
        plot_counts=counts[:, keep],
        plot_percentages=pct[:, keep],
        failure_reason=why,
    )

    print(f"\nSaved {outfile}")


if __name__ == "__main__":
    main()
