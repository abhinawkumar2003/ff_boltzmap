#!/usr/bin/env python3
"""
Calculate total, intramolecular and intermolecular potential energies
for the 120-molecule diphenylalanine system.

Three ensembles are evaluated:
    Reference molecular dynamics
    Molecule-level selected configurations (K = 16)
    Selected configurations after 2 ps of restrained MD

All energies are expressed in kJ/mol.
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("BOLTZMAP_DATA", ROOT / "data"))
OUT = ROOT / "outputs" / "fig09"

PDB = DATA / "topology" / "box_FF_N120_dens50.0.pdb"
TRAJ = DATA / "reference" / "box120_replica" / "traj_rep1.nc"

DECODE = DATA / "decodes" / "box120_replica_k16" / "outputs"

STEM = "molsel_box_BAT_cg_box120rep1_1000frames_K16_weight"

N_MOL = 120
N_ATOMS = 43
N_FRAMES = 1000


def build_context(max_atoms=None):
    """Construct an OpenMM context for the box or one molecule."""

    import openmm as mm
    from openmm import unit
    import energy

    pdb = energy.load_phe_renamed_pdb(
        PDB,
        max_atoms=max_atoms,
        append_end=True,
    )

    system = energy.create_system(
        pdb.topology,
        constraints="hbonds",
        remove_cm_motion=True,
    )

    expected = max_atoms or N_MOL * N_ATOMS

    if system.getNumParticles() != expected:
        raise ValueError("Unexpected number of atoms")

    integrator = mm.VerletIntegrator(
        0.001 * unit.picoseconds
    )

    platform = mm.Platform.getPlatformByName("CPU")

    return mm.Context(system, integrator, platform)


def potential_energy(context, positions, unit):
    """Evaluate the potential energy of a configuration."""

    if not np.isfinite(positions).all():
        return np.nan

    context.setPositions(positions * unit.angstrom)

    state = context.getState(getEnergy=True)

    value = state.getPotentialEnergy().value_in_unit(
        unit.kilojoule_per_mole
    )

    return value if np.isfinite(value) else np.inf


def load_coordinates(n):
    """Load reference, selected and relaxed coordinates."""

    import netCDF4

    with netCDF4.Dataset(str(TRAJ)) as dataset:
        ref = np.array(
            dataset.variables["coordinates"][:n]
        )

    selected = np.load(
        DECODE / f"{STEM}_coords.npy",
        mmap_mode="r",
    )[:n]

    relaxed = np.load(
        DECODE / f"{STEM}_coords_refined2ps_coords.npy",
        mmap_mode="r",
    )[:n]

    sources = {
        "ref": ref,
        "k16": selected,
        "k16md": relaxed,
    }

    for label, coords in sources.items():
        expected = (n, N_MOL * N_ATOMS, 3)

        if coords.shape != expected:
            raise ValueError(
                f"{label}: {coords.shape}, expected {expected}"
            )

        print(f"{label}: {coords.shape}", flush=True)

    return sources


def compute(sources, box, molecule, unit):
    """Calculate molecular and box energies for each ensemble."""

    results = {}
    start = time.time()

    for label, coords in sources.items():

        n = len(coords)

        Ui = np.empty((n, N_MOL))
        Ub = np.empty(n)

        for j, frame in enumerate(coords):

            x = np.asarray(frame, dtype=np.float64)

            molecules = x.reshape(N_MOL, N_ATOMS, 3)

            for m, xyz in enumerate(molecules):
                Ui[j, m] = potential_energy(
                    molecule, xyz, unit
                )

            Ub[j] = potential_energy(box, x, unit)

            if (j + 1) % 100 == 0 or j + 1 == n:
                elapsed = time.time() - start

                print(
                    f"{label}: {j+1}/{n} "
                    f"({elapsed:.1f} s)",
                    flush=True,
                )

        finite = np.isfinite(Ui)

        Uint = Ub - np.where(
            finite, Ui, np.nan
        ).sum(axis=1)

        results[f"{label}_Ui"] = Ui
        results[f"{label}_Ub"] = Ub
        results[f"{label}_Uint"] = Uint

        print(f"Finite box energies: {np.isfinite(Ub).sum()}/{n}")
        print(f"Finite interaction energies: {np.isfinite(Uint).sum()}/{n}")

    return results


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N frames per ensemble.",
    )

    args = parser.parse_args()

    if args.limit is not None and not 1 <= args.limit <= N_FRAMES:
        parser.error("--limit must be between 1 and 1000")

    from openmm import unit

    OUT.mkdir(parents=True, exist_ok=True)

    n = args.limit or N_FRAMES

    sources = load_coordinates(n)

    print("\nBuilding OpenMM contexts...", flush=True)

    box = build_context()
    molecule = build_context(max_atoms=N_ATOMS)

    results = compute(
        sources, box, molecule, unit
    )

    if args.limit is None:
        outfile = OUT / "box_energy.npz"
    else:
        outfile = OUT / f"box_energy_first{n}.npz"

    np.savez(outfile, **results)

    print(f"\nSaved {outfile}")


if __name__ == "__main__":
    main()
