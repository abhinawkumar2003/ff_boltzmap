"""
Estimate intrinsic atomic fluctuations using restrained molecular dynamics.

For each bead, atoms belonging to preceding beads are fixed at their
reference positions. The current and subsequent beads are restrained
to their reference center-of-mass positions.

Fifty configurations are selected from the 10,000-frame reference
trajectory. Each simulation includes 2 ps of equilibration followed
by 200 samples collected at intervals of 0.5 ps.

Run one of ten shards with

    python -m figures.figS02.run_intrinsic_md 0 10
"""

import os
import sys
import time
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import openmm as mm
from openmm import unit

import energy
import mapping
import md


ROOT = Path(__file__).resolve().parents[2]

DATA = Path(os.environ.get("BOLTZMAP_DATA", ROOT / "data"))

PDB = DATA / "topology" / "FF_emin.pdb"
REF = ROOT / "outputs" / "fig03" / "ref_stride5_10k.nc"

OUT = ROOT / "outputs" / "figS02" / "shards"

FRAMES = np.arange(0, 10000, 200)

BEAD_NAMES = (
    "BB_n", "SC1_n", "SC2_n", "SC3_n",
    "BB_c", "SC1_c", "SC2_c", "SC3_c",
)


def load_reference():
    """Load the atomistic reference configurations."""

    u = mda.Universe(str(PDB), str(REF))

    return np.array([
        u.atoms.positions.astype(np.float64)
        for _ in u.trajectory
    ])


def build_system(k):
    """(system, restraint, groups, frozen mask) for bead k."""
    pdb = energy.load_phe_renamed_pdb(str(PDB))
    system = energy.create_system(pdb.topology, constraints="hbonds", remove_cm_motion=False)
    energy.assign_physical_groups(system)
    groups = mapping.topology_atom_groups(pdb.topology)
    frozen = np.zeros(system.getNumParticles(), bool)
    if k > 0:
        frozen[sum(groups[:k], [])] = True
    bead_of = {a: b for b, g in enumerate(groups) for a in g}
    for c in range(system.getNumConstraints()):
        i, j, _ = system.getConstraintParameters(c)
        assert bead_of[i] == bead_of[j], (i, j)
    for c in reversed(range(system.getNumConstraints())):
        i, j, _ = system.getConstraintParameters(c)
        if frozen[i] and frozen[j]:
            system.removeConstraint(c)
    for i in np.where(frozen)[0]:
        system.setParticleMass(int(i), 0.0)
    rest = energy.add_com_restraint(system, groups[k:], kappa=md.KAPPA)
    return system, rest, groups, frozen


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Run restrained MD for intrinsic fluctuations."
    )

    parser.add_argument("shard", type=int)
    parser.add_argument("nshards", type=int)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--settle", type=int, default=2000)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--every", type=int, default=500)

    args = parser.parse_args()

    shard = args.shard
    nshards = args.nshards

    if not 0 <= shard < nshards:
        parser.error("Require 0 <= shard < nshards")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    out = args.out_dir / f"shard{shard}.npz"

    beads = list(range(8))

    SETTLE = args.settle
    NS = args.samples
    EVERY = args.every
    LIMIT = args.limit

    X = load_reference()
    # masses of the unmodified system, for R (as run_md.py / natural_spread_md.py)
    _, sys0, _, groups0 = md.restrained_system(str(PDB))
    mass = md.system_masses(sys0)
    jobs = [(k, int(f)) for f in FRAMES for k in beads][shard::nshards][:LIMIT]

    plat = mm.Platform.getPlatformByName("CPU")
    ctx, integ, rest, frozen = {}, {}, {}, {}
    for k in sorted({k for k, _ in jobs}):
        s, r, groups, fz = build_system(k)
        assert groups == groups0
        integ[k] = md.langevin_middle()
        integ[k].setRandomNumberSeed(5000 + 37 * shard + k)
        ctx[k] = mm.Context(s, integ[k], plat, {"Threads": "1"})
        rest[k], frozen[k] = r, fz
    PHYS, REST = {0, 1, 2, 3, 4}, {5}

    def e(c, g):
        return c.getState(getEnergy=True, groups=g).getPotentialEnergy() \
            .value_in_unit(unit.kilojoule_per_mole)

    def pos(c):
        return c.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.angstrom)

    n = len(jobs)
    XS = np.full((n, NS, X.shape[1], 3), np.nan, np.float32)
    U = np.full((n, NS), np.nan)
    Ur = np.full((n, NS), np.nan)
    U0 = np.full(n, np.nan)
    U0r = np.full(n, np.nan)
    shift0 = np.full(n, np.nan)
    frozen_dev = np.full(n, np.nan)
    t0 = time.time()
    for i, (k, f) in enumerate(jobs):
        c, it, r = ctx[k], integ[k], rest[k]
        R = mapping.bead_coms(X[f], groups0, mass)
        for b in range(r.getNumBonds()):
            r.setBondParameters(b, [b], list(R[k + b] * 0.1))
        r.updateParametersInContext(c)
        c.setTime(0.0)
        c.setPositions(X[f] * unit.angstrom)
        c.applyConstraints(1e-6)
        shift0[i] = np.abs(pos(c) - X[f]).max()
        U0[i], U0r[i] = e(c, PHYS), e(c, REST)
        c.setVelocitiesToTemperature(300 * unit.kelvin, 11 + 10 * f + k)
        try:
            it.step(SETTLE)
            for s in range(NS):
                it.step(EVERY)
                XS[i, s] = pos(c)
                U[i, s], Ur[i, s] = e(c, PHYS), e(c, REST)
        except Exception as ex:  # noqa: BLE001
            print(f"[shard {shard}] {BEAD_NAMES[k]} frame {f} failed: {ex}", flush=True)
        if frozen[k].any():
            frozen_dev[i] = np.nanmax(np.abs(XS[i][:, frozen[k]] - X[f][frozen[k]]))
        print(f"[shard {shard}] {i + 1}/{n} {BEAD_NAMES[k]} f{f}  {time.time() - t0:.0f} s", flush=True)
    np.savez_compressed(out, bead=np.array([BEAD_NAMES[k] for k, _ in jobs]),
                        frame=np.array([f for _, f in jobs]), X=XS, U=U, Urest=Ur, U0=U0,
                        U0rest=U0r, shift0=shift0, frozen_dev=frozen_dev,
                        settle=SETTLE, every=EVERY, nsamp=NS)
    print(f"wrote {out} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
