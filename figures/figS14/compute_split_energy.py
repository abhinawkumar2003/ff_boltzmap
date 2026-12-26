"""
Recompute the Lennard-Jones and Coulomb energies of Figure S14.

In ff15ipq + GBn2 the OpenMM NonbondedForce holds Lennard-Jones and
vacuum Coulomb together (including the scaled 1-4 pairs), so the "lj"
column of energy_components_*_50k.csv is LJ + Coulomb. This script
replaces the NonbondedForce by two copies of it:

    LJ only       every charge (and 1-4 charge product) set to 0
    Coulomb only  every epsilon (and 1-4 epsilon) set to 0

and evaluates both on OpenMM's Reference platform (double precision)
for the frames of Figure S14:

    reference  10,000 frames 0, 5, ..., 49,995 of traj_50000frames.pdb
    generated  the 9,999 finite pure-flow decodes of the same CG frames

The other columns (total, bond, angle, dihedral, gb) and "nonbonded"
(= the 50k CSV's "lj" column) are copied from the 50k energy CSVs, as
in the paper.

Writes outputs/figS14/energy_components_split_{reference,generated}_10k.csv
and compares them with data/energies/energy_components_split_*_10k.csv,
which the figure reads by default. To plot the recomputed tables:

    python -m figures.figS14.plot_energy_decomposition --energies outputs/figS14

Takes a few seconds.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import openmm as mm
import pandas as pd
from openmm import app
from openmm.unit import kilojoule_per_mole


ROOT = Path(__file__).resolve().parents[2]

DATA = Path(os.environ.get("BOLTZMAP_DATA", ROOT / "data"))

OUT = ROOT / "outputs" / "figS14"

PDB = DATA / "topology" / "FF_emin.pdb"

REF_PDB = DATA / "reference" / "single_50k" / "traj_50000frames.pdb"

GEN_NPZ = (
    DATA / "decodes" / "pure_flow_50k"
    / "backmapped_single_mol_BAT_cg_trajectory_all_50000_all_all.npz"
)

FORCEFIELD = ("amber14/protein.ff15ipq.xml", "implicit/gbn2.xml")

SRC = np.arange(0, 50000, 5)

LJ_GROUP, COULOMB_GROUP = 1, 2


def split_system(topology):
    """ff15ipq + GBn2 system with the NonbondedForce split into LJ and Coulomb."""

    system = app.ForceField(*FORCEFIELD).createSystem(
        topology, nonbondedMethod=app.NoCutoff, constraints=None
    )

    index = [i for i, f in enumerate(system.getForces())
             if isinstance(f, mm.NonbondedForce)]

    assert len(index) == 1

    original = system.getForce(index[0])

    lj = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(original))
    coulomb = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(original))

    for i in range(original.getNumParticles()):
        q, sigma, epsilon = original.getParticleParameters(i)
        lj.setParticleParameters(i, 0.0, sigma, epsilon)
        coulomb.setParticleParameters(i, q, sigma, 0.0)

    for k in range(original.getNumExceptions()):
        i, j, qq, sigma, epsilon = original.getExceptionParameters(k)
        lj.setExceptionParameters(k, i, j, 0.0, sigma, epsilon)
        coulomb.setExceptionParameters(k, i, j, qq, sigma, 0.0)

    system.removeForce(index[0])

    for force in system.getForces():
        force.setForceGroup(0)

    lj.setForceGroup(LJ_GROUP)
    coulomb.setForceGroup(COULOMB_GROUP)

    system.addForce(lj)
    system.addForce(coulomb)

    return system


def read_pdb_frames(path, wanted, atom_names):
    """{model index: (n_atoms, 3) float32 coordinates in Angstrom}."""

    out, current, names, index = {}, None, [], -1

    last = max(wanted)

    with open(path) as fh:
        for line in fh:
            if line.startswith("MODEL"):
                index += 1
                if index > last:
                    break
                current = [] if index in wanted else None
                names = []
            elif current is not None and line.startswith(("ATOM", "HETATM")):
                current.append((float(line[30:38]), float(line[38:46]),
                                float(line[46:54])))
                names.append(line[12:16].strip())
            elif current is not None and line.startswith("ENDMDL"):
                assert names == atom_names, index
                out[index] = np.array(current, dtype=np.float32)
                current = None

    return out


def lj_coulomb(context, X):
    """LJ and Coulomb energies (kJ/mol) of every structure in X (Angstrom)."""

    out = np.empty((len(X), 2))

    for n, x in enumerate(X):

        context.setPositions(np.ascontiguousarray(x, dtype=np.float64) * 0.1)

        for k, group in enumerate((LJ_GROUP, COULOMB_GROUP)):
            state = context.getState(getEnergy=True, groups={group})
            out[n, k] = state.getPotentialEnergy().value_in_unit(kilojoule_per_mole)

    return out


def main():

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    pdb = app.PDBFile(str(PDB))

    context = mm.Context(
        split_system(pdb.topology), mm.VerletIntegrator(0.001),
        mm.Platform.getPlatformByName("Reference"),
    )

    atom_names = [a.name for a in pdb.topology.atoms()]

    print("Reading the reference frames ...")

    ref = read_pdb_frames(REF_PDB, set(SRC.tolist()), atom_names)

    decodes = np.load(GEN_NPZ)

    keep = decodes["valid"] & np.isfinite(decodes["coords"]).all(axis=(1, 2))

    frame_index = decodes["frame_index"][keep]

    on_grid = frame_index % 5 == 0

    sets = {
        "reference": (SRC, np.stack([ref[int(s)] for s in SRC])),
        "generated": (frame_index[on_grid], decodes["coords"][keep][on_grid]),
    }

    ok = True

    for kind, (frames, X) in sets.items():

        print(f"{kind}: {len(frames):,} structures ...")

        E = lj_coulomb(context, X)

        old = pd.read_csv(
            DATA / "energies" / f"energy_components_{kind}_50k.csv"
        ).set_index("frame").loc[frames]

        table = pd.DataFrame({
            "frame": np.asarray(frames, int),
            "total": old["total_kJ_per_mol"].to_numpy(),
            "bond": old["bond_kJ_per_mol"].to_numpy(),
            "angle": old["angle_kJ_per_mol"].to_numpy(),
            "dihedral": old["dihedral_kJ_per_mol"].to_numpy(),
            "nonbonded": old["lj_kJ_per_mol"].to_numpy(),
            "lj": E[:, 0],
            "coulomb": E[:, 1],
            "gb": old["gb_kJ_per_mol"].to_numpy(),
        })

        out_file = OUT / f"energy_components_split_{kind}_10k.csv"

        table.to_csv(out_file, index=False, float_format="%.17g")

        # LJ + Coulomb against the 50k CSV's non-bonded energy (CPU platform,
        # single precision): within 1e-4 relative where |E| < 1000 kJ/mol
        nb = table["nonbonded"].to_numpy()
        small = np.abs(nb) < 1e3
        rel_nb = np.max(
            np.abs(E[small].sum(1) - nb[small]) / np.maximum(1.0, np.abs(nb[small]))
        )

        # round_trip: read the 17-digit values back exactly
        deposited = pd.read_csv(
            DATA / "energies" / f"energy_components_split_{kind}_10k.csv",
            float_precision="round_trip",
        )

        same = (
            np.array_equal(deposited["frame"].to_numpy(), table["frame"].to_numpy())
            and np.array_equal(deposited["lj"].to_numpy(), table["lj"].to_numpy())
            and np.array_equal(deposited["coulomb"].to_numpy(),
                               table["coulomb"].to_numpy())
        )

        ok &= bool(same and rel_nb < 1e-4)

        print(f"  LJ + Coulomb vs the 50k CSV's non-bonded energy: "
              f"max relative difference {rel_nb:.1e}")
        print(f"  LJ and Coulomb identical to data/energies/{out_file.name}: "
              f"{'yes' if same else 'NO'}")
        print(f"  medians (kJ/mol): LJ {np.median(E[:, 0]):.2f}, "
              f"Coulomb {np.median(E[:, 1]):.2f}")
        print(f"  saved {out_file}")

    print("PASS" if ok else "FAIL")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
