"""
OpenMM system construction and potential energy calculations for BoltzMap.

All systems use the ff15ipq force field with GBn2 implicit solvent and no nonbonded cutoff.

Three system configurations are supported:

1. Energy decomposition
   Unconstrained bonds with separate force groups for individual potential energy contributions.

2. Molecular selection
   Bonds involving hydrogen are constrained, and the total potential energy is evaluated for each candidate configuration.

3. COM-restrained molecular dynamics
   Bonds involving hydrogen are constrained. Each bead center of mass is harmonically restrained to its target CG position.

   U_rest = 0.5 * k * sum_b |COM_b(x) - R_b|^2

   where k = 2 * kappa * k_B * T, with kappa in A^-2 and T = 300 K. The spring constant is converted to kJ/mol/nm^2 for OpenMM.

   Physical forces are assigned to groups 0-4 and the restraint to group 5, allowing physical energies to be evaluated separately.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import tempfile

import numpy as np

FORCEFIELD = ("amber14/protein.ff15ipq.xml", "implicit/gbn2.xml")

KB_KJ = 0.008314462618          # kJ/mol/K
TEMPERATURE_K = 300.0
KT = KB_KJ * TEMPERATURE_K      # = 0.008314462618*300.0, as in every driver

# OpenMM force class -> column label (energy decomposition, one group per force)
LABELS = {
    "HarmonicBondForce": "bond",
    "HarmonicAngleForce": "angle",
    "PeriodicTorsionForce": "dihedral",
    "RbTorsionForce": "dihedral_rb",
    "CustomGBForce": "gb",        # GBn2 implicit solvent: GB polarisation + ACE surface term
    "NonbondedForce": "lj",       # LJ + Coulomb (incl. 1-4); the column name "lj" is historical
    "CMotionRemover": "cmm",
    "CMMotionRemover": "cmm",
}

# force-group map of the COM-restrained MD drivers; anything else goes to group 4
PHYS_FORCE_GROUPS = {"HarmonicBondForce": 0, "HarmonicAngleForce": 1,
                     "PeriodicTorsionForce": 2, "NonbondedForce": 3,
                     "CustomGBForce": 4, "GBSAOBCForce": 4}
PHYS_DEFAULT_GROUP = 4
PHYS_GROUPS = {0, 1, 2, 3, 4}   # a set (OpenMM rejects frozenset); do not mutate
RESTRAINT_GROUP = 5
RESTRAINT_EXPRESSION = "0.5*kk*((x1-gx)^2+(y1-gy)^2+(z1-gz)^2)"


# --------------------------------------------------------------------------- #
#  topology helpers
# --------------------------------------------------------------------------- #
def rename_phe_line(line):
    """NPHE/CPHE -> PHE in the residue-name field of one ATOM/HETATM record."""
    if line.startswith(("ATOM", "HETATM")) and line[17:21].strip() in ("CPHE", "NPHE"):
        line = line[:17] + "PHE " + line[21:]
    return line


def write_phe_renamed_pdb(src, dst, max_atoms=None, append_end=False):
    n = 0
    with open(src) as f, open(dst, "w") as g:
        for line in f:
            if line.startswith(("ATOM", "HETATM")):
                if max_atoms and n >= max_atoms:
                    break
                line = rename_phe_line(line)
                n += 1
            g.write(line)
        if append_end:
            g.write("END\n")
    return dst


def load_phe_renamed_pdb(src, workdir=None, max_atoms=None, append_end=False):
    from openmm import app as mmapp
    stem = os.path.splitext(os.path.basename(str(src)))[0]
    if workdir is not None:
        os.makedirs(workdir, exist_ok=True)
        dst = os.path.join(workdir, f"{stem}_phe.pdb")
        return mmapp.PDBFile(write_phe_renamed_pdb(str(src), dst, max_atoms, append_end))
    with tempfile.TemporaryDirectory(prefix="boltzmap_pdb_") as tmp:
        dst = os.path.join(tmp, f"{stem}_phe.pdb")
        return mmapp.PDBFile(write_phe_renamed_pdb(str(src), dst, max_atoms, append_end))


# --------------------------------------------------------------------------- #
#  systems
# --------------------------------------------------------------------------- #
def forcefield():
    """``ForceField('amber14/protein.ff15ipq.xml', 'implicit/gbn2.xml')``."""
    from openmm import app as mmapp
    return mmapp.ForceField(*FORCEFIELD)


def create_system(topology, constraints="hbonds", remove_cm_motion=True, ff=None):
    """ff15ipq + GBn2, NoCutoff system.

    remove_cm_motion : True for decode energies and the decomposition (OpenMM default),
        False for the COM-restrained MD drivers
    """
    from openmm import app as mmapp
    if constraints is None:
        cons = None
    else:
        cons = {"hbonds": mmapp.HBonds, "none": None}[str(constraints).lower()]
    ff = ff or forcefield()
    return ff.createSystem(topology, nonbondedMethod=mmapp.NoCutoff,
                           constraints=cons, removeCMMotion=remove_cm_motion)


def assign_decomposition_groups(system):
    """Put every force in its own group (group = force index); return the labels."""
    labels = []
    for gi, force in enumerate(system.getForces()):
        force.setForceGroup(gi)
        labels.append(LABELS.get(force.__class__.__name__, force.__class__.__name__))
    return labels


def column_names(labels):
    """Decomposition CSV column names; repeated labels are deduplicated as label_2, ..."""
    counts, cols = {}, []
    for lbl in labels:
        counts[lbl] = counts.get(lbl, 0) + 1
        cols.append(lbl if counts[lbl] == 1 else f"{lbl}_{counts[lbl]}")
    return [f"{c}_kJ_per_mol" for c in cols]


def assign_physical_groups(system):
    """Force groups of the COM-restrained MD drivers (bond 0, angle 1, torsion 2,
    nonbonded 3, GB and everything else 4); the restraint is added later in group 5."""
    for f_ in system.getForces():
        f_.setForceGroup(PHYS_FORCE_GROUPS.get(f_.__class__.__name__, PHYS_DEFAULT_GROUP))


def com_spring_constant(kappa, kT=KT):
    """k = 2 kappa kB T in kJ/mol/nm^2 for kappa in A^-2 (``2.0*KAPPA*KT*100.0``)."""
    return 2.0 * kappa * kT * 100.0


def add_com_restraint(system, groups, kappa=None, kspring=None, force_group=RESTRAINT_GROUP):
    """Add the bead-COM restraint 0.5 k |COM_b - R_b|^2 as a CustomCentroidBondForce.

    groups : atom-index lists, one per bead (``mapping.bead_atom_groups``); the centroid
        of each group is mass-weighted (CustomCentroidBondForce default).
    kappa : A^-2 (k = com_spring_constant(kappa)), or give ``kspring`` in kJ/mol/nm^2.

    Targets start at the origin; set them per frame with ``set_restraint_targets``.
    Returns the force.
    """
    import openmm as mm
    if kspring is None:
        if kappa is None:
            raise ValueError("give kappa or kspring")
        kspring = com_spring_constant(kappa)
    rest = mm.CustomCentroidBondForce(1, RESTRAINT_EXPRESSION)
    for pname in ("gx", "gy", "gz"):
        rest.addPerBondParameter(pname)
    rest.addGlobalParameter("kk", kspring)
    for g in groups:
        gi = rest.addGroup([int(a) for a in g])
        rest.addBond([gi], [0.0, 0.0, 0.0])
    rest.setForceGroup(force_group)
    system.addForce(rest)
    return rest


def set_restraint_targets(rest, context, R):
    """Move the restraint targets to the bead positions R (n_beads, 3) in Angstrom."""
    for b in range(R.shape[0]):
        rest.setBondParameters(b, [b], [R[b, 0] * .1, R[b, 1] * .1, R[b, 2] * .1])
    rest.updateParametersInContext(context)


# --------------------------------------------------------------------------- #
#  contexts and energies
# --------------------------------------------------------------------------- #
def physical_energy(context, groups=None):
    """Potential energy (kJ/mol) of the physical force groups only (no restraint)."""
    from openmm import unit
    groups = PHYS_GROUPS if groups is None else groups
    return context.getState(getEnergy=True, groups=groups).getPotentialEnergy() \
        .value_in_unit(unit.kilojoule_per_mole)


def decomposition_simulation(topology_pdb):
    import openmm as mm
    from openmm import app

    pdb = app.PDBFile(str(topology_pdb))
    system = app.ForceField(*FORCEFIELD).createSystem(
        pdb.topology, nonbondedMethod=app.NoCutoff, constraints=None
    )

    labels = []
    for gi, force in enumerate(system.getForces()):
        force.setForceGroup(gi)
        labels.append(LABELS.get(force.__class__.__name__, force.__class__.__name__))

    plat = mm.Platform.getPlatformByName("CPU")
    sim = app.Simulation(
        pdb.topology, system, mm.VerletIntegrator(0.001), plat, {"Threads": "1"}
    )
    return sim, labels


def decompose_energies(context, coords_nm, n_groups):
    """(n, natoms, 3) positions in nm -> (n, 1 + n_groups) [total, per-group] kJ/mol."""
    from openmm.unit import kilojoule_per_mole

    out = np.empty((len(coords_nm), 1 + n_groups), dtype=np.float64)
    for i, xyz in enumerate(coords_nm):
        context.setPositions(xyz)
        out[i, 0] = (
            context.getState(getEnergy=True)
            .getPotentialEnergy()
            .value_in_unit(kilojoule_per_mole)
        )
        for gi in range(n_groups):
            out[i, 1 + gi] = (
                context.getState(getEnergy=True, groups={gi})
                .getPotentialEnergy()
                .value_in_unit(kilojoule_per_mole)
            )
    return out


_WORKER = {}


def _init_worker(topology_pdb):
    sim, labels = decomposition_simulation(topology_pdb)
    _WORKER["sim"] = sim
    _WORKER["labels"] = labels


def _energies_chunk(coords_nm):
    return decompose_energies(_WORKER["sim"].context, coords_nm, len(_WORKER["labels"]))


def decompose(coords_ang, frame_index, topology_pdb, nproc=1, chunk=250, desc=""):
    """Per-frame energy decomposition as a DataFrame (compute_energy_decomp.decompose).

    coords_ang : (n, natoms, 3) in Angstrom (converted with float64 * 0.1)
    frame_index : (n,) written to the ``frame`` column
    Returns a DataFrame with columns frame, total_kJ_per_mol, <label>_kJ_per_mol...
    in force order, i.e. the layout of energy_components_*_50k.csv.
    """
    import pandas as pd

    _, labels = decomposition_simulation(topology_pdb)
    coords_nm = np.ascontiguousarray(coords_ang, dtype=np.float64) * 0.1

    chunks = [coords_nm[i: i + chunk] for i in range(0, len(coords_nm), chunk)]
    print(f"[{desc}] {len(coords_nm)} frames, {len(chunks)} chunks, {nproc} workers")

    if nproc == 1:
        _init_worker(str(topology_pdb))
        parts = [_energies_chunk(c) for c in chunks]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(nproc, initializer=_init_worker, initargs=(str(topology_pdb),)) as pool:
            parts = []
            for k, part in enumerate(pool.imap(_energies_chunk, chunks), 1):
                parts.append(part)
                if k % 20 == 0 or k == len(chunks):
                    print(f"  [{desc}] {k}/{len(chunks)} chunks", flush=True)

    energies = np.concatenate(parts, axis=0)
    df = pd.DataFrame(energies, columns=["total_kJ_per_mol"] + column_names(labels))
    df.insert(0, "frame", frame_index)
    return df


def build_energy_context(ref_pdb, constraints="hbonds", platform_name=None, workdir=None):
    """Decode-side energy context (decode_molsel_single.py ``build_context``).

    NPHE/CPHE -> PHE, NoCutoff, constraints=HBonds by default (this REMOVES the X-H
    stretch terms from U, matching the reference MD), removeCMMotion=True,
    VerletIntegrator(0.001 ps), CPU platform with 1 thread unless ``platform_name`` is
    given. Returns (context, platform name).
    """
    import openmm as mm
    from openmm import unit

    top = load_phe_renamed_pdb(ref_pdb, workdir=workdir)
    cons = {"hbonds": "hbonds", "none": None}[constraints.lower()]
    system = create_system(top.topology, constraints=cons, remove_cm_motion=True)
    order = [platform_name] if platform_name else ["CPU"]
    plat, err = None, None
    for n in order:
        try:
            plat = mm.Platform.getPlatformByName(n)
            break
        except Exception as e:
            err = e
    if plat is None:
        raise RuntimeError(f"OpenMM platform {order} unavailable: {err}")
    ctx = mm.Context(system, mm.VerletIntegrator(0.001 * unit.picoseconds), plat)
    if plat.getName() == "CPU":
        try:
            plat.setPropertyValue(ctx, "Threads", "1")
        except Exception:
            pass
    return ctx, plat.getName()


def single_point_energies(ctx, coords):
    from openmm import unit
    out = np.empty(coords.shape[0], dtype=np.float64)
    for i, x in enumerate(coords):
        if not np.isfinite(x).all():
            out[i] = np.inf
            continue
        ctx.setPositions(x * unit.angstrom)
        e = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(
            unit.kilojoule_per_mole)
        out[i] = e if np.isfinite(e) else np.inf
    return out
