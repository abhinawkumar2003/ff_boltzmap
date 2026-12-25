"""
Molecular dynamics refinement of backmapped atomistic configurations.

COM-restrained molecular dynamics samples the target distribution

    pi_R(x) ~ exp(-beta * U(x))
              * exp(-kappa * sum_b |COM_b(x) - R_b|^2)

where U(x) is the physical potential energy, R_b is the target CG position of bead b, and kappa controls the restraint strength.

Simulations use the ff15ipq force field with GBn2 implicit solvent, no nonbonded cutoff and constraints on bonds involving hydrogen.

COM-restrained MD:
    Temperature          300 K
    Friction coefficient 1 ps^-1
    Integration timestep 1 fs
    Restraint strength   20000 A^-2

Physical energies are evaluated separately from the COM restraint.
No energy minimization is performed before refinement.

Unrestrained MD uses a 2 fs timestep with center-of-mass motion removal enabled.

Both protocols use the OpenMM LangevinMiddleIntegrator.
"""

from __future__ import annotations

import numpy as np

import energy
import mapping

TEMPERATURE_K = 300.0
FRICTION_PER_PS = 1.0
DT_FS = 1.0                     # restrained refinement step
KAPPA = 20000.0                 # A^-2, the paper's kappa (= decode kappa_map)
U_START_MAX = 1e7               # refine drivers: frames starting above this are failed
DCOM_SANE_A = 1.0               # refine drivers: post-MD |dCOM| above this = blown up

# checkpoint ladders (MD steps) of the archived runs
CHECKPOINTS_SINGLE = (0, 200, 500, 1000, 2000)              # refine_md_fiber_single.py
CHECKPOINTS_BOX = (0, 200, 400, 500, 1000, 1500, 2000)      # archived box refined2ps.npz (Fig 9)
CHECKPOINTS_SWEEP = (0, 200, 2000)                          # analyze_kappa_M_sweep.py refine()
CHECKPOINTS_FREE = (0, 10, 20, 50, 100, 200, 500, 1000, 1500, 2000)   # run_md_relax_decomp.py


def langevin_middle(temperature_K=TEMPERATURE_K, friction_per_ps=FRICTION_PER_PS,
                    dt_fs=DT_FS, timestep_ps=None):
    """LangevinMiddleIntegrator(T kelvin, friction / picosecond, dt).

    The refine drivers give the step as ``DT_FS * unit.femtoseconds``; the Fig 17
    relaxation gives it as ``0.002 * unit.picoseconds`` (pass ``timestep_ps``).
    """
    import openmm as mm
    from openmm import unit
    dt = (timestep_ps * unit.picoseconds) if timestep_ps is not None \
        else (dt_fs * unit.femtoseconds)
    return mm.LangevinMiddleIntegrator(temperature_K * unit.kelvin,
                                       friction_per_ps / unit.picosecond, dt)


def restrained_system(pdb_path, kappa=KAPPA, workdir=None):
    """System for COM-restrained MD of every molecule in ``pdb_path``.

    NPHE/CPHE -> PHE (renamed copy in a temporary directory), ff15ipq + GBn2, NoCutoff,
    HBonds, removeCMMotion=False, physical force groups 0-4, one COM restraint per bead
    (molecule-major bead order) in group 5 with k = 2 kappa kB T.

    Returns (pdb, system, restraint, groups) where ``groups`` are the bead atom-index
    lists and the restraint's bond b acts on groups[b].
    """
    pdb = energy.load_phe_renamed_pdb(pdb_path, workdir=workdir)
    system = energy.create_system(pdb.topology, constraints="hbonds", remove_cm_motion=False)
    energy.assign_physical_groups(system)
    groups = mapping.topology_atom_groups(pdb.topology)
    rest = energy.add_com_restraint(system, groups, kappa=kappa)
    return pdb, system, rest, groups


def system_masses(system):
    """Particle masses (amu) of an OpenMM System, as the drivers' mapping checks use."""
    from openmm import unit
    return np.array([system.getParticleMass(i).value_in_unit(unit.amu)
                     for i in range(system.getNumParticles())])


def context_with_fallback(system, integrator, platforms=("CUDA", "OpenCL", "CPU"),
                          gpu_properties=None):
    import openmm as mm
    for pn in platforms:
        try:
            props = gpu_properties if (gpu_properties and pn != "CPU") else {}
            ctx = mm.Context(system, integrator, mm.Platform.getPlatformByName(pn), props)
            return ctx, pn
        except Exception:
            continue
    raise RuntimeError(f"no OpenMM platform available among {platforms}")


def propagate_to_checkpoints(integrator, checkpoints, energy_fn):
    """Step the integrator through ``checkpoints`` (absolute step counts, first = 0).

    Returns the list of ``energy_fn()`` values after each checkpoint except the first
    (the caller records the t = 0 value itself, before drawing velocities):

        done = 0
        for st in checkpoints[1:]:
            integrator.step(st - done); done = st; U.append(energy_fn())
    """
    out = []
    done = 0
    for st in checkpoints[1:]:
        integrator.step(st - done)
        done = st
        out.append(energy_fn())
    return out


def free_md_system(topology):
    """Dynamics system of the Fig 17 free relaxation: HBonds, removeCMMotion=True."""
    return energy.create_system(topology, constraints="hbonds", remove_cm_motion=True)
