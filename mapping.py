"""
Coarse-grained bead definitions and center-of-mass mapping for diphenylalanine (FF).

Each molecule contains two phenylalanine residues, represented by four beads per residue in the following order:

    BB_n, SC1_n, SC2_n, SC3_n, BB_c, SC1_c, SC2_c, SC3_c

The position of each bead is the mass-weighted center of its constituent atoms:

    R_b = sum_i(m_i * r_i) / sum_i(m_i)

where the sum runs over all atoms assigned to bead b.

For a system of N molecules, the CG coordinates are arranged in molecule-major order with shape (N, 8, 3).

Atom masses are supplied explicitly to accommodate the different mass conventions used in CG mapping, normalizing-flow decoding
and COM-restrained molecular dynamics.

For periodic systems, molecules must be made whole before mapping.
"""

import numpy as np

# frozen copies of prep_inputs.py lines 20-23
BB_ATOM_NAMES = ['N', 'C', 'O', 'CA', 'H', 'HA', 'H1', 'H2', 'H3', 'OXT']
SC1_ATOM_NAMES = ['CB', 'HB2', 'HB3', 'CG', 'CD1', 'HD1']
SC2_ATOM_NAMES = ['CE1', 'HE1', 'CZ', 'HZ']
SC3_ATOM_NAMES = ['CE2', 'HE2', 'CD2', 'HD2']

BEAD_TYPES = ("BB", "SC1", "SC2", "SC3")
BEAD_ATOMS = {"BB": BB_ATOM_NAMES, "SC1": SC1_ATOM_NAMES,
              "SC2": SC2_ATOM_NAMES, "SC3": SC3_ATOM_NAMES}
# decoder / model names, in decode order (= prep_inputs save_labels)
BEAD_NAMES = ("BB_n", "SC1_n", "SC2_n", "SC3_n", "BB_c", "SC1_c", "SC2_c", "SC3_c")

RES_PER_MOL = 2
BEADS_PER_MOL = RES_PER_MOL * len(BEAD_TYPES)    # 8
ATOMS_PER_MOL = 43                               # FF_emin.pdb


def bead_atom_groups(atom_names, residue_index):
    """Atom-index groups, one per bead, in CG order (residue-major, then BB SC1 SC2 SC3).

    Parameters
    ----------
    atom_names : sequence of str
        Atom names in topology order (e.g. ``[a.name for a in top.atoms()]``).
    residue_index : sequence of int
        0-based residue index of each atom (e.g. ``a.residue.index`` in OpenMM).

    Returns
    -------
    groups : list of lists of int
        ``len(groups) == 4 * n_residues``; each list is ascending. For FF_emin.pdb this is
        the same grouping as refine_md_fiber_single.py (``groups = [[i for i in range(nat)
        if names[i] in L and resi[i] == r] for r in (0, 1) for L in (BB, SC1, SC2, SC3)]``)
        and, molecule by molecule, refine_md_fiber_box.py's ``bead_groups``.

    Raises
    ------
    ValueError if any bead group is empty.
    """
    names = list(atom_names)
    resi = [int(r) for r in residue_index]
    nat = len(names)
    residues = sorted(set(resi))
    lists = (BB_ATOM_NAMES, SC1_ATOM_NAMES, SC2_ATOM_NAMES, SC3_ATOM_NAMES)
    groups = [[i for i in range(nat) if names[i] in L and resi[i] == r]
              for r in residues for L in lists]
    for k, g in enumerate(groups):
        if not g:
            raise ValueError(f"empty bead group {BEAD_TYPES[k % 4]} in residue "
                             f"{residues[k // 4]}")
    return groups


def topology_atom_groups(topology):
    """``bead_atom_groups`` for an OpenMM Topology (or anything with ``.atoms()``)."""
    atoms = list(topology.atoms())
    return bead_atom_groups([a.name for a in atoms], [a.residue.index for a in atoms])


def element_masses(topology):
    """OpenMM element masses (amu, float64) of every atom of an OpenMM Topology."""
    from openmm import unit
    return np.array([a.element.mass.value_in_unit(unit.dalton) for a in topology.atoms()],
                    dtype=np.float64)


def mass_weighted_com(positions, masses):
    """Mass-weighted centre of a set of atoms.

        com = sum_i m_i x_i / sum_i m_i

    Same expression (and summation order) as MDAnalysis ``AtomGroup.center_of_mass()``
    for one group, generate_cg_box.py and the refinement drivers.

    positions : (n_atoms, 3); masses : (n_atoms,). Returns (3,) float64.
    """
    positions = np.asarray(positions)
    masses = np.asarray(masses, dtype=np.float64)
    return (positions * masses[:, None]).sum(0) / masses.sum()


def bead_coms(x, groups, masses):
    """Bead positions of one configuration.

    x : (n_atoms, 3) coordinates (any unit; the result has the same unit)
    groups : list of atom-index lists (``bead_atom_groups``)
    masses : (n_atoms,) atom masses

    Returns (n_beads, 3) float64. Identical to
    ``np.array([(x[g]*mass[g][:,None]).sum(0)/mass[g].sum() for g in groups])`` in
    refine_md_fiber_single.py / refine_md_fiber_box.py. Molecules are not unwrapped; for
    a periodic box make each molecule whole first (generate_cg_box.py unwraps by
    fragments before mapping).
    """
    x = np.asarray(x)
    masses = np.asarray(masses, dtype=np.float64)
    return np.array([(x[g] * masses[g][:, None]).sum(0) / masses[g].sum() for g in groups])


def map_trajectory(X, groups, masses):
    """``bead_coms`` for every frame of X (n_frames, n_atoms, 3) -> (n_frames, n_beads, 3)."""
    X = np.asarray(X)
    out = np.empty((X.shape[0], len(groups), 3), dtype=np.float64)
    for f in range(X.shape[0]):
        out[f] = bead_coms(X[f], groups, masses)
    return out


def com_deviation(x, cg, groups, masses):
    """|COM_b(x) - R_b| per bead (the decode/refine mapping check), shape (n_beads,)."""
    return np.linalg.norm(bead_coms(x, groups, masses) - np.asarray(cg), axis=-1)


def xyz_bead_label(bead_type, resname):
    """Bead label used in the CG .xyz files, e.g. ``BB_nphe`` or ``SC3_cphe``."""
    return f"{bead_type}_{resname.strip().lower()}"
