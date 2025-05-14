
import sys, os
import pickle
import numpy as np
from scipy.spatial.transform import Rotation
import openmm as mm
from openmm import app as mmapp
import MDAnalysis as mda
from MDAnalysis.analysis.bat import BAT
import tf_data_io


# Define force field to use throughout
forcefield = mmapp.ForceField('amber14/protein.ff15ipq.xml')

# Define initial atoms for BAT objects
init_atom_names = ['O', 'O', 'CA', 'CB'] + ['C', 'O', 'CA', 'CB']

# Define atoms to be selected in each CG bead
bb_atom_names = ['N', 'C', 'O', 'CA', 'H', 'HA', 'H1', 'H2', 'H3', 'OXT']
sc1_atom_names = ['CB', 'HB2', 'HB3', 'CG', 'CD1', 'HD1']
sc2_atom_names = ['CD2', 'HD2', 'CE2', 'HE2']
sc3_atom_names = ['CE1', 'HE1', 'CZ', 'HZ']


def get_h_bond_info(bat_obj):
    """
    Extracts information on bonds involving hydrogens from BAT object
    Ignores root atoms (which should not be hydrogens)

    Parameters
    ----------
    bat_obj : MDAnalysis BAT analysis object
        A BAT analysis object.

    Returns
    -------
    h_inds : list
        A list of BAT coordinate indices of bonds involving hydrogens
    non_h_inds : list
        A list of BAT coordinate indices for bonds NOT involving hydrogens
    h_bond_lengths : list
        A list of the lengths of bonds involving hydrogens
    """
    n_bonds = len(bat_obj._torsions)
    h_inds = []
    non_h_inds = list(range(n_bonds*3))
    h_bond_lengths = []

    for i, a in enumerate(bat_obj._ag1.atoms):
        if a.element == 'H':
            # Get index
            h_inds.append(i)
            non_h_inds.remove(i)
            # Get bond length
            res_name = a.residue.resname
            template = forcefield._templates[res_name]
            temp_ind1 = template.getAtomIndexByName(a.name)
            temp_ind2 = template.getAtomIndexByName(a.bonded_atoms[0].name)
            type1 = template.atoms[temp_ind1].type
            type2 = template.atoms[temp_ind2].type
            bset_1 = forcefield._forces[0].bondsForAtomType[type1]
            bset_2 = forcefield._forces[0].bondsForAtomType[type2]
            # Should only have ONE bond in intersection of sets
            bond_type_ind = list(bset_1.intersection(bset_2))[0]
            bond_len = forcefield._forces[0].length[bond_type_ind] * 10.0 # Convert from nm to Angstroms
            h_bond_lengths.append(bond_len)

    return h_inds, non_h_inds, h_bond_lengths


def get_unique_atom_types(mm_pdb):
    """
    Given an OpenMM PDBFile object, obtains the unique atom type names.
    Assumes the entire pdb contains potentially multiple chains with the same peptide.
    """
    # Following createSystem function of ForceField in OpenMM
    ff_data = forcefield._SystemData(mm_pdb.topology)
    _ = forcefield._matchAllResiduesToTemplates(ff_data, mm_pdb.topology, dict(), False)
    chain0 = [c for c in mm_pdb.topology.chains()][0]

    a_types = []
    type_dict = {}
    for a in chain0.atoms():
        if a not in ff_data.atomType:
            raise Exception("Could not identify atom type for atom '%s'." % str(a))
        typename = ff_data.atomType[a]
        if typename not in forcefield._atomTypes:
            msg  = "Could not find typename '%s' for atom '%s' in list of known atom types.\n" % (typename, str(a))
            raise Exception(msg)
        a_types.append(typename)
        type_dict[a.name] = typename

    unique_a_types = np.unique(a_types)

    return a_types, unique_a_types, type_dict


def modify_pdb_naming(mm_pdb):
    """
    Changes residue and atom names to match up with the forcefield.
    """
    # Need to set up so that residue names are NPHE and CPHE instead of PHE
    # That way collects correct atom types
    ff_data = forcefield._SystemData(mm_pdb.topology)
    templates_for_residues = forcefield._matchAllResiduesToTemplates(ff_data, mm_pdb.topology, dict(), False)
    for r in mm_pdb.topology.residues():
        r.name = templates_for_residues[r.index].name
        # Rename H, too, if this is N-terminal
        if r.name == 'NPHE':
            for a in r.atoms():
                if a.name == 'H':
                    a.name = 'H1'
    return mm_pdb


def map_CG_traj(uni,
              ag_list,
             ):
    """
    Maps an atomistic configuration or trajectory of FF peptides to CG coordinates

    Parameters
    ----------
    uni : MDAnalysis Universe object
        The universe, containing the trajectory to work with
    ag_list : list of AtomGroup objects
        Atom group objects built from the provided universe

    Returns
    -------
    all_CG : NumPy array
        Numpy array of shape (N_frames, N_residues, 4, 3), where each residue of PHE
        has 4 CG beads.
    """
    all_CG = []
    for frame in uni.trajectory:
        this_CG = [ag.center_of_mass(compound='residues')[:, None, :] for ag in ag_list]
        all_CG.append(np.concatenate(this_CG, axis=1))

    all_CG = np.array(all_CG)

    return all_CG


def build_BAT_from_uni(uni,
              bb_atoms = bb_atom_names, 
              sc1_atoms = sc1_atom_names, 
              sc2_atoms = sc2_atom_names,
              sc3_atoms = sc3_atom_names,
              ):
    """
    Builds BAT objects for all CG beads from a universe containing FF

    Only uses first frame and first FF molecule (assumed to be resid 1 and 2)
    """
    # NEED TO UPDATE!
    # Collect atom groups
    # Positive backbone residue
    BBpos_ag = uni.select_atoms('resid 1 and (' + 'name ' + ' or name '.join(bb_atoms) + ')')
    # Negative backbone residue
    BBneg_ag = uni.select_atoms('resid 2 and (' + 'name ' + ' or name '.join(bb_atoms) + ')')
    # Use O, C, CA as root for SC1
    SC1_ag = uni.select_atoms('resid 1 and (' + 'name ' + ' or name '.join(sc1_atoms.extend(['O', 'C', 'CA'])) + ')')
    # Use CA, CB, CG as root for SC2
    SC2_ag = uni.select_atoms('resid 1 and (' + 'name ' + ' or name '.join(sc2_atoms.extend(['CA', 'CB', 'CG'])) + ')')
    # Use CB, CG, CD1 as root for SC3
    SC3_ag = uni.select_atoms('resid 1 and (' + 'name ' + ' or name '.join(sc3_atoms.extend(['CB', 'CG', 'CD1'])) + ')')

    # Create BAT objects and run them all (on first frame)
    # Since initial atom is 'O', want to go C-terminus to N-terminus when decoding
    BBpos_bat = mda.analysis.bat.BAT(BBpos_ag, initial_atom='O')
    BBpos_bat.run(frames=[0,])
    BBneg_bat = mda.analysis.bat.BAT(BBneg_ag, initial_atom='O')
    BBneg_bat.run(frames=[0,])
    SC1_bat = mda.analysis.bat.BAT(SC1_ag, initial_atom='O')
    SC1_bat.run(frames=[0,])
    SC2_bat = mda.analysis.bat.BAT(SC2_ag, initial_atom='CA')
    SC2_bat.run(frames=[0,])
    SC3_bat = mda.analysis.bat.BAT(SC3_ag, initial_atom='CB')
    SC3_bat.run(frames=[0,])

    return BBpos_bat, BBneg_bat, SC1_bat, SC2_bat, SC3_bat


def build_per_mol_cg_onehot(tot_types):
    """
    Prepare base one-hot encoding for single CG molecule
    Hard-coded for FF molecule.
    Note have 10 categories, which correspond to bead types and bead types bonded to the CG bead to backmap.
    Remember that there are really only 3 MARTINI bead types, but SC1, SC2, and SC3 all
    involve different all-atom beads, so give different one-hot encodings to distinguish.
    Since only have other molecules (not same as target), will only make use of first five.
    Order is for C-terminal backbone, then sidechain, then N-terminal backbone and sidechain.
    Within one-hot types (along row), order is C-terminal BB, N_terminal BB, SC1, SC2, SC3.
    """
    per_mol_onehot_cg = np.zeros((8, tot_types))
    per_mol_onehot_cg[0, 0] = 1 # BB_c
    per_mol_onehot_cg[1, 2] = 1 # SC1_c
    per_mol_onehot_cg[2, 3] = 1 # SC2_c
    per_mol_onehot_cg[3, 4] = 1 # SC3_c
    per_mol_onehot_cg[4, 1] = 1 # BB_n
    per_mol_onehot_cg[5, 2] = 1 # SC1_n
    per_mol_onehot_cg[6, 3] = 1 # SC2_n
    per_mol_onehot_cg[7, 4] = 1 # SC3_n
    return per_mol_onehot_cg


def build_per_mol_aa_onehot(a_types, unique_a_types, n_cg_types, tot_types):
    """
    Builds one-hot encoding for all atoms in a list of atom types given a list
    of unique atom types and a number of CG types
    """
    per_mol_onehot_aa = np.zeros((len(a_types), tot_types))
    for i, t in enumerate(a_types):
        per_mol_onehot_aa[i, n_cg_types:(n_cg_types + len(unique_a_types))] = np.array(unique_a_types == t, dtype='float32')
    return per_mol_onehot_aa


def build_internal_cg_onehot(tot_types):
    """
    Given a CG bead index, build the one-hot encoding of CG beads in the same molecule.
    This is specific for FF decoded from C-terminus to N-terminus.
    Returns a list of encodings for all CG beads involving all other CG beads.
    (So each item in list is a NumPy array of size (7, tot_types)
    Order is always C_term_BB, C_term_SC... N_term_BB, N_term_SC...
    with bead to be decoded left out.
    """
    base_onehot = build_per_mol_cg_onehot(tot_types)

    c_bond = np.zeros(tot_types)
    c_bond[5] = 1
    n_bond = np.zeros(tot_types)
    n_bond[6] = 1
    sc1_bond = np.zeros(tot_types)
    sc1_bond[7] = 1
    sc2_bond = np.zeros(tot_types)
    sc2_bond[8] = 1
    sc3_bond = np.zeros(tot_types)
    sc3_bond[9] = 1

    c_BB = np.delete(base_onehot, 0, axis=0)
    c_BB[0, :] = sc1_bond
    c_BB[3, :] = n_bond

    c_SC1 = np.delete(base_onehot, 1, axis=0)
    c_SC1[0, :] = c_bond
    c_SC1[1, :] = sc2_bond
    c_SC1[2, :] = sc3_bond

    c_SC2 = np.delete(base_onehot, 2, axis=0)
    c_SC2[1, :] = sc1_bond
    c_SC2[2, :] = sc3_bond

    c_SC3 = np.delete(base_onehot, 3, axis=0)
    c_SC3[1, :] = sc1_bond
    c_SC3[2, :] = sc2_bond

    n_BB = np.delete(base_onehot, 4, axis=0)
    n_BB[0, :] = c_bond
    n_BB[4, :] = sc1_bond

    n_SC1 = np.delete(base_onehot, 5, axis=0)
    n_SC1[4, :] = n_bond
    n_SC1[5, :] = sc2_bond
    n_SC1[6, :] = sc3_bond

    n_SC2 = np.delete(base_onehot, 6, axis=0)
    n_SC2[5, :] = sc1_bond
    n_SC2[6, :] = sc3_bond

    n_SC3 = np.delete(base_onehot, 7, axis=0)
    n_SC3[5, :] = sc1_bond
    n_SC3[6, :] = sc2_bond

    return [c_BB, c_SC1, c_SC2, c_SC3, n_BB, n_SC1, n_SC2, n_SC3]


def build_internal_aa_onehot(aa_atom_names, unique_a_types, atom_type_dict, n_cg_types, tot_types):
    """
    Puts together one-hot encoding for AA atoms within a molecule
    Returns a list of arrays, one for each CG bead to decode
    Respects order of decoding so that the ith entry only contains the
    atoms from the j < i beads
    Input is list of lists of atom names for each CG bead, unique atom types,
    dictionary mapping names to types, and numbers of CG types and total 
    types for one-hot encodings.
    """
    base_onehot = []
    for name_list in aa_atom_names:
        this_types = [atom_type_dict[n] for n in name_list]
        this_onehot = np.zeros((len(this_types), tot_types))
        for i, t in enumerate(this_types):
            this_onehot[i, (n_cg_types + len(unique_a_types)):] = np.array(unique_a_types == t, dtype='float32')
        base_onehot.append(this_onehot)

    internal_aa_onehot = []
    for i in range(len(aa_atom_names)):
        if i == 0:
            internal_aa_onehot.append(np.array([[]]*tot_types).T)
        else:
            internal_aa_onehot.append(np.vstack(base_onehot[:i]))

    return internal_aa_onehot


def get_atom_names_per_cg(uni,
                          mol_num=0,
                          bb_atoms = bb_atom_names, 
                          sc1_atoms = sc1_atom_names, 
                          sc2_atoms = sc2_atom_names,
                          sc3_atoms = sc3_atom_names,
                         ):
    """
    Obtains a list of atom names associated with each CG bead in a molecule.
    Output list of lists is in order of decoding for the CG beads.
    Hard-coded for specific decoding order of FF.
    """
    # Create atom group selection strings from lists of atom names
    bb_sel_str = 'name ' + ' or name '.join(bb_atoms)
    sc1_sel_str = 'name ' + ' or name '.join(sc1_atoms)
    sc2_sel_str = 'name ' + ' or name '.join(sc2_atoms)
    sc3_sel_str = 'name ' + ' or name '.join(sc3_atoms)

    # For all atoms in this molecule
    mol_aa_ag = uni.select_atoms('segid %i'%mol_num)
    # For atoms associated with each CG bead of this molecule
    # And for BAT coordinate conversion
    mol_cg_ags = []
    bat_ags = []
    # Note working from C-terminus to N-terminus to make applying BAT from MDAnalysis easier
    # To decode molecule, will do one residue at a time, C-terminus to N-terminus
    # Could also see backbone, then sidechains, which would just change order in *_ags lists
    for r in range(len(mol_aa_ag.residues) - 1, -1, -1):
        mol_cg_ags.append(mol_aa_ag.residues[r].atoms.select_atoms(bb_sel_str))
        mol_cg_ags.append(mol_aa_ag.residues[r].atoms.select_atoms(sc1_sel_str))
        mol_cg_ags.append(mol_aa_ag.residues[r].atoms.select_atoms(sc2_sel_str))
        mol_cg_ags.append(mol_aa_ag.residues[r].atoms.select_atoms(sc3_sel_str))

    # Get names of atoms in sets of AA positions corresponding to each CG bead
    aa_atom_names = []
    for ag in mol_cg_ags:
        aa_atom_names.append([a.name for a in ag.atoms])

    return aa_atom_names


def build_atom_groups(uni,
                      mol_num=0,
                      bb_atoms = bb_atom_names, 
                      sc1_atoms = sc1_atom_names, 
                      sc2_atoms = sc2_atom_names,
                      sc3_atoms = sc3_atom_names,
                     ):
    """
    Given a universe and a molecule (i.e., segment) number, builds all
    atom groups associated with the molecule of interest, with one
    for each CG bead in the molecule, or bead type in other molecules
    Return is multiple lists of these atom groups, one for CG beads,
    one corresponding to BAT coordinates to decode for each CG bead,
    on full atom group for the non-molecule AA atoms, and another list
    of atom groups for the CG beads in all other molecules.
    """
    # Create atom group selection strings from lists of atom names
    bb_sel_str = 'name ' + ' or name '.join(bb_atoms)
    sc1_sel_str = 'name ' + ' or name '.join(sc1_atoms)
    sc2_sel_str = 'name ' + ' or name '.join(sc2_atoms)
    sc3_sel_str = 'name ' + ' or name '.join(sc3_atoms)

    # For all atoms in this molecule
    mol_aa_ag = uni.select_atoms('segid %s'%mol_num)
    # For atoms associated with each CG bead of this molecule
    # And for BAT coordinate conversion
    mol_cg_ags = []
    bat_ags = []
    # Note working from C-terminus to N-terminus to make applying BAT from MDAnalysis easier
    # To decode molecule, will do one residue at a time, C-terminus to N-terminus
    # Could also see backbone, then sidechains, which would just change order in *_ags lists
    for r in range(len(mol_aa_ag.residues) - 1, -1, -1):
        mol_cg_ags.append(mol_aa_ag.residues[r].atoms.select_atoms(bb_sel_str))
        mol_cg_ags.append(mol_aa_ag.residues[r].atoms.select_atoms(sc1_sel_str))
        mol_cg_ags.append(mol_aa_ag.residues[r].atoms.select_atoms(sc2_sel_str))
        mol_cg_ags.append(mol_aa_ag.residues[r].atoms.select_atoms(sc3_sel_str))
        if r == len(mol_aa_ag.residues) - 1:
            # For C-terminal residue, will include position of root atom as training prediction
            bat_ags.append(mol_aa_ag.residues[r].atoms.select_atoms(bb_sel_str))
        else:
            # For N-terminal residue (or others in between if had them), use previous residue for root atoms
            # Note order to make atom selection (with sorted=False) work for selecting previous C as root atom
            bat_ags.append(mol_aa_ag.residues[r+1].atoms.select_atoms('name C or name CA or name N')
                           + mol_aa_ag.residues[r].atoms.select_atoms(bb_sel_str))
        # Use O, C, CA as root for SC1
        bat_ags.append(mol_aa_ag.residues[r].atoms.select_atoms(sc1_sel_str + ' or name ' + ' or name '.join(['O', 'C', 'CA'])))
        # Use CA, CB, CG as root for SC2
        bat_ags.append(mol_aa_ag.residues[r].atoms.select_atoms(sc2_sel_str + ' or name ' + ' or name '.join(['CA', 'CB', 'CG'])))
        # Use CB, CG, CD1 as root for SC3
        bat_ags.append(mol_aa_ag.residues[r].atoms.select_atoms(sc3_sel_str + ' or name ' + ' or name '.join(['CB', 'CG', 'CD1'])))

    # For all atoms not in this molecule
    other_aa_ag = uni.select_atoms('not segid %s'%mol_num)
    # For atoms representing specific CG beads not in this molecule
    other_cg_ags = [other_aa_ag.select_atoms(bb_sel_str),
                    other_aa_ag.select_atoms(sc1_sel_str),
                    other_aa_ag.select_atoms(sc2_sel_str),
                    other_aa_ag.select_atoms(sc3_sel_str),
                   ]

    return mol_cg_ags, bat_ags, other_aa_ag, other_cg_ags


def align_to_ref(to_align_coords, ref_coords):
    """
    Aligns one set of points to another, returning both the shift and the rotation matrix.
    Could return scipy Rotation object to apply the rotation matrix to arbitrary sets of coordinates.
    With that Rotation class, can invert the rotation, too, which could be nice to keep in mind.
    Note using center of geometry since assume aligning CG structures where will not consider masses.
    """
    # Calculate center of geometry
    # Assume reference center is already at zero
    to_align_cog = np.average(to_align_coords, axis=0)
    shift = -to_align_cog

    # Find rotation matrix and return as Rotation object
    rot, _ = Rotation.align_vectors(ref_coords, to_align_coords - to_align_cog)

    return shift, rot.as_matrix()


def wrap_coords(ref, coords, box_dims):
    """
    Wraps coordinates periodically around a reference using box dimensions.
    """
    diffs = coords - ref
    wrapped_diffs = diffs - box_dims * np.round(diffs / box_dims)
    wrapped_coords = wrapped_diffs + ref
    return wrapped_coords


def create_inputs_for_mol(uni,
    mol_num,
    single_mol_onehot,
    single_cg_onehot,
    internal_aa_onehot,
    internal_cg_onehot,
    ref_cg_pos,
    rng=np.random.default_rng(),
    ):
    """
    Given an MDAnalysis universe, gathers training inputs for a single molecule.

    Parameters
    ----------
    uni : MDAnalysis Universe object
        Universe to work with
    mol_num : int
        The number of the molecule to work with, indexed at zero (like segid for MDAnalysis)
    single_mol_onehot : NumPy array
        One-hot encoding for a single molecule in AA representation
    single_cg_onehot : NumPy array
        One-hot encoding for a single molecule in CG representation
    internal_aa_onehot : List of NumPy arrays
        One-hot encodings for all other atoms in the molecule for each CG bead
    internal_cg_onehot : List of NumPy arrays
        One-hot encodings for all other CG beads in the molecule for each CG bead
    ref_cg_pos : NumPy array
        Reference positions for a CG FF molecule that will be used to align all frames
    rng : random number generated (default np.random.default_rng()
        Generates random numbers for selecting other molecules

    Returns
    -------
    box_dims : List of NumPy arrays
        List of arrays representing box dimensions for each frame
    cg_pos : List of lists of NumPy arrays
        List of arrays of all CG positions in a randomly selected molecule for all frames
    cg_onehot : List of lists of NumPy arrays
        List of one-hot for other CG beads in the same molecule for each CG bead
    aa_pos_xyz : List of list of NumPy arrays
        For each frame, contains a list of arrays for all atoms associated with a CG position
        (in Cartesian coordinates)
    aa_pos_bat : List of list of NumPy arrays
        For each frame, contains a list of arrays for all atoms associated with a CG position
        (in BAT coordinates)
    aa_onehot : List of lists of NumPy arrays
        List of one-hot for other atoms in the same molecule for each CG bead
    all_other : List of NumPy arrays
        For each frame, CG and AA (randomly seleced) coordinates for sets of other molecules
    all_other_onehot : List of NumPy arrays
        One-hot encoding for set of other atoms
    bat_objs : List of BAT MDAnalysis objects
        BAT objects for each CG bead in this molecule
    """
    # Need to create a number of atom groups
    mol_cg_ags, bat_ags, other_aa_ag, other_cg_ags = build_atom_groups(uni, mol_num=mol_num)

    # Including just all of the atoms
    all_ag = uni.select_atoms('all')

    # Loop over trajectory and obtain all inputs
    box_dims = []
    cg_pos = [[] for i in range(len(mol_cg_ags))]
    cg_onehot = [[] for i in range(len(mol_cg_ags))]
    aa_pos_xyz = [[] for i in range(len(mol_cg_ags))]
    aa_onehot = [[] for i in range(len(mol_cg_ags))]
    # Since BAT analysis only checks whether a terminal atom has bonds with ANY atoms rather
    # than any in the same atom group, must pull all coordinates and create new universe later for BAT
    # (so that allows for terminal atoms with only one bond in the group, but many outside)
    aa_xyz_for_bat = [[] for i in range(len(mol_cg_ags))]
    all_other = []
    all_other_onehot = []

    for i, frame in enumerate(uni.trajectory[:10]):

        # Want to align trajectory to the CG representation of chosen molecule to a fixed reference structure
        # Don't use alignment to AA reference since won't have that during decoding
        # Note that to preserve relative atom locations, shift, wrap, then rotate so nearest imaging unnecessary
        # UPDATE: Only doing last part since including rotationally equivariant information in embedding
        # Instead, just center around CG bead of interest
        # So will do later without using atom groups
#        this_cg_pos = np.array([a.center_of_mass() for a in mol_cg_ags])
#         align_shift, align_rot = align_to_ref(this_cg_pos, ref_cg_pos)
#        # Shift so molecule of interest is at the center of the periodic box
#        # Really just CG bead of interest
#        bbox_center = 0.5*all_ag.dimensions[:3]
#        all_ag.translate(align_shift + bbox_center)
#        # Wrap all molecules into the periodic box (really atoms, ignore keeping molecules whole)
#        all_ag.wrap(compound='atoms')
#        # Shift so molecule of interest is at the origin
#        all_ag.translate(-bbox_center)
#        # Rotate to align with the reference
#        all_ag.rotate(align_rot)

        # Just need box dimensions
        box_dims.append(all_ag.dimensions[:3])

        # Loop over each CG bead
        for j in range(len(mol_cg_ags)):
            # Obtain CG positions for molecule of interest
            cg_pos[j].append(mol_cg_ags[j].center_of_mass())

            # Obtain CG one-hot encoding to include for this bead
            cg_onehot[j].append(internal_cg_onehot[j])
        
            # Obtain AA positions for molecule of interest
            aa_pos_xyz[j].append(mol_cg_ags[j].atoms.positions)

            # Obtain AA one-hot encoding to include for this bead
            aa_onehot[j].append(internal_aa_onehot[j])

            # Get AA BAT coordinates for molecule of interest
            aa_xyz_for_bat[j].append(bat_ags[j].atoms.positions)

        # Assemble coordinates from other molecules, but only if have other molecules
        if len(uni.segments) == 1:
            all_other.append(np.array([[]]*3).T)
            all_other_onehot.append(np.tile(single_mol_onehot, (0, 1)))

        else:
            # Randomly select set of other AA coordinates to keep
            this_num_sel = rng.choice(len(uni.segments) - 1)
            this_rand_sel = rng.choice(len(uni.segments) - 1, size=this_num_sel, replace=False)
            this_other_aa = other_aa_ag.segments[this_rand_sel].atoms.positions

            # Keep track of all other CG coordinates
            this_other_cg = [ag.center_of_mass(compound='residues')[:, None, :] for ag in other_cg_ags]
            # Concatenate so (N_residues, N_beads_per_residue, 3)
            this_other_cg = np.concatenate(this_other_cg, axis=1)
            # Reshape so (N_molecules, N_beads_per_molecule, 3)
            this_other_cg = np.reshape(this_other_cg, (this_other_cg.shape[0]//2, -1, 3))
            # Re-order so do C-terminal first, as expected by one-hot encoding
            this_other_cg = this_other_cg[:, [4, 5, 6, 7, 0, 1, 2, 3], :]
            # Reshape so (N_CG_particles, 3)
            this_other_cg = np.reshape(this_other_cg, (-1, 3))

            # One-hot encoding for other AA coordinates
            this_other_aa_onehot = np.tile(single_mol_onehot, (len(this_rand_sel), 1))
        
            # One-hot encoding for other CG coordinates
            this_other_cg_onehot = np.tile(single_cg_onehot, (len(uni.segments) - 1, 1))

            # Combine other coords and one-hots together (CG and AA)
            all_other.append(np.vstack([this_other_aa, this_other_cg]))
            all_other_onehot.append(np.vstack([this_other_aa_onehot, this_other_cg_onehot]))

    # Create BAT objects and run them
    # (maybe more efficient to run as loop over trajectory, but harder to figure out)
    bat_objs = []
    aa_pos_bat = []
    for j in range(len(mol_cg_ags)):
        this_struc = bat_ags[j].atoms.convert_to('PARMED')
        this_uni = mda.Universe(this_struc, np.array(aa_xyz_for_bat[j]))
        this_ag = this_uni.select_atoms('all')
        # sorted=False so that get first atom in selection - mostly won't matter except for non-C-terminal backbone beads
        this_init = this_ag.select_atoms('name %s'%init_atom_names[j], sorted=False).atoms[0]
        this_bat = BAT(this_ag, initial_atom=this_init)
        this_bat.run()
        bat_objs.append(this_bat)
        # Remove bonds involving hydrogen (will be constrained)
        # Note that this ignores root atoms in indices
        # So need to exclude first 9 DOFs unless this is for the backbone C-terminal bead
        h_inds, non_h_inds, hb_lengths = get_h_bond_info(this_bat)
        non_root_pos = this_bat.results.bat[:, 9:][:, non_h_inds]
        if j == 0:
            aa_pos_bat.append(np.hstack([this_bat.results.bat[:, :9], non_root_pos]))
        else:
            aa_pos_bat.append(non_root_pos)

    return box_dims, cg_pos, cg_onehot, aa_pos_xyz, aa_pos_bat, aa_onehot, all_other, all_other_onehot, bat_objs


if __name__ == '__main__':

    args = sys.argv[1:]
    pdb_file = args[0]
    traj_file = args[1]
    cg_ref_file = args[2]

    # Load pdb file with OpenMM
    mm_pdb = mmapp.PDBFile(pdb_file)
    mm_pdb = modify_pdb_naming(mm_pdb)

    # Load trajectory with MDAnalysis universe
    uni = mda.Universe(mm_pdb.topology, traj_file)

    # Load the CG reference file and get coordinates
    cg_uni = mda.Universe(cg_ref_file)
    ref_cg_pos = cg_uni.trajectory[0].positions

    # Prepare one-hot encodings
    # First just define number of CG types we will use
    n_cg_types = 10

    # Prepare base one-hot encodings (for single FF molecule)
    # Start by pulling atom types from the force field, but only for first molecule (chain)
    a_types, unique_a_types, atom_type_dict = get_unique_atom_types(mm_pdb)

    # Get total number of one-hot types
    tot_types = n_cg_types + 2*len(unique_a_types)

    print('Number of CG one-hot types:    %i'%n_cg_types)
    print('Number of AA one-hot types:    %i'%(2*len(unique_a_types)))
    print('Number of total one-hot types: %i'%tot_types)

    # Build one-hot information for single molecule AA and CG particles
    per_mol_onehot_aa = build_per_mol_aa_onehot(a_types, unique_a_types, n_cg_types, tot_types)
    per_mol_onehot_cg = build_per_mol_cg_onehot(tot_types)

    # Also need atom names associated with each bead in a single molecule
    aa_atom_names = get_atom_names_per_cg(uni)

    # Construct AA one-hot encodings for atoms within a molecule (list with one encoding per CG bead)
    internal_onehot_aa = build_internal_aa_onehot(aa_atom_names, unique_a_types, atom_type_dict, n_cg_types, tot_types)
    
    # Create CG one-hot encodings for beads within a molecule (list with one encoding per CG bead)
    internal_onehot_cg = build_internal_cg_onehot(tot_types)

    # For each molecule index, loop over trajectory and collect data
    # Save that data to a separate TF dataset for each molecule
    rng = np.random.default_rng(seed=42)
    for i in range(2): #len(uni.segments)):

        # Get all input information for this molecule
        box_dims, cg_pos, cg_onehot, aa_pos_xyz, aa_pos_bat, aa_onehot, all_other, all_other_onehot, bat_objs = create_inputs_for_mol(uni, i, per_mol_onehot_aa, per_mol_onehot_cg, internal_onehot_aa, internal_onehot_cg, ref_cg_pos, rng=rng)

        # Package into a TF data format for each CG bead to decode
        # Note that SC beads on different residues can be combined for training and "other" coordinates
        # (not in this molecule) can be re-used for every training set
        # Overall, will then have 5 training sets saved here

        # Need CG and AA positions for each bead in molecule grouped so represent inputs for that bead
        # (means don't include CG bead or atom positions for that bead)
        cg_pos = [np.array(p)[:, None, :] for p in cg_pos]
        cg_internal = []
        for j in range(len(cg_pos)):
            cg_internal.append(np.concatenate(cg_pos[:j] + cg_pos[j+1:], axis=1))

        # For atoms, also don't include atoms in j more than jth bead (not decoded yet)
        aa_pos_xyz = [np.array(p) for p in aa_pos_xyz]
        aa_internal = []
        for j in range(len(aa_pos_xyz)):
            if j == 0:
                aa_internal.append(np.array([]))
            else:
                aa_internal.append(np.concatenate(aa_pos_xyz[:j], axis=1))

        # Loop over and collect internal and other molecule coordinates for each bead to decode
        # Will save same SC beads in each residue as separate datasets - to train using both, just load both
        all_coords = [[] for k in range(len(cg_internal))]
        all_onehot = [[] for k in range(len(cg_internal))]
        # Have to loop over all frames again here - should be faster, though
        for j in range(len(all_other)):
            for k in range(len(cg_internal)):
                if k == 0:
                    all_coords[k].append(np.concatenate([cg_internal[k][j], all_other[j]], axis=0))
                    all_onehot[k].append(np.concatenate([cg_onehot[k][j], all_other_onehot[j]], axis=0))
                else:
                    all_coords[k].append(np.concatenate([cg_internal[k][j], aa_internal[k][j], all_other[j]], axis=0))
                    all_onehot[k].append(np.concatenate([cg_onehot[k][j], aa_onehot[k][j], all_other_onehot[j]], axis=0))
                # Shift all coordinates so CG bead at zero, wrap all_coords around, then shift back
                all_coords[k][j] = wrap_coords(cg_pos[k][j], all_coords[k][j], box_dims[j])
                # Also want to set XYZ targets so relative to CG bead positions
                aa_pos_xyz[k][j] -= cg_pos[k][j]
                # And the translational part of the BAT coordinates for the BB_c bead
                if k == 0:
                    aa_pos_bat[k][j, :3] -= cg_pos[k][j][0]

        save_labels = ['BB_c', 'SC1_c', 'SC2_c', 'SC3_c', 'BB_n', 'SC1_n', 'SC2_n', 'SC3_n'] 

        # Save for XYZ targets 
        for j, label in enumerate(save_labels):
            tf_data_io.save_dataset(*tf_data_io.data_as_tensors(cg_pos[j], all_coords[j], all_onehot[j], np.reshape(aa_pos_xyz[j], (aa_pos_xyz[j].shape[0], -1))),
                                    '%s_XYZ_%i.tfrecord'%(label, i)
                                   )

        # Save for BAT targets
        for j, label in enumerate(save_labels):
            tf_data_io.save_dataset(*tf_data_io.data_as_tensors(cg_pos[j], all_coords[j], all_onehot[j], aa_pos_bat[j]),
                                    '%s_BAT_%i.tfrecord'%(label, i)
                                   )

        # Save BAT objects if first molecule
        if i == 0:
            for j, bat in enumerate(bat_objs):
                with open('%s_bat_object.pkl'%save_labels[j], 'wb') as f:
                    pickle.dump(bat, f)

