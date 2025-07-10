"""Coordinate transformations."""

import numpy as np
import tensorflow as tf

import MDAnalysis as mda
from MDAnalysis.analysis.bat import BAT

import prep_inputs


def bat_cartesian_tf(bat_frame, bat_obj):
    """
    Exactly replicates the Cartesian function already in MDAnalysis.analysis.bat
    
    But it's implemented in tensorflow so that gradients can be computed.
    Do need to provide a bat.BAT object as a reference, though.

    Parameters
    ----------
    bat_frame : NumPy array or tf.Tensor
        The full set of BAT coordinates over a number of frames.
    bat_obj : MDAnalysis BAT analysis object
        The BAT analysis object defining the transformation.

    Returns
    -------
    xyz_coords : tf.Tensor
        The Cartesian coordinates of the residue/sidechain.
    """

    #Want to be able to operate on multiple frames simultaneously
    #(like a batch), so add dimension if just one configuration
    # Actually, just make user do this
    # if len(tf.shape(bat_frame)) == 1:
    #     bat_frame = tf.reshape(bat_frame, (1, -1))
    n_batch = tf.shape(bat_frame)[0]

    # Split the bat vector into more convenient variables
    origin = tf.identity(bat_frame[:, :3])
    (phi, theta, omega) = tf.split(bat_frame[:, 3:6], 3, axis=1)
    (r01, r12, a012) = tf.split(bat_frame[:, 6:9], 3, axis=1)
    n_torsions = (bat_obj._ag.n_atoms - 3)
    bonds = tf.identity(bat_frame[:, 9:n_torsions + 9])
    angles = tf.identity(bat_frame[:, n_torsions + 9:2 * n_torsions + 9])
    torsions = tf.identity(bat_frame[:, 2 * n_torsions + 9:])
    # When appropriate, convert improper to proper torsions
    shift = tf.gather(torsions,
                      tf.tile([bat_obj._primary_torsion_indices], (n_batch, 1)),
                      batch_dims=1)
    unique_primary_torsion_bool = np.zeros(len(bat_obj._primary_torsion_indices), dtype=bool)
    unique_primary_torsion_bool[bat_obj._unique_primary_torsion_indices] = True
    shift = tf.where(unique_primary_torsion_bool, x=tf.zeros_like(shift), y=shift)
    torsions = torsions + shift
    # Wrap torsions to between -np.pi and np.pi
    torsions = ((torsions + np.pi) % (2 * np.pi)) - np.pi

    # Set initial root atom positions based on internal coordinates
    p0 = tf.zeros((n_batch, 3))
    p1 = tf.transpose(tf.scatter_nd([[2]], [tf.reshape(r01, (-1,))], (3, n_batch)))
    p2 = tf.concat([r12 * tf.math.sin(a012),
                    tf.zeros((n_batch, 1)),
                    r01 - r12 * tf.math.cos(a012)], axis=1)

    # Rotate the third atom by the appropriate value
    co = tf.squeeze(tf.math.cos(omega), axis=-1)
    so = tf.squeeze(tf.math.sin(omega), axis=-1)
    # $R_Z(\omega)$
    Romega = tf.transpose(tf.scatter_nd([[0, 0], [0, 1], [1, 0], [1, 1], [2, 2]],
                                        [co, -so, so, co, tf.ones(n_batch)],
                                        (3, 3, n_batch)),
                          perm=(2, 0, 1))
    p2 = tf.squeeze(tf.linalg.matmul(Romega, tf.expand_dims(p2, axis=-1)))
    # Rotate the second two atoms to point in the right direction
    cp = tf.squeeze(tf.math.cos(phi), axis=-1)
    sp = tf.squeeze(tf.math.sin(phi), axis=-1)
    ct = tf.squeeze(tf.math.cos(theta), axis=-1)
    st = tf.squeeze(tf.math.sin(theta), axis=-1)
    # $R_Z(\phi) R_Y(\theta)$
    Re = tf.transpose(tf.scatter_nd([[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2], [2, 0], [2, 2]],
                                    [cp*ct, -sp, cp*st, ct*sp, cp, sp*st, -st, ct],
                                    (3, 3, n_batch)),
                      perm=(2, 0, 1))
    p1 = tf.squeeze(tf.linalg.matmul(Re, tf.expand_dims(p1, axis=-1)), axis=-1)
    p2 = tf.squeeze(tf.linalg.matmul(Re, tf.expand_dims(p2, axis=-1)), axis=-1)
    # Translate the first three atoms by the origin
    p0 += origin
    p1 += origin
    p2 += origin

    #With tf, can't change part of a tensor alone, so create list and put together at end
    XYZ = [p0, p1, p2]
    XYZ_order = [bat_obj._root_XYZ_inds[0], bat_obj._root_XYZ_inds[1], bat_obj._root_XYZ_inds[2]]

    # Place the remaining atoms
    for i in range(len(bat_obj._torsion_XYZ_inds)):
        (a0, a1, a2, a3) = bat_obj._torsion_XYZ_inds[i]
        this_r01 = bonds[:, i:i+1]
        this_angle = angles[:, i:i+1]
        this_torsion = torsions[:, i:i+1]

        this_p1 = XYZ[XYZ_order.index(a1)]
        this_p3 = XYZ[XYZ_order.index(a3)]
        this_p2 = XYZ[XYZ_order.index(a2)]

        sn_ang = tf.math.sin(this_angle)
        cs_ang = tf.math.cos(this_angle)
        sn_tor = tf.math.sin(this_torsion)
        cs_tor = tf.math.cos(this_torsion)

        v21 = this_p1 - this_p2
        v21 = tf.math.divide_no_nan(v21, tf.math.sqrt(tf.reduce_sum(v21 * v21, axis=-1, keepdims=True)))
        v32 = this_p2 - this_p3
        v32 = tf.math.divide_no_nan(v32, tf.math.sqrt(tf.reduce_sum(v32 * v32, axis=-1, keepdims=True)))

        vp = tf.linalg.cross(v32, v21)
        cs = tf.reduce_sum(v21 * v32, axis=-1, keepdims=True)
        cs_sq = tf.math.minimum(cs * cs, 1.0) # Need so don't end up with negative in sqrt due to precision

        # sn = tf.math.maximum(tf.math.sqrt(1.0 - cs_sq), 0.0000000001)
        # vp = vp / sn
        sn = tf.math.sqrt(1.0 - cs_sq)
        vp = tf.math.divide_no_nan(vp, sn)
        vu = tf.linalg.cross(vp, v21)

        this_coord = this_p1 + this_r01*(vu*sn_ang*cs_tor + vp*sn_ang*sn_tor - v21*cs_ang)
        XYZ.append(this_coord)
        XYZ_order.append(a0)
    XYZ = tf.dynamic_stitch(XYZ_order, XYZ)
    XYZ = tf.transpose(XYZ, perm=(1, 0, 2))
    return XYZ


def xyz_from_bat_numpy(bat_coords, bat_obj):
    """
    Loops over many BAT coordinates to convert back to Cartesian.

    Parameters
    ----------
    bat_coords : NumPy array
        The full set of BAT coordinates for a specific residue/sidechain.
    bat_obj : MDAnalysis BAT analysis object
        The BAT analysis object that can convert between BAT and Cartesian.

    Returns
    -------
    xyz_coords : NumPy array
        The Cartesian coordinates of the residue/sidechain.
    """
    xyz_coords = []
    for bc in bat_coords:
        xyz_coords.append(bat_obj.Cartesian(bc))
    return np.array(xyz_coords)


def fill_in_bat(partial_bat, root_pos):
    """
    Recreates a full set of BAT coordinates from a partial set and the root atom positions.

    Parameters
    ----------
    partial_bat : NumPy array
        The partial set of BAT coordinates, not including the root atom (first 3) coordinates.
    root_pos : NumPy array 
        A N_frames by 3 by 3 array of the positions of the root atoms. For most residues,
        this will be C, CA, and CB, but may be different for something like GLY.

    Returns
    -------
    full_bat : NumPy array
        The full set of BAT coordinates, including information on the CA and CB atom
        locations, which is needed for converting back to XYZ coordinates for all
        atoms in a sidechain.
    """
    if len(np.shape(root_pos)) == 2:
        root_pos = np.expand_dims(root_pos, 0)
        do_squeeze = True
    elif len(np.shape(root_pos)) == 3:
        do_squeeze = False
    else:
        raise ValueError('Positions of root atoms must be N_batchx3x3 or 3x3 (if have no batch dimension).')

    if len(np.shape(partial_bat)) == 1:
        partial_bat = np.expand_dims(partial_bat, 0)

    n_batch = np.shape(root_pos)[0]
    p0 = root_pos[:, 0, :]
    p1 = root_pos[:, 1, :]
    p2 = root_pos[:, 2, :]
    v01 = p1 - p0
    v21 = p1 - p2
    r01 = np.sqrt(np.sum(v01 * v01, axis=-1))
    r12 = np.sqrt(np.sum(v21 * v21, axis=-1))
    a012 = np.acos(np.sum(v01 * v21, axis=-1) / (r01 * r12))
    polar = np.acos(v01[:, 2] / r01)
    azimuthal = np.arctan2(v01[:, 1], v01[:, 0])
    cp = np.cos(azimuthal)
    sp = np.sin(azimuthal)
    ct = np.cos(polar)
    st = np.sin(polar)
    Rz = np.stack([[cp * ct, ct * sp, -st], [-sp, cp, np.zeros(n_batch)], [cp * st, sp * st, ct]])
    Rz = np.transpose(Rz, perm=(2, 0, 1))
    pos2 = np.squeeze(np.linalg.matmul(Rz, np.expand_dims(p2 - p1, -1)), axis=-1)
    omega = np.arctan2(pos2[:, 1], pos2[:, 0])
    full_bat = np.concat([p0, azimuthal[:, None], polar[:, None], omega[:, None],
                          r01[:, None], r12[:, None], a012[:, None], partial_bat], axis=1)
  
    if do_squeeze:
        return np.squeeze(full_bat)
    else:
        return full_bat


def fill_in_bat_tf(partial_bat, root_pos):
    """
    Recreates a full set of BAT coordinates from a partial set and the root atom positions.

    Parameters
    ----------
    partial_bat : NumPy array or tf.Tensor
        The partial set of BAT coordinates, not including the root atom (first 3) coordinates.
    root_pos : NumPy array or tf.Tensor
        A N_frames by 3 by 3 array of the positions of the root atoms. For most residues,
        this will be C, CA, and CB, but may be different for something like GLY.

    Returns
    -------
    full_bat : tf.Tensor
        The full set of BAT coordinates, including information on the CA and CB atom
        locations, which is needed for converting back to XYZ coordinates for all
        atoms in a sidechain.
    """
    if len(tf.shape(root_pos)) == 2:
        root_pos = tf.expand_dims(root_pos, 0)
        do_squeeze = True
    elif len(tf.shape(root_pos)) == 3:
        do_squeeze = False
    else:
        raise ValueError('Positions of root atoms must be N_batchx3x3 or 3x3 (if have no batch dimension).')

    if len(tf.shape(partial_bat)) == 1:
        partial_bat = tf.expand_dims(partial_bat, 0)

    n_batch = tf.shape(root_pos)[0]
    p0 = root_pos[:, 0, :]
    p1 = root_pos[:, 1, :]
    p2 = root_pos[:, 2, :]
    v01 = p1 - p0
    v21 = p1 - p2
    r01 = tf.sqrt(tf.reduce_sum(v01 * v01, axis=-1))
    r12 = tf.sqrt(tf.reduce_sum(v21 * v21, axis=-1))
    a012 = tf.acos(tf.reduce_sum(v01 * v21, axis=-1) / (r01 * r12))
    polar = tf.acos(v01[:, 2] / r01)
    azimuthal = tf.atan2(v01[:, 1], v01[:, 0])
    cp = tf.cos(azimuthal)
    sp = tf.sin(azimuthal)
    ct = tf.cos(polar)
    st = tf.sin(polar)
    Rz = tf.stack([[cp * ct, ct * sp, -st], [-sp, cp, tf.zeros(n_batch)], [cp * st, sp * st, ct]])
    Rz = tf.transpose(Rz, perm=(2, 0, 1))
    pos2 = tf.squeeze(tf.linalg.matmul(Rz, tf.expand_dims(p2 - p1, -1)), axis=-1)
    omega = tf.atan2(pos2[:, 1], pos2[:, 0])
    full_bat = tf.concat([p0, azimuthal[:, None], polar[:, None], omega[:, None],
                          r01[:, None], r12[:, None], a012[:, None], partial_bat], axis=1)
  
    if do_squeeze:
        return tf.squeeze(full_bat)
    else:
        return full_bat


def get_h_bond_info(bat_obj):
    """
    Extracts information on bonds involving hydrogens from BAT object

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
            template = prep_inputs.forcefield._templates[res_name]
            temp_ind1 = template.getAtomIndexByName(a.name)
            temp_ind2 = template.getAtomIndexByName(a.bonded_atoms[0].name)
            type1 = template.atoms[temp_ind1].type
            type2 = template.atoms[temp_ind2].type
            bset_1 = prep_inputs.forcefield._forces[0].bondsForAtomType[type1]
            bset_2 = prep_inputs.forcefield._forces[0].bondsForAtomType[type2]
            # Should only have ONE bond in intersection of sets
            bond_type_ind = list(bset_1.intersection(bset_2))[0]
            bond_len = prep_inputs.forcefield._forces[0].length[bond_type_ind] * 10.0 # Convert from nm to Angstroms
            h_bond_lengths.append(bond_len)

    return h_inds, non_h_inds, h_bond_lengths


def fill_in_h_bonds(partial_bat, h_inds, non_h_inds, h_bond_lengths):
    """
    Fills in values of bonds involving hydrogens given other BAT coordinates.

    Parameters
    ----------
    partial_bat : NumPy array
        Array of BAT set not including bonds with hydrogens
    h_inds : list
        Indices in complete BAT coordinates where have bonds involving hydrogens
    non_h_inds : list
        Indices of BAT coordinates not involving bonds with hydrogens
    h_bond_lengths : list
        Bond lengths corresponding to bonds involving hydrogens specified in h_inds

    Returns
    -------
    filled_bat : NumPy array
        Array of full BAT coordinates with bonds involving hydrogens filled in
    """
    h_bond_vals = np.tile(np.reshape(h_bond_lengths, (1, -1)), (partial_bat.shape[0], 1))
    filled_bat = np.zeros((partial_bat.shape[0], partial_bat.shape[1] + len(h_inds)), dtype='float32')
    filled_bat[:, h_inds] = h_bond_vals
    filled_bat[:, non_h_inds] = partial_bat
    return filled_bat


def fill_in_h_bonds_tf(partial_bat, h_inds, non_h_inds, h_bond_lengths): 
    """
    Fills in values of bonds involving hydrogens given other BAT coordinates, but uses TensorFlow.

    Parameters
    ----------
    partial_bat : tf.Tensor
        BAT set not including bonds with hydrogens
    h_inds : list
        Indices in complete BAT coordinates where have bonds involving hydrogens
    non_h_inds : list
        Indices of BAT coordinates not involving bonds with hydrogens
    h_bond_lengths : list
        Bond lengths corresponding to bonds involving hydrogens specified in h_inds

    Returns
    -------
    filled_bat : tf.Tensor
        Tensor of full BAT coordinates with bonds involving hydrogens filled in
    """
    input_shape = tf.shape(partial_bat)
    h_bond_vals = tf.tile(tf.reshape(h_bond_lengths, (1, -1)), (input_shape[0], 1))
    filled_bat = tf.dynamic_stitch([h_inds, non_h_inds],
                                   [tf.transpose(h_bond_vals), tf.transpose(partial_bat)])
    filled_bat = tf.transpose(filled_bat)
    return filled_bat


def wrap_coords_tf(ref, coords, box_dims):
    """
    Wraps coordinates periodically around a reference using box dimensions.
    """
    diffs = coords - ref
    wrapped_diffs = diffs - box_dims * tf.round(diffs / box_dims)
    wrapped_coords = wrapped_diffs + ref
    return wrapped_coords


def align_trajectory(uni, ref_cg_pos, mol_num=0):
    """
    Aligns trajectory around CG positions of reference molecule (mol_num)
    """
    # Get atom groups associated with each CG bead from uni
    mol_cg_ags, bat_ags, other_aa_ag, other_cg_ags = prep_inputs.build_atom_groups(uni, mol_num=mol_num)

    # And just all the atoms as well
    all_ag = uni.select_atoms('all')

    # Obtain full trajectory in memory after aligning to reference CG structure
    new_traj = []
    for i, frame in enumerate(uni.trajectory):
        this_cg_pos = np.array([a.center_of_mass() for a in mol_cg_ags])
        align_shift, align_rot = prep_inputs.align_to_ref(this_cg_pos, ref_cg_pos)
        # Shift so molecule of interest is at the center of the periodic box
        bbox_center = 0.5*all_ag.dimensions[:3]
        all_ag.translate(align_shift + bbox_center)
        # Wrap all molecules into the periodic box (really atoms, ignore keeping molecules whole)
        all_ag.wrap(compound='atoms')
        # Shift so molecule of interest is at the origin
        all_ag.translate(-bbox_center)
        # Rotate to align with the reference
        all_ag.rotate(align_rot)
        new_traj.append(all_ag.positions)

    new_traj = np.array(new_traj)

    return new_traj


def insert_prediction_into_traj(uni, bead_ind, bead_pred, coord_system, ref_cg_pos, pdb, mol_num=0):
    """
    Inserts predictions for a specific bead in a specific molecule into
    a new trajectory that is output. Operates on a specific molecule,
    so mol_num should match whatever molecule was also used for preparing
    inputs to the model. bead_ind is the index of the CG bead backmapped
    in this molecule, where order is
    [BB_n, SC1_n, SC2_n, SC3_n, BB_c, SC1_c, SC2_c, SC3_c]
    So for SC1_n, would input 1 for bead_ind.
    coord_system should be "XYZ" or "BAT"
    """
    # Check input for coord_system
    if coord_system not in ['XYZ', 'BAT']:
        raise ValueError("coord_system can only be 'XYZ' or 'BAT', but received %s"%coord_system)

    # Get atom groups associated with each CG bead from uni
    mol_cg_ags, bat_ags, other_aa_ag, other_cg_ags = prep_inputs.build_atom_groups(uni, mol_num=mol_num)

    
    # Get all-atom positions into memory along with CG positions of molecule of interest
    all_ag = uni.select_atoms('all')
    aa_traj = []
    cg_traj = []
    for frame in enumerate(uni.trajectory):
        aa_traj.append(all_ag.positions)

        cg_pos = []
        for j in range(len(mol_cg_ags)):
            # Obtain CG positions for molecule of interest
            cg_pos.append(mol_cg_ags[j].center_of_mass())
        cg_traj.append(np.array(cg_pos))

    aa_traj = np.array(aa_traj)
    cg_traj = np.array(cg_traj)

     
    # If XYZ coordinates, already have positions to insert
    # Just need to reshape
    if coord_system == 'XYZ':
        xyz_pred = np.reshape(bead_pred, (bead_pred.shape[0], -1, 3))
        aa_traj[:, mol_cg_ags[bead_ind].indices, :] = xyz_pred
    

    # If BAT coordinates, need to convert to XYZ
    if coord_system == 'BAT':

        # Create the BAT object we need for this bead and run it to get all root dofs for all frames
        this_struc = bat_ags[bead_ind].atoms.convert_to('PARMED')
        this_uni = mda.Universe(this_struc, aa_traj[:, bat_ags[bead_ind].indices, :])
        this_ag = this_uni.select_atoms('all')
        this_init = this_ag.select_atoms('name %s'%prep_inputs.init_atom_names[bead_ind], sorted=False).atoms[0]
        bat_obj = BAT(this_ag, initial_atom=this_init)
        bat_obj.run()
    
        # Get info on bonds involving hydrogens in BAT coordinates
        h_inds, non_h_inds, h_bond_lengths = get_h_bond_info(bat_obj)

        # Treat differently if bead_ind is 0 (BB_n)
        if bead_ind == 0:

            # Fill in hydrogen positions
            h_filled_bat = fill_in_h_bonds(bead_pred[:, 9:], h_inds, non_h_inds, h_bond_lengths)
            bead_pred[:, :3] += cg_traj[:, bead_ind, :]
            full_bat = np.hstack([bead_pred[:, :9], h_filled_bat])

        else:
            # Fill in hydrogen positions
            h_filled_bat = fill_in_h_bonds(bead_pred, h_inds, non_h_inds, h_bond_lengths)
            # Add root dofs to BAT
            full_bat = np.hstack([bat_obj.results.bat[:, :9], h_filled_bat])

        # Obtain XYZ from BAT
        xyz_pred = xyz_from_bat_numpy(full_bat, bat_obj)
 
        # Insert predictions
        aa_traj[:, bat_ags[bead_ind].indices, :] = xyz_pred

    uni_pred = mda.Universe(pdb.topology, aa_traj)
    mol_cg_ags_pred, *_ = prep_inputs.build_atom_groups(uni_pred, mol_num=mol_num)
    cg_traj_pred = []
    for frame in enumerate(uni_pred.trajectory):

        cg_pos_pred = []
        for j in range(len(mol_cg_ags_pred)):
            # Obtain CG positions for molecule of interest
            cg_pos_pred.append(mol_cg_ags_pred[j].center_of_mass())
        cg_traj_pred.append(np.array(cg_pos_pred))

    cg_traj_pred = np.array(cg_traj_pred)


    # Return raw coordinates of new trajectory with predictions inserted
    return aa_traj, cg_traj_pred


def data_xyz_to_bat(xyz_coords, bat_ag, xyz_atom_names, bat_obj, prev_xyz_coords=None, prev_xyz_atom_names=None):
    # Need current xyz coordinates
    # Need current atom group for bat atoms (to convert to PARMED structure)
    # And xyz_atom_names to match order of of xyz_coords to right order for bat_ag
    # Need current BAT object for information before creating new BAT object for these coordinates
    # Also need atom group for previous xyz coordinates so can pull out root atoms from prev_xyz_coords and add to xyz_coords
    # Need to make prev_xyz_coord optional for BB_c to work (and prev_xyz_atom_names as well)
    # Note that prev_xyz_coords and prev_xyz_atom_names may include atoms from multiple CG beads
    # (that is the case for SC2, for example, where need CA from BB_c and CB from SC1, etc.)
    # In that case, concatenate previous xyz coordinates and atom names together
    
    # Reshape XYZ coordinates so N_batch x N_atoms x 3
    xyz_coords = np.reshape(xyz_coords, (xyz_coords.shape[0], -1, 3))

    # And atom order for BAT coordinates
    bat_atom_names = [a.name for a in bat_ag.atoms]

    # Get root atom coordinates if needed - BB_n already in BAT atom group and xyz_coords
    if (prev_xyz_coords is not None) and (prev_xyz_atom_names is not None):

        # Need previous atom names to locate root indices
        root_inds = [prev_xyz_atom_names.index(n) for n in root_names]

        # Obtain and reshape root coordinates and add to front of xyz_coords
        root_xyz = prev_xyz_coords[:, root_inds, :]
        root_xyz = np.reshape(root_xyz, (root_xyz.shape[0], -1, 3))
        xyz_coords = np.concatenate([root_xyz, xyz_coords], axis=1)

        # Get root atom names and add to xyz_atom_names
        root_names = [a.name for a in bat_obj._root.atoms]
        xyz_atom_names = root_names + xyz_atom_names
    
    # Now match up order of xyz_coords (in xyz_atom_names) to order in bat_ag
    bat_inds = [xyz_atom_names.index(n) for n in bat_atom_names]

    # And pull correct order of XYZ coordinates
    xyz_coords = xyz_coords[:, bat_inds, :]

    # Create a BAT object containing the XYZ coordinates to transform to BAT
    this_struc = bat_ag.atoms.convert_to('PARMED')
    this_uni = mda.Universe(this_struc, xyz_coords)
    this_ag = this_uni.select_atoms('all')
    this_init = this_ag.select_atoms('name %s'%bat_obj._root.atoms[0].name, sorted=False).atoms[0]
    new_bat_obj = BAT(this_ag, initial_atom=this_init)
    new_bat_obj.run()

    # Remove bonds involving hydrogen
    h_inds, non_h_inds, hb_lengths = prep_inputs.get_hbond_info(new_bat_obj)
    out_bat = new_bat_object.results.bat[:, 9:][:, non_h_inds]

    # Add root DOFs back in if BB_n (prev_xyz_coords not provided) 
    if (prev_xyz_coords is not None) and (prev_xyz_atom_names is not None):
        out_bat = np.hstack([new_bat_object.results.bat[:, :9], out_bat])

    return out_bat

