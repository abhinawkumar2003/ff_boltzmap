import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import pickle
import numpy as np
from scipy.spatial.transform import Rotation
import tensorflow as tf
import vaemolsim

from openmm import app as mmapp
import MDAnalysis as mda

import train_and_analyze
import prep_inputs
import coord_transforms


def load_model(bead_str, coord_system, use_normalizing_flow, model_kwargs, model_dir):
    build_data = (tf.zeros((1, 3), dtype=tf.float32),
                  tf.ones((1, 1, 3), dtype=tf.float32),
                  tf.reshape(tf.cast(tf.range(38) < 1, tf.float32), (1, 1, -1)),
                 )

    model_str = '%s_%s'%(bead_str, coord_system)
    model = train_and_analyze.build_model(train_and_analyze.bead_dists[model_str],
                                         train_and_analyze.bead_flow_domains[model_str],
                                         model_str,
                                         train_and_analyze.bead_embed[model_str],
                                         use_normalizing_flow,
                                         informed_latent=train_and_analyze.bead_informed[model_str],
                                         masses=train_and_analyze.bead_atom_masses[model_str],
                                         **model_kwargs,
                                        )
    model.compile(tf.keras.optimizers.Adam(),
                 loss=vaemolsim.losses.LogProbLoss(),
                )
    _ = model(build_data)
    model.load_weights('%s/%s_decoder/%s_weights.ckpt'%(model_dir, model_str, model_str)).expect_partial()
    return model


def get_bat_to_xyz_order(bat_obj, xyz_atom_group_names, resid):
    """
    Given a MDAnalysis BAT object and a list of names in the XYZ atom group, identifies how Cartesian coordinates output
    by the BAT object can be converted to the atom order expected in an atom group for the corresponding
    CG bead.
    Need resid to break duplicate atom names (like with BB_c).
    """
    bat_names_resids = [(a.name, a.resid) for a in bat_obj._ag.atoms]
    convert_indices = [bat_names_resids.index((n, resid)) for n in xyz_atom_group_names]
    return convert_indices


def get_root_indices(bat_obj, prev_xyz_atom_group_names, prev_xyz_atom_group_duplicate):
    """
    Given a BAT object and a names of atoms in a previously decoded XYZ atom group, find indices of root atoms.
    Also need duplicate ids associated with each atom in the previous atom groups to break duplicates.
    """
    root_names = [a.name for a in bat_obj._root.atoms]
    root_inds = []
    for i, n in enumerate(root_names):
        this_inds = [j for j, a in enumerate(prev_xyz_atom_group_names) if a == n]
        root_inds.append(this_inds[prev_xyz_atom_group_duplicate[i]])
    return root_inds


class MolBackmapping(tf.Module):
    """
    Combines CG bead backmapping models in specific sequence for backmapping a whole molecule.
    """

    def __init__(self, internal_onehot_aa, internal_onehot_cg, use_normalizing_flow, box_dims, bat_objs=None, mol_cg_atom_names=None, model_kwargs={}, model_dir='./'):
        """
        Initializes full, sequential backmapping model for an FF molecule.
        """
        
        # Store one-hot encoding information required
        self.internal_onehot_aa = internal_onehot_aa
        self.internal_onehot_cg = internal_onehot_cg

        # Store box dimensions
        self.box_dims = tf.cast(box_dims, tf.float32)

        # Check if this is XYZ or BAT backmapping
        if bat_objs is not None:

            # Ensure also provided this molecules CG atom group atom names
            if mol_cg_atom_names is None:
                raise ValueError('If providing list of BAT objects in bat_objs, must also provide list of CG bead atom groups in mol_cg_atom_names.')

            self.coord_system = 'BAT'
            self.is_bat = True
            self.bat_obj_list = bat_objs

            # Figure out how to map indices of XYZ coordinates in BAT atom group to indices in CG atom group
            # As go, also get information on bonds involving hydrogens
            self.bat_to_xyz_inds = []
            self.h_bond_info = []
            for i in range(len(bat_objs)):
                # Will have duplicate atom names when working with BB_c, so need to specify which resid to select
                if i < 4:
                    this_resid = 1
                else:
                    this_resid = 2
                self.bat_to_xyz_inds.append(get_bat_to_xyz_order(bat_objs[i], mol_cg_atom_names[i], this_resid))
                self.h_bond_info.append(prep_inputs.get_h_bond_info(bat_objs[i]))

            # Also need to find root atom indices from a previous decoded bead (if not BB_n)
            # Know mapping of which previous CG indices needed for current
            self.prev_cg_inds = [[None], [0], [1], [1, 2], [0], [0, 4], [5], [5, 6]]
            # And need indices to break duplicates to select correct atoms if duplicate names exist across CG atom groups
            self.prev_cg_duplicates = [[None], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 1, 1], [0, 0, 0], [0, 0, 0]]
            self.prev_root_inds = [[], ]
            for i in range(1, len(bat_objs)):
                this_prev_names = [n for ind in self.prev_cg_inds[i] for n in mol_cg_atom_names[ind]]
                self.prev_root_inds.append(get_root_indices(bat_objs[i], this_prev_names, self.prev_cg_duplicates[i]))

        else:
            self.coord_system = 'XYZ'
            self.is_bat = False
            self.bat_obj_list = None
            self.bat_to_xyz_inds = None
            self.h_bond_info = None
            self.prev_cg_inds = None
            self.prev_cg_duplicates = None
            self.prev_root_inds = None

        # Load models necessary for backmapping
        # Data to build will be same for all models (since one-hot encoding same)
        # Should be able to automate this process for list of models
        # Or provide tool to first compile and build models for specific cases
        # then generic "sequential model" for performing backmappings sequentially
        # At some point, even automated for any molecule with trained CG beads
        BB_n = load_model('BB_n', self.coord_system, use_normalizing_flow, model_kwargs, model_dir)
        SC1_n = load_model('SC1_n', self.coord_system, use_normalizing_flow, model_kwargs, model_dir)
        SC2 = load_model('SC2', self.coord_system, use_normalizing_flow, model_kwargs, model_dir)
        SC3 = load_model('SC3', self.coord_system, use_normalizing_flow, model_kwargs, model_dir)
        BB_c = load_model('BB_c', self.coord_system, use_normalizing_flow, model_kwargs, model_dir)
        SC1_c = load_model('SC1_c', self.coord_system, use_normalizing_flow, model_kwargs, model_dir)

        # Need to create list specifying order of sequence for backmapping
        self.model_sequence = [BB_n, SC1_n, SC2, SC3, BB_c, SC1_c, SC2, SC3]

    @tf.function(input_signature=(tf.TensorSpec(shape=[None, 8, 3], dtype=tf.float32),
                                  tf.TensorSpec(shape=[None, None, 3], dtype=tf.float32),
                                  tf.TensorSpec(shape=[None, None, 38], dtype=tf.float32),
                                 )
                )
    def __call__(self, cg_config, other_coords, other_onehot):
        """
        Requires 3 inputs: CG configuration of molecule, coordinates of other molecules,
        and one-hot encodings of other molecules.
        """
        
        # Prepare inputs
        # Check shape of configuration
        cg_config = tf.ensure_shape(cg_config, [None, 8, 3])
        batch_shape = tf.shape(cg_config)[0]

        # Need to keep track of decoded atoms and decoded probabilities
        decoded_coords = tf.TensorArray(tf.float32, size=0, dynamic_size=True,
                                        clear_after_read=False, infer_shape=False)
        decoded_log_probs = tf.TensorArray(tf.float32, size=(8),
                                       clear_after_read=False, infer_shape=True)

        # Loop over CG beads and decode
        for i, bead in enumerate(self.model_sequence):
            
            # Prepare internal CG configuration, leaving out current CG bead
            cg_include_inds = tf.concat([tf.range(0, i, dtype=tf.int32), tf.range(i+1, 8, dtype=tf.int32)], axis=0)
            this_cg_config = tf.gather(cg_config, cg_include_inds, axis=1)

            # And prepare internal CG one-hot
            this_cg_onehot = tf.tile(tf.expand_dims(tf.cast(self.internal_onehot_cg[i], tf.float32), axis=0), [batch_shape, 1, 1])

            # Add coordinates and one-hot encodings decoded up to this point to CG configuration
            if tf.not_equal(decoded_coords.size(), 0):
                # Grab coordinates decoded up to this point
                current_decoded = tf.transpose(decoded_coords.concat(), perm=[1, 0, 2])
            else:
                current_decoded = tf.zeros([batch_shape, 0, 3])

            #Get all-atom one-hot encoding for previously backmapped atoms in this molecule
            this_aa_onehot = tf.tile(tf.expand_dims(tf.cast(self.internal_onehot_aa[i], tf.float32), axis=0), [batch_shape, 1, 1])

            # Stitch together
            this_config = tf.concat([this_cg_config, current_decoded, other_coords], axis=1)
            this_one_hot = tf.concat([this_cg_onehot, this_aa_onehot, other_onehot], axis=1)

            # Grab reference CG location to decode
            this_ref = tf.gather(cg_config, [i,], axis=1)

            # Wrap coordinates around bead to backmap
            this_config = coord_transforms.wrap_coords_tf(this_ref, this_config, self.box_dims)

            # Collect input
            this_input = (this_ref, this_config, this_one_hot)
        
            # Apply decoding model
            dist = bead(this_input)
            sample = dist.sample()
            prob = dist.log_prob(sample)

            # If BAT, convert back to XYZ
            if self.is_bat:
                
                # Fill bonds involving hydrogens and root positions differently if BB_c (first CG to backmap)
                if i != 0:

                    # Fill in bonds involving hydrogens
                    bat_with_h_sample = coord_transforms.fill_in_h_bonds_tf(sample, *self.h_bond_info[i])

                    # Fill in root positions
                    this_prev = tf.concat([decoded_coords.read(k) for k in self.prev_cg_inds[i]], axis=0)
                    this_root_pos = tf.gather(tf.transpose(this_prev, perm=[1, 0, 2]),
                                              self.prev_root_inds[i],
                                              axis=1,
                                             )
                    full_bat_sample = coord_transforms.fill_in_bat_tf(bat_with_h_sample, this_root_pos)

                    # Augment log-probability for transformation from BAT to XYZ coordinates
                    n_bonds = len(self.bat_obj_list[i]._torsions)
                    #det_jac_bat_to_xyz = (full_bat_sample[:, 9:(9+n_bonds)]**2) * tf.sin(full_bat_sample[:, (9+n_bonds):(9+2*n_bonds)])
                    #det_jac_bat_to_xyz = tf.reduce_sum(tf.math.log(det_jac_bat_to_xyz), axis=1)
                    
                    det_jac_bat_to_xyz = (full_bat_sample[:, 9:(9+n_bonds)]**2) * tf.abs(tf.sin(full_bat_sample[:, (9+n_bonds):(9+2*n_bonds)]))
                    det_jac_bat_to_xyz = tf.reduce_sum(tf.math.log(tf.maximum(det_jac_bat_to_xyz, 1e-30)), axis=1)

                    prob = prob - det_jac_bat_to_xyz

                else:

                    # Fill in bonds involving hydrogens into non-root portion of BAT coordinates
                    bat_with_h_sample = coord_transforms.fill_in_h_bonds_tf(sample[:, 9:], *self.h_bond_info[i])

                    # Add CG bead location to translational portion of root DOFs
                    bat_trans_root_sample = sample[:, :3] + this_ref[:, 0, :]

                    # Just re-attach predicted root degree of freedom portion
                    full_bat_sample = tf.concat([bat_trans_root_sample, sample[:, 3:9], bat_with_h_sample], axis=1)

                    # Augment log-probability for transformation from BAT to XYZ coordinates
                    # Different if root included since also need external DOF bond length and angle, and for third root atom
                    n_bonds = len(self.bat_obj_list[i]._torsions)
                    #det_jac_bat_to_xyz = (full_bat_sample[:, 9:(9+n_bonds)]**2) * tf.sin(full_bat_sample[:, (9+n_bonds):(9+2*n_bonds)])
                    #det_jac_bat_to_xyz = tf.reduce_sum(tf.math.log(det_jac_bat_to_xyz), axis=1)
                    #det_jac_bat_to_xyz += tf.math.log((full_bat_sample[:, 6]**2) * tf.sin(full_bat_sample[:, 4]))
                    #det_jac_bat_to_xyz += tf.math.log((full_bat_sample[:, 7]**2) * tf.sin(full_bat_sample[:, 8]))


                    det_jac_bat_to_xyz = (full_bat_sample[:, 9:(9+n_bonds)]**2) * tf.abs(tf.sin(full_bat_sample[:, (9+n_bonds):(9+2*n_bonds)]))
                    det_jac_bat_to_xyz = tf.reduce_sum(tf.math.log(tf.maximum(det_jac_bat_to_xyz, 1e-30)), axis=1)
                    det_jac_bat_to_xyz += tf.math.log(tf.maximum((full_bat_sample[:, 6]**2) * tf.abs(tf.sin(full_bat_sample[:, 4])), 1e-30))
                    det_jac_bat_to_xyz += tf.math.log(tf.maximum((full_bat_sample[:, 7]**2) * tf.abs(tf.sin(full_bat_sample[:, 8])), 1e-30))
                    prob = prob - det_jac_bat_to_xyz

                # Go from BAT to XYZ
                xyz_sample_from_bat = coord_transforms.bat_cartesian_tf(full_bat_sample, self.bat_obj_list[i])

                # Re-order these XYZ coordinates to match XYZ atom group for CG bead
                xyz_sample = tf.gather(xyz_sample_from_bat, self.bat_to_xyz_inds[i], axis=1)

            else:
                
                # Only reshape so (N_batch, N_atoms, 3)
                xyz_sample = tf.reshape(sample, [batch_shape, -1, 3])

                # For XYZ backmappings, add CG bead location
                xyz_sample += this_ref

            # Add to decoded information
            decoded_log_probs = decoded_log_probs.write(i, prob)
            decoded_coords = decoded_coords.write(i, tf.transpose(xyz_sample, perm=[1, 0, 2]))

        # Clean up configuration for this molecule
        decoded_configs = tf.transpose(decoded_coords.concat(), perm=[1, 0, 2])

        # Sum over log probabilities (for each decoding model)
        decoded_log_probs = tf.math.reduce_sum(decoded_log_probs.stack(), axis=0)

        return decoded_configs, decoded_log_probs

def backmap_from_cg_coords(
    aa_ref_pdb,
    cg_coords,
    coord_system,
    use_normalizing_flow,
    model_dir="./",
    bat_obj_dir="./",
    box_dims=None,
    _cache=None,
):
    """
    Backmap directly from CG coordinates (N_frames, N_mols, 8, 3) without AA trajectory input.

    Parameters
    ----------
    aa_ref_pdb : str
        Reference AA PDB used for topology, naming, one-hot types, and output atom ordering.
    cg_coords : np.ndarray
        CG coordinates shaped (N_frames, N_mols, 8, 3).
    coord_system : str
        'XYZ' or 'BAT'
    use_normalizing_flow : bool
        True/False
    model_dir : str
        Directory containing trained model weights.
    bat_obj_dir : str
        Directory containing pickled BAT objects (only needed for coord_system='BAT').
    box_dims : array-like or None
        If None, disables effective wrapping by using a huge box.

    Returns
    -------
    decoded_aa_coords : np.ndarray
        Shape (N_frames, N_atoms_total, 3)
    decoded_log_probs : np.ndarray
        Shape (N_frames,)
    """
    import numpy as np
    import tensorflow as tf
    import MDAnalysis as mda
    from openmm import app as mmapp

    # --- sanity checks ---
    cg_coords = np.asarray(cg_coords, dtype=np.float32)
    if cg_coords.ndim != 4 or cg_coords.shape[2:] != (8, 3):
        raise ValueError(f"cg_coords must have shape (N_frames, N_mols, 8, 3). Got: {cg_coords.shape}")

    # --- cache fast-path: reuse models + topology from first call ---
    if _cache is not None and 'mol_backmapping' in _cache:
        decoded_aa_coords, decoded_log_probs = backmap_mols(
            _cache['mol_backmapping'],
            cg_coords,
            _cache['per_mol_onehot_aa'],
            _cache['per_mol_onehot_cg'],
        )
        decoded_aa_coords = np.reshape(decoded_aa_coords, (decoded_aa_coords.shape[0], -1, 3))
        decoded_aa_coords = decoded_aa_coords[:, _cache['aa_indices'], :]
        return decoded_aa_coords, decoded_log_probs

    # Reference AA structure defines topology + naming
    mm_pdb = mmapp.PDBFile(aa_ref_pdb)
    mm_pdb = prep_inputs.modify_pdb_naming(mm_pdb)

    # Build a reference Universe from the AA PDB positions (needed for atom-group name lists + reordering)
    # NOTE: MDAnalysis positions are in Angstrom; OpenMM here is in nm. It’s OK since we only use topology/indices.
    # Build a reference Universe (only for topology/indices)
    # Convert OpenMM Quantity Vec3 positions -> float array in nanometers
    
    # Build a reference Universe (only for topology/indices)
    # Robust conversion: works whether positions are Quantity or plain floats
    try:
        from openmm import unit
    except Exception:
        unit = None  # if no unit module, treat as unitless floats

    ref_xyz = np.zeros((len(mm_pdb.positions), 3), dtype=np.float32)

    def _to_float_ang(x):
        # Quantity case (OpenMM with units)
        if hasattr(x, "value_in_unit") and unit is not None:
            return float(x.value_in_unit(unit.angstrom))
        # Plain float case
        return float(x)

    for i, pos in enumerate(mm_pdb.positions):
        # pos may be Vec3 with x/y/z as Quantity OR float
        ref_xyz[i, 0] = _to_float_ang(pos[0] if hasattr(pos, "__getitem__") else pos.x)
        ref_xyz[i, 1] = _to_float_ang(pos[1] if hasattr(pos, "__getitem__") else pos.y)
        ref_xyz[i, 2] = _to_float_ang(pos[2] if hasattr(pos, "__getitem__") else pos.z)

    uni_ref = mda.Universe(mm_pdb.topology, ref_xyz)

    # One-hot setup (same logic as backmap_traj)
    n_cg_types = 10
    _, unique_a_types, atom_type_dict = prep_inputs.get_unique_atom_types(mm_pdb)
    tot_types = n_cg_types + 2 * len(unique_a_types)

    aa_atom_names = prep_inputs.get_atom_names_per_cg(uni_ref)
    per_mol_onehot_aa = build_aa_onehot(aa_atom_names, unique_a_types, atom_type_dict, n_cg_types, tot_types)
    per_mol_onehot_cg = prep_inputs.build_per_mol_cg_onehot(tot_types)

    internal_onehot_aa = prep_inputs.build_internal_aa_onehot(
        aa_atom_names, unique_a_types, atom_type_dict, n_cg_types, tot_types
    )
    internal_onehot_cg = prep_inputs.build_internal_cg_onehot(tot_types)
    internal_onehot_aa[0] = internal_onehot_aa[1]  # keep your tracing workaround

    # BAT objects if needed
    if coord_system == "XYZ":
        bat_objs = None
    elif coord_system == "BAT":
        bat_objs = load_bat_objs(bat_obj_dir)
    else:
        raise ValueError("coord_system must be 'XYZ' or 'BAT'")

    # Box dims (if None, effectively disable PBC wrapping)
    if box_dims is None:
        box_dims = np.array([1e9, 1e9, 1e9], dtype=np.float32)

    # Create the sequential single-molecule backmapping module
    mol_backmapping = MolBackmapping(
        [tf.cast(onehot, tf.float32) for onehot in internal_onehot_aa],
        [tf.cast(onehot, tf.float32) for onehot in internal_onehot_cg],
        use_normalizing_flow,
        tf.cast(box_dims, tf.float32),
        bat_objs=bat_objs,
        mol_cg_atom_names=aa_atom_names,
        model_dir=model_dir,
    )

    # Perform backmapping for all molecules present in cg_coords
    decoded_aa_coords, decoded_log_probs = backmap_mols(
        mol_backmapping,
        cg_coords,
        per_mol_onehot_aa,
        per_mol_onehot_cg,
        mol_ids=None,
        aa_coords=None,
        aa_onehot=None,
    )

    # Reorder decoded AA coords to match AA topology atom ordering (same as backmap_traj)
    bb_sel_str = "name " + " or name ".join(prep_inputs.bb_atom_names)
    sc1_sel_str = "name " + " or name ".join(prep_inputs.sc1_atom_names)
    sc2_sel_str = "name " + " or name ".join(prep_inputs.sc2_atom_names)
    sc3_sel_str = "name " + " or name ".join(prep_inputs.sc3_atom_names)

    rev_aa_indices = []
    for seg_i in range(len(uni_ref.segments)):
        mol_aa_ag = uni_ref.select_atoms(f"segid {seg_i}")
        for r in range(len(mol_aa_ag.residues)):
            rev_aa_indices.append(mol_aa_ag.residues[r].atoms.select_atoms(bb_sel_str).indices)
            rev_aa_indices.append(mol_aa_ag.residues[r].atoms.select_atoms(sc1_sel_str).indices)
            rev_aa_indices.append(mol_aa_ag.residues[r].atoms.select_atoms(sc2_sel_str).indices)
            rev_aa_indices.append(mol_aa_ag.residues[r].atoms.select_atoms(sc3_sel_str).indices)

    rev_aa_indices = np.concatenate(rev_aa_indices, axis=0)
    aa_indices = np.argsort(rev_aa_indices)

    decoded_aa_coords = np.reshape(decoded_aa_coords, (decoded_aa_coords.shape[0], -1, 3))
    decoded_aa_coords = decoded_aa_coords[:, aa_indices, :]

    # Save to cache for reuse across chunks
    if _cache is not None:
        _cache['mol_backmapping'] = mol_backmapping
        _cache['per_mol_onehot_aa'] = per_mol_onehot_aa
        _cache['per_mol_onehot_cg'] = per_mol_onehot_cg
        _cache['aa_indices'] = aa_indices

    return decoded_aa_coords, decoded_log_probs


def build_aa_onehot(aa_atom_names, unique_a_types, atom_type_dict, n_cg_types, tot_types):
    """
    Need unique version of this to get atom order correct when backmapping
    """
    base_onehot = []
    for name_list in aa_atom_names:
        this_types = [atom_type_dict[n] for n in name_list]
        this_onehot = np.zeros((len(this_types), tot_types))
        for i, t in enumerate(this_types):
            this_onehot[i, (n_cg_types + len(unique_a_types)):] = np.array(unique_a_types == t, dtype='float32')
        base_onehot.append(this_onehot)
    return np.vstack(base_onehot)


def align_and_transform(cg_pos, ref_cg_pos, box_dims, other_pos):
    """
    Given a CG configuration, aligns to a reference, then transforms all other coordinates around this

    Also returns lists of translations and scipy rotation objects for each frame
    """
    # Align this CG molecule to reference CG configuration for all frames and shift all coordinates around this
    new_cg_pos = np.zeros_like(cg_pos)
    new_other_pos = np.zeros_like(other_pos)
    all_shifts = []
    all_rots = []
    for i in range(cg_pos.shape[0]):

        align_shift = -np.average(cg_pos[i, ...], axis=0)
        align_rot, _ = Rotation.align_vectors(ref_cg_pos, cg_pos[i, ...] + align_shift)
        all_shifts.append(align_shift)
        all_rots.append(align_rot)

        bbox_center = 0.5*box_dims[:3]
        new_cg_pos[i, ...] = cg_pos[i, ...] + (align_shift + bbox_center)
        new_other_pos[i, ...] = other_pos[i, ...] + (align_shift + bbox_center)
        new_cg_pos[i, ...] = mda.lib.distances.apply_PBC(new_cg_pos[i, ...], box_dims)
        new_other_pos[i, ...] = mda.lib.distances.apply_PBC(new_other_pos[i, ...], box_dims)
        new_cg_pos[i, ...] -= bbox_center
        new_other_pos[i, ...] -= bbox_center
        new_cg_pos[i, ...] = align_rot.apply(new_cg_pos[i, ...])
        new_other_pos[i, ...] = align_rot.apply(new_other_pos[i, ...])

    return new_cg_pos, new_other_pos, all_shifts, all_rots


def backmap_mols(mol_backmapping, cg_coords, per_mol_onehot_aa, per_mol_onehot_cg, mol_ids=None, aa_coords=None, aa_onehot=None):
    """
    Provided with a molecular backmapping class, a CG trajectory in the shape (N_frames, N_molecules, 8, 3),
    reference CG configuration, box dimensions,
    single molecule one-hot encoding for all-atom coordinates, single molecule one-hot for CG coordinates,
    optional molecule indices, optional all-atom coordinates, and optional all-atom one-hot encodings, backmaps
    all molecules (or those in molecule indices) from CG coordinates to all-atom. 
    """
    # Ensure number of frames matches between CG coordinates and all-atom coordinates
    n_frames = cg_coords.shape[0]
    if aa_coords is None:
        aa_coords = np.zeros((n_frames, 0, 3))
        aa_onehot = np.zeros((n_frames, 0, 38))
    elif aa_coords.shape[0] != n_frames:
        raise ValueError("Number of frames must match between cg_cords and aa_coords, but have %i and %i"%(n_frames, aa_coords.shape[0]))

    # If no mol_ids specified, use all CG molecules in cg_coords
    if mol_ids is None:
        mol_ids = np.arange(cg_coords.shape[1])
    
    # Can generate all-atom one-hot output before looping
    per_mol_onehot_aa = np.tile(per_mol_onehot_aa[None, ...], (n_frames, 1, 1))

    # Loop over molecules and backmap
    # Must save coordinates, log-probabilities, and helpful to save one-hot encodings as go
    decoded_coords = []
    decoded_log_probs = []
    decoded_onehot = []
    for ind in mol_ids:
        # Collect coordinates
        this_cg = cg_coords[:, ind, :, :]
        this_other_cg = np.concatenate([cg_coords[:, :ind, :, :], cg_coords[:, (ind+1):, :, :]], axis=1)
        #this_other_cg_onehot = np.tile(per_mol_onehot_cg, (this_other_cg.shape[0], this_other_cg.shape[1], 1, 1))
        this_other_cg_onehot = np.tile(per_mol_onehot_cg[None, None, :, :], (n_frames, this_other_cg.shape[1], 1, 1))
        this_other_coords = np.concatenate([np.reshape(this_other_cg, (n_frames, -1, 3)), aa_coords] + decoded_coords, axis=1)
        this_other_onehot = np.concatenate([np.reshape(this_other_cg_onehot, (n_frames, -1, 38)), aa_onehot] + decoded_onehot, axis=1)

        # Perform backmapping
        this_decoded_coords, this_decoded_log_probs = mol_backmapping(tf.cast(this_cg, tf.float32),
                                                                      tf.cast(this_other_coords, tf.float32),
                                                                      tf.cast(this_other_onehot, tf.float32)
                                                                     )

        # Store result
        decoded_coords.append(this_decoded_coords.numpy())
        decoded_log_probs.append(this_decoded_log_probs.numpy())
        decoded_onehot.append(per_mol_onehot_aa)

    # Re-arrange molecule backmapped coordinates so (N_frames, N_molecules, N_aa_atoms, 3)
    decoded_coords = np.transpose(np.array(decoded_coords), axes=(1, 0, 2, 3))

    # Sum over log-probabilites so just one per frame
    decoded_log_probs = np.sum(np.array(decoded_log_probs), axis=0)

    return decoded_coords, decoded_log_probs


def load_bat_objs(bat_obj_dir):
    """
    Loads BAT objects in backmapping order [BB_n, SC1_n, SC2_n, SC3_n, BB_c, SC1_c, SC2_c, SC3_c]
    """
    bead_strs = ['BB_n', 'SC1_n', 'SC2_n', 'SC3_n', 'BB_c', 'SC1_c', 'SC2_c', 'SC3_c']
    bat_objs = []

    for s in bead_strs:
        this_file = '%s/%s_bat_object.pkl'%(bat_obj_dir, s)
        with open(this_file, 'rb') as f:
            this_bat_obj = pickle.load(f)
        bat_objs.append(this_bat_obj)

    return bat_objs


def backmap_traj(aa_ref_pdb, aa_traj_file, coord_system, use_normalizing_flow, model_dir='./', bat_obj_dir='./'):
    """
    Starting with all-atom trajectory, converts to CG trajectory and backmapps all molecules.
    """

    # Use a reference all-atom pdb structure to define atom indices
    # Should have same number of molecules to backmap
    mm_pdb = mmapp.PDBFile(aa_ref_pdb)
    mm_pdb = prep_inputs.modify_pdb_naming(mm_pdb)
    uni = mda.Universe(mm_pdb.topology, aa_traj_file)

    # Get info on one-hot encoding types
    n_cg_types = 10
    a_types, unique_a_types, atom_type_dict = prep_inputs.get_unique_atom_types(mm_pdb)
    tot_types = n_cg_types + 2*len(unique_a_types)

    # Need per-molecule one-hot encodings
    aa_atom_names = prep_inputs.get_atom_names_per_cg(uni)
    per_mol_onehot_aa = build_aa_onehot(aa_atom_names, unique_a_types, atom_type_dict, n_cg_types, tot_types)
    per_mol_onehot_cg = prep_inputs.build_per_mol_cg_onehot(tot_types)

    # Need internal one-hot encodings for a molecule
    # Will add on to external one-hot encodings when decoding each bead decoding
    internal_onehot_aa = prep_inputs.build_internal_aa_onehot(aa_atom_names, unique_a_types, atom_type_dict, n_cg_types, tot_types)
    internal_onehot_cg = prep_inputs.build_internal_cg_onehot(tot_types)

    # First item in list is empty list, which will mess up graph tracing
    # Should not be used, so set to same as second item
    internal_onehot_aa[0] = internal_onehot_aa[1]

    # Obtain all CG coordinates for entire trajectory
    aa_ag = uni.select_atoms('all')
    bb_sel_str = 'name ' + ' or name '.join(prep_inputs.bb_atom_names)
    sc1_sel_str = 'name ' + ' or name '.join(prep_inputs.sc1_atom_names)
    sc2_sel_str = 'name ' + ' or name '.join(prep_inputs.sc2_atom_names)
    sc3_sel_str = 'name ' + ' or name '.join(prep_inputs.sc3_atom_names)
    cg_ags = [uni.select_atoms(bb_sel_str),
              uni.select_atoms(sc1_sel_str),
              uni.select_atoms(sc2_sel_str),
              uni.select_atoms(sc3_sel_str),
             ]
    cg_coords = prep_inputs.map_CG_traj(uni, cg_ags)
    cg_coords = np.reshape(cg_coords, (cg_coords.shape[0], -1, 8, 3))

    # Note that the order will be N-terminal residue CG beads, then C-terminal
    # So flip to make consistent with decoding order - no need if go N- to C-terminal
    # cg_coords = cg_coords[:, :, [4, 5, 6, 7, 0, 1, 2, 3], :]

#    # Also need to flip per-molecule CG one-hot encoding
#    per_mol_onehot_cg = per_mol_onehot_cg[[4, 5, 6, 7, 0, 1, 2, 3], :]
    # Not anymore, since now flip when training as well so matches intention of one-hot encoding

    # Determine if need BAT objects loaded
    if coord_system == 'XYZ':
        bat_objs = None
    elif coord_system == 'BAT':
        bat_objs = load_bat_objs(bat_obj_dir)
    else:
        raise ValueError('Coordinate system should be XYZ or BAT')

    # Create single-molecule backmapping
    mol_backmapping = MolBackmapping([tf.cast(onehot, tf.float32) for onehot in internal_onehot_aa],
                                     [tf.cast(onehot, tf.float32) for onehot in internal_onehot_cg],
                                     use_normalizing_flow,
                                     aa_ag.dimensions[:3],
                                     bat_objs=bat_objs,
                                     mol_cg_atom_names=aa_atom_names,
                                     model_dir=model_dir,
                                    )

    # Perform backmapping
    decoded_aa_coords, decoded_log_probs = backmap_mols(mol_backmapping, cg_coords, per_mol_onehot_aa, per_mol_onehot_cg)

    # Convert coordinate order so matches all-atom trajectory
    rev_aa_indices = []
    for i in range(len(uni.segments)):
        mol_aa_ag = uni.select_atoms('segid %i'%i)
        for r in range(len(mol_aa_ag.residues)):
            rev_aa_indices.append(mol_aa_ag.residues[r].atoms.select_atoms(bb_sel_str).indices)
            rev_aa_indices.append(mol_aa_ag.residues[r].atoms.select_atoms(sc1_sel_str).indices)
            rev_aa_indices.append(mol_aa_ag.residues[r].atoms.select_atoms(sc2_sel_str).indices)
            rev_aa_indices.append(mol_aa_ag.residues[r].atoms.select_atoms(sc3_sel_str).indices)

    rev_aa_indices = np.concatenate(rev_aa_indices, axis=0)
    aa_indices = np.argsort(rev_aa_indices)
    decoded_aa_coords = np.reshape(decoded_aa_coords, (decoded_aa_coords.shape[0], -1, 3))
    decoded_aa_coords = decoded_aa_coords[:, aa_indices, :]

    # Save backmapped trajectory
    # new_uni = mda.Universe(mm_pdb.topology, decoded_aa_coords)
    # new_unit.select_atoms('all').write('backmapped_traj.nc', frames='all')

    return decoded_aa_coords, decoded_log_probs
