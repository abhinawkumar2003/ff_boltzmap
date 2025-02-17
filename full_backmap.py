
import numpy as np
import tensorflow as tf
import vaemolsim

from openmm import app as mmapp
import MDAnalysis as mda

import train_and_analyze
import prep_inputs


def load_model(bead_str, coord_system, use_normalizing_flow, model_kwargs, model_dir):
    build_data = (tf.zeros((1, 3), dtype=tf.float32),
                  tf.ones((1, 1, 3), dtype=tf.float32),
                  tf.reshape(tf.cast(tf.range(37) < 1, tf.float32), (1, 1, -1)),
                 )

    model_str = '%s_%s'%(bead_str, coord_system)
    model = train_and_analyze.build_model(train_and_analyze.bead_dists[model_str],
                                         train_and_analyze.bead_flow_domains[model_str],
                                         model_str,
                                         train_and_analyze.bead_embed[model_str],
                                         use_normalizing_flow,
                                         **model_kwargs,
                                        )
    model.compile(tf.keras.optimizers.Adam(),
                 loss=vaemolsim.losses.LogProbLoss(),
                )
    _ = model(build_data)
    model.load_weights('%s/%s_decoder/%s_weights.ckpt'%(model_dir, model_str, model_str)).expect_partial()
    return model


class MolBackmappingXYZ(tf.Module):
    """
    Combines CG bead backmapping models in specific sequence for backmapping a whole molecule.

    Specific to models backmapping XYZ coordinates.
    """

    def __init__(self, internal_onehot_aa, internal_onehot_cg, use_normalizing_flow, model_kwargs={}, model_dir='./'):
        """
        Initializes full, sequential backmapping model for an FF molecule.
        """
        
        # Store one-hot encoding information required
        self.internal_onehot_aa = internal_onehot_aa
        self.internal_onehot_cg = internal_onehot_cg

        # Load models necessary for backmapping
        # Data to build will be same for all models (since one-hot encoding same)
        # Should be able to automate this process for list of models
        # Or provide tool to first compile and build models for specific cases
        # then generic "sequential model" for performing backmappings sequentially
        # At some point, even automated for any molecule with trained CG beads
        BB_c = load_model('BB_c', 'XYZ', use_normalizing_flow, model_kwargs, model_dir)
        SC1 = load_model('SC1', 'XYZ', use_normalizing_flow, model_kwargs, model_dir)
        SC2 = load_model('SC2', 'XYZ', use_normalizing_flow, model_kwargs, model_dir)
        SC3 = load_model('SC3', 'XYZ', use_normalizing_flow, model_kwargs, model_dir)
        BB_n = load_model('BB_n', 'XYZ', use_normalizing_flow, model_kwargs, model_dir)

        # Need to create list specifying order of sequence for backmapping
        self.model_sequence = [BB_c, SC1, SC2, SC3, BB_n, SC1, SC2, SC3]

    @tf.function(input_signature=(tf.TensorSpec(shape=[None, 8, 3], dtype=tf.float32),
                                  tf.TensorSpec(shape=[None, None, 3], dtype=tf.float32),
                                  tf.TensorSpec(shape=[None, None, 37], dtype=tf.float32),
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
            if decoded_coords.size() != 0:
                # Get all-atom one-hot encoding for previously backmapped atoms in this molecule
                this_aa_onehot = tf.tile(tf.expand_dims(tf.cast(self.internal_onehot_aa[i], tf.float32), axis=0), [batch_shape, 1, 1])
                # Grab coordinates decoded up to this point
                current_decoded = tf.transpose(decoded_coords.concat(), perm=[1, 0, 2])
                # Stitch together
                this_config = tf.concat([this_cg_config, current_decoded, other_coords], axis=1)
                this_one_hot = tf.concat([this_cg_onehot, this_aa_onehot, other_onehot], axis=1)
            else:
                this_config = tf.concat([this_cg_config, other_coords], axis=1)
                this_one_hot = tf.concat([this_cg_onehot, other_onehot], axis=1)

            # Grab reference sidechain location to decode
            this_ref = cg_config[:, i, :]

            # Collect input
            this_input = (this_ref, this_config, this_one_hot)
        
            # Apply decoding model
            dist = bead(this_input)
            sample = dist.sample()
            prob = dist.log_prob(sample)

            # Add to decoded information
            decoded_log_probs = decoded_log_probs.write(i, prob)
            sample_xyz = tf.reshape(sample, [batch_shape, -1, 3])
            decoded_coords = decoded_coords.write(i, tf.transpose(sample_xyz, perm=[1, 0, 2]))

        # Clean up configuration for this molecule
        decoded_configs = tf.transpose(decoded_coords.concat(), perm=[1, 0, 2])

        # Sum over log probabilities (for each decoding model)
        decoded_log_probs = tf.math.reduce_sum(decoded_log_probs.stack(), axis=0)

        return decoded_configs, decoded_log_probs


def build_aa_onehot(aa_atom_names, unique_a_types, atom_type_dict, n_cg_types, tot_types):
    """
    Need unique version of this to get atom order correct when backmapping from C to N terminus
    """
    base_onehot = []
    for name_list in aa_atom_names:
        this_types = [atom_type_dict[n] for n in name_list]
        this_onehot = np.zeros((len(this_types), tot_types))
        for i, t in enumerate(this_types):
            this_onehot[i, (n_cg_types + len(unique_a_types)):] = np.array(unique_a_types == t, dtype='float32')
        base_onehot.append(this_onehot)
    return np.vstack(base_onehot)


def backmap_mols(mol_backmapping, cg_coords, ref_cg_pos, box_dims, per_mol_onehot_aa, per_mol_onehot_cg, mol_ids=None, aa_coords=None, aa_onehot=None):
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
        aa_onehot = np.zeros((n_frames, 0, 37))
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
        this_other_cg_onehot = np.tile(per_mol_onehot_cg, (this_other_cg.shape[0], this_other_cg.shape[1], 1, 1))
        this_other_coords = np.concatenate([np.reshape(this_other_cg, (n_frames, -1, 3)), aa_coords] + decoded_coords, axis=1)
        this_other_onehot = np.concatenate([np.reshape(this_other_cg_onehot, (n_frames, -1, 37)), aa_onehot] + decoded_onehot, axis=1)

        # Align this CG molecule to reference CG configuration for all frames and shift all coordinates around this
        for i in range(n_frames):
            align_shift, align_rot = prep_inputs.align_to_ref(this_cg[i, ...], ref_cg_pos)
            bbox_center = 0.5*box_dims[:3]
            this_cg[i, ...] += (align_shift + bbox_center)
            this_other_coords[i, ...] += (align_shift + bbox_center)
            this_cg[i, ...] = mda.lib.c_distances.ortho_pbc(this_cg[i, ...], box_dims)
            this_other_coords[i, ...] = mda.lib.c_distances.ortho_pbc(this_other_coords[i, ...], box_dims)
            this_cg[i, ...] -= bbox_center
            this_other_coords[i, ...] -= bbox_center
            this_cg[i, ...] = np.dot(this_cg[i, ...], align_rot.T)
            this_other_coords[i, ...] = np.dot(this_other_coords[i, ...], align_rot.T)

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


def backmap_traj(aa_ref_pdb, aa_traj_file, cg_ref_file, use_normalizing_flow, model_dir='./'):
    """
    Starting with all-atom trajectory, converts to CG trajectory and backmapps all molecules.
    """

    # Use a reference all-atom pdb structure to define atom indices
    # Should have same number of molecules to backmap
    mm_pdb = mmapp.PDBFile(aa_ref_pdb)
    mm_pdb = prep_inputs.modify_pdb_naming(mm_pdb)
    uni = mda.Universe(mm_pdb.topology, aa_traj_file)

    # Load the CG reference file and get coordinates
    cg_uni = mda.Universe(cg_ref_file)
    ref_cg_pos = cg_uni.trajectory[0].positions

    # Get info on one-hot encoding types
    n_cg_types = 9
    a_types, unique_a_types, atom_type_dict = prep_inputs.get_unique_atom_types(mm_pdb)
    tot_types = n_cg_types + 2*len(unique_a_types)
    aa_atom_names = prep_inputs.get_atom_names_per_cg(uni)

    # Need per-molecule one-hot encodings
    per_mol_onehot_aa = build_aa_onehot(aa_atom_names, unique_a_types, atom_type_dict, n_cg_types, tot_types)
    per_mol_onehot_cg = prep_inputs.build_per_mol_cg_onehot(tot_types)

    # Need internal one-hot encodings for a molecule
    # Will add on to external one-hot encodings when decoding each bead decoding
    aa_atom_names = prep_inputs.get_atom_names_per_cg(uni)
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
    # So flip to make consistent with decoding order
    cg_coords = cg_coords[:, :, [4, 5, 6, 7, 0, 1, 2, 3], :]

    # Also need to flip per-molecule CG one-hot encoding
    per_mol_onehot_cg = per_mol_onehot_cg[[4, 5, 6, 7, 0, 1, 2, 3], :]

    # Create single-molecule backmapping
    mol_backmapping = MolBackmappingXYZ([tf.cast(onehot, tf.float32) for onehot in internal_onehot_aa],
                                        [tf.cast(onehot, tf.float32) for onehot in internal_onehot_cg],
                                        use_normalizing_flow,
                                        model_dir=model_dir)

    # Perform backmapping
    decoded_aa_coords, decoded_log_probs = backmap_mols(mol_backmapping, cg_coords, ref_cg_pos, aa_ag.dimensions, per_mol_onehot_aa, per_mol_onehot_cg)

    # Convert coordinate order so matches all-atom trajectory
    aa_indices = []
    for i in range(len(uni.segments)):
        mol_aa_ag = uni.select_atoms('segid %i'%i)
        for r in range(len(mol_aa_ag.residues) - 1, -1, -1):
            aa_indices.append(mol_aa_ag.residues[r].atoms.select_atoms(bb_sel_str).indices)
            aa_indices.append(mol_aa_ag.residues[r].atoms.select_atoms(sc1_sel_str).indices)
            aa_indices.append(mol_aa_ag.residues[r].atoms.select_atoms(sc2_sel_str).indices)
            aa_indices.append(mol_aa_ag.residues[r].atoms.select_atoms(sc3_sel_str).indices)

    aa_indices = np.concatenate(aa_indices, axis=0)
    decoded_aa_coords = np.reshape(decoded_aa_coords, (decoded_aa_coords.shape[0], -1, 3))
    decoded_aa_coords = decoded_aa_coords[:, aa_indices, :]

    # Save backmapped trajectory
    # new_uni = mda.Universe(mm_pdb.topology, decoded_aa_coords)
    # new_unit.select_atoms('all').write('backmapped_traj.nc', frames='all')

    return decoded_aa_coords, decoded_log_probs

