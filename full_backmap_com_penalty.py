import os
import warnings
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import pickle
import numpy as np
from scipy.spatial.transform import Rotation
import tensorflow as tf
import tensorflow_probability as tfp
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


def build_ring_specs(mol_cg_atom_names, d0=1.407):
    """Cross-bead phenyl-ring bonds, per decoding bead, for the ring-closure selection term.

    The ring (CG CD1 CD2 CE1 CE2 CZ) is split across SC1/SC2/SC3, and the BAT trees enforce
    only within-tree bonds. Cross-bead ring bonds per bead being decoded:
        SC2 (i = 2, 6):  CD1(SC1) - CE1(SC2)
        SC3 (i = 3, 7):  CG (SC1) - CD2(SC3)   and   CZ(SC2) - CE2(SC3)
    Some of these coincide with the BAT root attachment and are therefore already tight; for
    those the penalty is ~constant across the M trials and cancels in the softmax, so listing
    them is harmless. The genuinely unenforced closure (CZ-CE2) is what this term exists for.

    Returns {bead_index: [(prev_bead, prev_atom_idx_in_bead, trial_atom_idx_in_bead, d0)]},
    with indices into the CG atom-group order used by xyz_trials / decoded_coords.
    """
    idx = lambda b, n: mol_cg_atom_names[b].index(n)
    specs = {}
    for off in (0, 4):                             # residue 1 beads 0-3, residue 2 beads 4-7
        sc1, sc2, sc3 = off + 1, off + 2, off + 3
        specs[sc2] = [(sc1, idx(sc1, 'CD1'), idx(sc2, 'CE1'), d0)]
        specs[sc3] = [(sc1, idx(sc1, 'CG'),  idx(sc3, 'CD2'), d0),
                      (sc2, idx(sc2, 'CZ'),  idx(sc3, 'CE2'), d0)]
    return specs


class MolBackmapping(tf.Module):
    """
    Combines CG bead backmapping models in specific sequence for backmapping a whole molecule.
    """

    def __init__(self, internal_onehot_aa, internal_onehot_cg, use_normalizing_flow, box_dims, bat_objs=None, mol_cg_atom_names=None, model_kwargs={}, model_dir='./', n_rosenbluth=10, rosen_beta=200.0, ring_kappa=0.0, ring_d0=1.407):
        """
        Initializes full, sequential backmapping model for an FF molecule.

        n_rosenbluth : int
            Number of trial configurations M drawn per CG bead for configurational-bias
            (Rosenbluth) selection. M=1 recovers the original single-sample behaviour
            (up to the COM-restraint term, see __call__).

            NOTE: M is BAKED INTO the traced tf.function. A MolBackmapping instance can
            never change M after its first call. To sweep M, construct a NEW instance
            (and use a fresh _cache dict in backmap_from_cg_coords).

        rosen_beta : float
            Inverse-temperature-like weight (1/Angstrom**2) on the mass-weighted COM-deviation
            energy E = ||COM(trial) - r_ref||**2. This is the soft reverse-mapping kernel
            P_ref(R|x) ~ exp(-rosen_beta * E); its normalizer is frame-independent and so
            does not affect ESS.

            Calibration: with rosen_beta=200, a 0.1 A COM deviation is penalized to ~0.14
            and >0.15 A is effectively killed. With rosen_beta=20000 the same 0.1 A
            deviation costs exp(-200) ~ 0, i.e. the kernel becomes a near-hard delta.
            A near-delta kernel with small M annihilates most trials and collapses W_i,
            so M and rosen_beta MUST be tuned together.
        """

        # Store one-hot encoding information required
        self.internal_onehot_aa = internal_onehot_aa
        self.internal_onehot_cg = internal_onehot_cg

        # Store box dimensions
        self.box_dims = tf.cast(box_dims, tf.float32)

        # Configurational-bias (Rosenbluth) selection parameters.
        self.n_rosenbluth = int(n_rosenbluth)
        self.rosen_beta = tf.cast(rosen_beta, tf.float32)

        # Ring-closure SELECTION term (default OFF). The phenyl ring is opened into a BAT
        # tree, so its closure bond is never a sampled DOF; trials with a torn ring carry
        # catastrophic U and pin the per-frame ESS at ~1-2. Adding
        #     - ring_kappa * (d_closure - ring_d0)^2
        # to the selection LOGITS steers selection toward closed rings.
        self.ring_kappa = float(ring_kappa)
        self.ring_d0 = float(ring_d0)
        self.ring_specs = {}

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

            # Per-bead mass vectors for the mass-weighted COM used in configurational-bias selection.
            # Built directly from each BAT atom group and reordered by bat_to_xyz_inds, so the ordering
            # is guaranteed to match xyz_sample AFTER the tf.gather(..., bat_to_xyz_inds) in __call__.
            self.bead_masses = []
            for j in range(len(bat_objs)):
                ag_masses = np.array([a.mass for a in bat_objs[j]._ag.atoms], dtype=np.float32)
                self.bead_masses.append(tf.constant(ag_masses[self.bat_to_xyz_inds[j]], dtype=tf.float32))

            # Also need to find root atom indices from a previous decoded bead (if not BB_n)
            # Know mapping of which previous CG indices needed for current
            self.prev_cg_inds = [[None], [0], [1], [1, 2], [0], [0, 4], [5], [5, 6]]
            # And need indices to break duplicates to select correct atoms if duplicate names exist across CG atom groups
            self.prev_cg_duplicates = [[None], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 1, 1], [0, 0, 0], [0, 0, 0]]
            self.prev_root_inds = [[], ]
            for i in range(1, len(bat_objs)):
                this_prev_names = [n for ind in self.prev_cg_inds[i] for n in mol_cg_atom_names[ind]]
                self.prev_root_inds.append(get_root_indices(bat_objs[i], this_prev_names, self.prev_cg_duplicates[i]))

            if self.ring_kappa > 0.0:
                self.ring_specs = build_ring_specs(mol_cg_atom_names, self.ring_d0)

        else:
            self.coord_system = 'XYZ'
            self.is_bat = False
            self.bat_obj_list = None
            self.bat_to_xyz_inds = None
            self.h_bond_info = None
            self.prev_cg_inds = None
            self.prev_cg_duplicates = None
            self.prev_root_inds = None

            # Per-bead masses for the mass-weighted COM used in configurational-bias selection.
            # For XYZ models the native (reshape) atom order matches the training atom order, so
            # masses come straight from train_and_analyze.bead_atom_masses in the backmapping sequence.
            self.bead_masses = []
            for b in ['BB_n', 'SC1_n', 'SC2', 'SC3', 'BB_c', 'SC1_c', 'SC2', 'SC3']:
                m = np.array(train_and_analyze.bead_atom_masses['%s_XYZ' % b], dtype=np.float32)
                self.bead_masses.append(tf.constant(m, dtype=tf.float32))

        # Load models necessary for backmapping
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

            # Stitch together.
            # i is a Python int (this loop is unrolled at trace time), so branching on it is
            # safe. At i == 0 there are no previously-decoded atoms of this molecule, so both
            # the coordinate block and the internal-AA one-hot block are omitted; including a
            # non-empty one-hot against a zero-row coordinate block would shift every later row
            # of this_one_hot relative to this_config.
            if i == 0:
                this_config = tf.concat([this_cg_config, other_coords], axis=1)
                this_one_hot = tf.concat([this_cg_onehot, other_onehot], axis=1)
            else:
                # Get all-atom one-hot encoding for previously backmapped atoms in this molecule
                this_aa_onehot = tf.tile(tf.expand_dims(tf.cast(self.internal_onehot_aa[i], tf.float32), axis=0), [batch_shape, 1, 1])
                this_config = tf.concat([this_cg_config, current_decoded, other_coords], axis=1)
                this_one_hot = tf.concat([this_cg_onehot, this_aa_onehot, other_onehot], axis=1)

            # Coordinates and their labels are paired by row index downstream (DistanceSelection
            # gathers coords[j] with info[j] and raises nothing on a mismatch), so assert here.
            tf.debugging.assert_equal(
                tf.shape(this_config)[1], tf.shape(this_one_hot)[1],
                message="context coords/one-hot row mismatch: these are paired by index")

            # Grab reference CG location to decode
            this_ref = tf.gather(cg_config, [i,], axis=1)

            # Wrap coordinates around bead to backmap
            this_config = coord_transforms.wrap_coords_tf(this_ref, this_config, self.box_dims)

            # Collect input
            this_input = (this_ref, this_config, this_one_hot)

            # Apply decoding model: draw M trial configurations for configurational-bias selection.
            # Candidate dim is folded into the batch (M-major: row = m*B + b) so the entire
            # BAT<->XYZ + Jacobian block below runs unchanged on the inflated batch.
            dist = bead(this_input)
            M = self.n_rosenbluth
            sample = dist.sample(M)                                   # [M, B, ndof]
            prob = dist.log_prob(sample)                              # [M, B]
            n_dof = tf.shape(sample)[-1]
            sample = tf.reshape(sample, [M * batch_shape, n_dof])     # [M*B, ndof]
            prob = tf.reshape(prob, [M * batch_shape])                # [M*B]
            ref_k = tf.tile(this_ref, [M, 1, 1])                      # [M*B, 1, 3]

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
                    this_root_pos = tf.tile(this_root_pos, [M, 1, 1])  # match M*B inflated batch (M-major)
                    full_bat_sample = coord_transforms.fill_in_bat_tf(bat_with_h_sample, this_root_pos)

                    # Augment log-probability for transformation from BAT to XYZ coordinates
                    n_bonds = len(self.bat_obj_list[i]._torsions)
                    det_jac_bat_to_xyz = (full_bat_sample[:, 9:(9+n_bonds)]**2) * tf.abs(tf.sin(full_bat_sample[:, (9+n_bonds):(9+2*n_bonds)]))
                    det_jac_bat_to_xyz = tf.reduce_sum(tf.math.log(tf.maximum(det_jac_bat_to_xyz, 1e-30)), axis=1)

                    prob = prob - det_jac_bat_to_xyz

                else:

                    # Fill in bonds involving hydrogens into non-root portion of BAT coordinates
                    bat_with_h_sample = coord_transforms.fill_in_h_bonds_tf(sample[:, 9:], *self.h_bond_info[i])

                    # Add CG bead location to translational portion of root DOFs
                    bat_trans_root_sample = sample[:, :3] + ref_k[:, 0, :]

                    # Just re-attach predicted root degree of freedom portion
                    full_bat_sample = tf.concat([bat_trans_root_sample, sample[:, 3:9], bat_with_h_sample], axis=1)

                    # Augment log-probability for transformation from BAT to XYZ coordinates
                    # Different if root included since also need external DOF bond length and angle, and for third root atom
                    n_bonds = len(self.bat_obj_list[i]._torsions)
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

                # Only reshape so (M*N_batch, N_atoms, 3)
                xyz_sample = tf.reshape(sample, [M * batch_shape, -1, 3])

                # For XYZ backmappings, add CG bead location (inflated reference)
                xyz_sample += ref_k

            # ----- configurational-bias (Rosenbluth) selection over the M trials -----
            n_atoms = tf.shape(xyz_sample)[1]
            xyz_trials = tf.reshape(xyz_sample, [M, batch_shape, n_atoms, 3])
            logpm = tf.reshape(prob, [M, batch_shape])               # [M, B] = ln q_bm

            masses = self.bead_masses[i]
            com = (tf.reduce_sum(xyz_trials * masses[None, None, :, None], axis=2)
                   / tf.reduce_sum(masses))                          # [M, B, 3]
            E = tf.reduce_sum(tf.square(com - this_ref[:, 0, :][None, ...]), axis=-1)  # [M, B]

            # ---- SELECTION LOGITS: choose ONE ----
            # (A)  biases toward LOW flow density -> atypical, strained geometries
            # lam = -self.rosen_beta * E - logpm
            #
            # (B) Used in this work:  select typical flow samples that match the COM
            lam = -self.rosen_beta * E
            #
            # (C) add the physical partial energy
            # lam = -self.beta_phys * u_partial - self.rosen_beta * E - logpm

            # Ring-closure selection term (see __init__). Distances are between an atom of a
            # PREVIOUSLY decoded bead (fixed per batch element) and an atom of each trial;
            # decoded_coords stores beads as [n_atoms, B, 3], xyz_trials is [M, B, n_atoms, 3],
            # both in the same absolute frame (the BAT roots are read from decoded_coords the
            # same way). The increment below is valid for ANY logits, so no other change.
            if self.ring_kappa > 0.0 and i in self.ring_specs:
                ring_pen = tf.zeros_like(E)
                for (pb, pa, ta, d0) in self.ring_specs[i]:
                    prev_atom = decoded_coords.read(pb)[pa]           # [B, 3]
                    d = tf.norm(xyz_trials[:, :, ta, :] - prev_atom[None, :, :], axis=-1)  # [M, B]
                    ring_pen += tf.square(d - d0)
                lam = lam - self.ring_kappa * ring_pen

            lse = tf.reduce_logsumexp(lam, axis=0)                    # [B]

            sel = tfp.distributions.Categorical(
                logits=tf.transpose(lam)).sample()                    # [B]

            def _pick(t):   # [M,B] -> value at selected trial, [B]
                return tf.gather(tf.transpose(t), sel, axis=1, batch_dims=1)

            lam_s  = _pick(lam)                                       # [B]
            E_s    = _pick(E)                                         # [B]
            logq_s = _pick(logpm)                                     # [B]

            xyz_bm = tf.transpose(xyz_trials, perm=[1, 0, 2, 3])
            xyz_sample = tf.gather(xyz_bm, sel, axis=1, batch_dims=1) # [B, n_atoms, 3]

            # GENERAL CBMC increment, valid for ANY logits lam:
            #   Delta = -kappa*E_s - ln q(x_s) - lam_s + LSE(lam) - ln M
            # Reduces EXACTLY to log(W/M) when lam = -kappa*E - ln q  (rule A).
            increment = (-self.rosen_beta * E_s - logq_s - lam_s + lse
                         - tf.math.log(tf.cast(M, tf.float32)))       # [B]

            # stored convention unchanged:  log w = -beta*U_phys - stored
            neg_log_rosen = -increment                                # [B]

            decoded_log_probs = decoded_log_probs.write(i, neg_log_rosen)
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
    n_rosenbluth=10,
    rosen_beta=200.0,
    validate='warn',
    diagnostics=None,
    ring_kappa=0.0,
    ring_d0=1.407,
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
    use_normalizing_flow : str
        Set to 'true' to enable normalizing flows
        or 'false' to disable them.
    model_dir : str
        Directory containing trained model weights.
    bat_obj_dir : str
        Directory containing pickled BAT objects (only needed for coord_system='BAT').
    box_dims : array-like or None
        If None, disables effective wrapping by using a huge box.
    n_rosenbluth : int
        Number of CB trial configurations M per bead. PASSED THROUGH to MolBackmapping.
    rosen_beta : float
        COM-restraint strength (1/Angstrom**2). PASSED THROUGH to MolBackmapping.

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

    if not isinstance(use_normalizing_flow, (bool, str)):
        raise TypeError(
            f"use_normalizing_flow must be bool or str, got {type(use_normalizing_flow).__name__}"
        )

    # --- sanity checks ---
    cg_coords = np.asarray(cg_coords, dtype=np.float32)
    if cg_coords.ndim != 4 or cg_coords.shape[2:] != (8, 3):
        raise ValueError(f"cg_coords must have shape (N_frames, N_mols, 8, 3). Got: {cg_coords.shape}")

    # --- cache fast-path: reuse models + topology from first call ---
    # M and rosen_beta are BAKED INTO the traced tf.function, so a cached module
    # built with different settings would silently ignore the new request. Refuse.
    if _cache is not None and 'mol_backmapping' in _cache:
        mb = _cache['mol_backmapping']
        cached_M = int(mb.n_rosenbluth)
        cached_beta = float(mb.rosen_beta.numpy())
        cached_ring = float(getattr(mb, 'ring_kappa', 0.0))
        if (cached_M != int(n_rosenbluth) or not np.isclose(cached_beta, float(rosen_beta))
                or not np.isclose(cached_ring, float(ring_kappa))):
            raise ValueError(
                f"Cached MolBackmapping was built with M={cached_M}, rosen_beta={cached_beta}, ring_kappa={cached_ring}, "
                f"but M={n_rosenbluth}, rosen_beta={rosen_beta} was requested. M is baked into "
                f"the tf.function trace and cannot change. Use a FRESH _cache dict (or _cache=None) "
                f"for each (M, rosen_beta) setting."
            )
        decoded_aa_coords, decoded_log_probs = backmap_mols(
            mb,
            cg_coords,
            _cache['per_mol_onehot_aa'],
            _cache['per_mol_onehot_cg'],
            validate=validate,
            diagnostics=diagnostics,
        )
        decoded_aa_coords = np.reshape(decoded_aa_coords, (decoded_aa_coords.shape[0], -1, 3))
        decoded_aa_coords = decoded_aa_coords[:, _cache['aa_indices'], :]
        return decoded_aa_coords, decoded_log_probs

    # Reference AA structure defines topology + naming
    mm_pdb = mmapp.PDBFile(aa_ref_pdb)
    mm_pdb = prep_inputs.modify_pdb_naming(mm_pdb)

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
        ref_xyz[i, 0] = _to_float_ang(pos[0] if hasattr(pos, "__getitem__") else pos.x)
        ref_xyz[i, 1] = _to_float_ang(pos[1] if hasattr(pos, "__getitem__") else pos.y)
        ref_xyz[i, 2] = _to_float_ang(pos[2] if hasattr(pos, "__getitem__") else pos.z)

    uni_ref = mda.Universe(mm_pdb.topology, ref_xyz)

    # One-hot setup (same logic as backmap_traj)
    n_cg_types = 10
    a_types, unique_a_types, atom_type_dict = prep_inputs.get_unique_atom_types(mm_pdb)
    tot_types = n_cg_types + 2 * len(unique_a_types)

    aa_atom_names = prep_inputs.get_atom_names_per_cg(uni_ref)
    per_mol_onehot_aa = build_aa_onehot(uni_ref, a_types, unique_a_types, n_cg_types, tot_types)
    per_mol_onehot_cg = prep_inputs.build_per_mol_cg_onehot(tot_types)

    internal_onehot_aa = prep_inputs.build_internal_aa_onehot(
        aa_atom_names, unique_a_types, atom_type_dict, n_cg_types, tot_types
    )
    internal_onehot_cg = prep_inputs.build_internal_cg_onehot(tot_types)
    # internal_onehot_aa[0] is deliberately left as the (0, tot_types) empty block that
    # build_internal_aa_onehot returns: bead 0 (BB_n) has no previously-placed atoms of its own
    # molecule, and training passes that same empty block. It used to be overwritten with
    # internal_onehot_aa[1] to dodge a graph-tracing issue, which gave the one-hot tensor 8 more
    # rows than the coordinate tensor it labels. DistanceSelection pairs the two by row index and
    # raises nothing, so at bead 0 every context particle past the 7th received the one-hot of
    # the particle 8 slots later. MolBackmapping.__call__ now omits the internal-AA block at
    # i == 0 instead, which keeps the tensors aligned and matches training.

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
        n_rosenbluth=n_rosenbluth,
        rosen_beta=rosen_beta,
        ring_kappa=ring_kappa,
        ring_d0=ring_d0,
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
        validate=validate,
        diagnostics=diagnostics,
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


def build_mol_bead_order_perm(uni,
                              mol_num=0,
                              bb_atoms=None,
                              sc1_atoms=None,
                              sc2_atoms=None,
                              sc3_atoms=None,
                             ):
    """
    Permutation taking ONE molecule's atoms from topology order to the bead-concatenated
    order [BB_n, SC1_n, SC2_n, SC3_n, BB_c, SC1_c, SC2_c, SC3_c] that backmap_mols appends
    to the context. Indices are local to the molecule (0..n_atoms_per_mol-1).

    This is the same construction as the rev_aa_indices block used to un-permute the final
    output, restricted to a single molecule.
    """
    bb_atoms = prep_inputs.bb_atom_names if bb_atoms is None else bb_atoms
    sc1_atoms = prep_inputs.sc1_atom_names if sc1_atoms is None else sc1_atoms
    sc2_atoms = prep_inputs.sc2_atom_names if sc2_atoms is None else sc2_atoms
    sc3_atoms = prep_inputs.sc3_atom_names if sc3_atoms is None else sc3_atoms

    sel_strs = ['name ' + ' or name '.join(a)
                for a in (bb_atoms, sc1_atoms, sc2_atoms, sc3_atoms)]

    mol_aa_ag = uni.select_atoms('segid %i' % mol_num)
    base = mol_aa_ag.indices[0]

    inds = []
    for r in range(len(mol_aa_ag.residues)):
        for s in sel_strs:
            inds.append(mol_aa_ag.residues[r].atoms.select_atoms(s).indices - base)
    perm = np.concatenate(inds, axis=0)

    n_atoms = len(mol_aa_ag.atoms)
    if sorted(perm.tolist()) != list(range(n_atoms)):
        raise ValueError("bead selections do not partition the molecule: got %i indices for "
                         "%i atoms. Check bb/sc1/sc2/sc3 atom name lists against the topology."
                         % (perm.size, n_atoms))
    return perm


def build_aa_onehot(uni, a_types, unique_a_types, n_cg_types, tot_types, mol_num=0):
    """
    One-hot encoding for the all-atom particles of an *other* (already-decoded) molecule,
    in the bead-concatenated atom order that backmap_mols appends to the context.

    Three things must all be right. The previous implementation got the first two wrong.

    COLUMN BLOCK.  tot_types = n_cg_types + 2*len(unique_a_types) is three blocks:
        [0, n_cg)                        CG beads
        [n_cg, n_cg + n_uniq)            all-atom particles of OTHER molecules
        [n_cg + n_uniq, tot_types)       all-atom particles of THIS molecule
    Training labels other molecules with the MIDDLE block: prep_inputs.build_per_mol_aa_onehot
    is passed into create_inputs_for_mol as single_mol_onehot and tiled for the other-molecule
    atoms. The old code here wrote the LAST block -- the encoding reserved for the molecule
    currently being built -- so every previously-decoded neighbour was presented to the flow
    as part of the target molecule, and the channel the model actually learned for neighbours
    was identically zero for the whole run. Latent at n_mols=1 (per_mol_onehot_aa is never
    consumed when there is only one molecule), active from n_mols=2 upward.

    ATOM TYPE.  Types come from the per-atom list a_types (topology order), not from
    atom_type_dict[name]. get_unique_atom_types builds that dict as name -> type while
    looping over atoms, so for names shared by both residues the second residue silently
    overwrites the first. For FF that is N (protein-NL/protein-N), C (protein-C/protein-CO),
    O (protein-OD/protein-O3) and HA (protein-HP/protein-H1) -- 4 of 43 atoms would carry
    the wrong type even after the column block is fixed.

    ROW ORDER.  backmap_mols appends decoded coordinates in bead-concatenated order; the
    permutation back to topology order happens only after backmap_mols returns. So the rows
    are permuted to match the coordinates they label. This is why a backmapping-specific
    version of this function exists at all.
    """
    per_mol = prep_inputs.build_per_mol_aa_onehot(a_types, unique_a_types, n_cg_types, tot_types)
    perm = build_mol_bead_order_perm(uni, mol_num=mol_num)
    if per_mol.shape[0] != perm.size:
        raise ValueError("a_types has %i entries but the molecule has %i atoms. a_types must "
                         "be the per-atom type list for a SINGLE molecule (chain 0)."
                         % (per_mol.shape[0], perm.size))
    out = per_mol[perm]
    # An all-zero row is a silently invisible particle: the comparison unique_a_types == t is
    # elementwise, so passing a list (rather than the np.unique array) for unique_a_types makes
    # every row zero and raises nothing. That is the same family of failure as the column-block
    # bug this function exists to fix, so assert the encoding is actually a one-hot.
    row_sums = out.sum(axis=1)
    if not np.allclose(row_sums, 1.0):
        bad = np.flatnonzero(~np.isclose(row_sums, 1.0))
        raise ValueError("one-hot rows must sum to 1; %i of %i do not (first offenders %s, "
                         "sums %s). Check that unique_a_types is a NumPy array and that every "
                         "atom type in a_types appears in it."
                         % (bad.size, out.shape[0], bad[:5].tolist(),
                            np.round(row_sums[bad[:5]], 4).tolist()))
    return out


def align_and_transform(cg_pos, ref_cg_pos, box_dims, other_pos):
    """
    Given a CG configuration, aligns to a reference, then transforms all other coordinates around this

    Also returns lists of translations and scipy rotation objects for each frame
    """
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


def check_molecule_geometry(mol_xyz, max_extent=25.0, min_pair=0.9):
    """
    Cheap topology-free sanity check on decoded molecules, shape (N_frames, N_atoms, 3).

    Returns a dict of per-frame arrays:
        finite     : all coordinates finite
        extent     : largest intramolecular atom-atom distance (A)
        min_pair   : smallest intramolecular atom-atom distance (A)
        ok         : finite AND extent <= max_extent AND min_pair >= min_pair

    Defaults are deliberately loose so that only genuinely ruptured molecules trip them:
    reference MD for FF gives extent well under 25 A and no pair below ~1.0 A.
    """
    x = np.asarray(mol_xyz, dtype=np.float64)
    finite = np.isfinite(x).all(axis=(1, 2))
    d = np.linalg.norm(x[:, :, None, :] - x[:, None, :, :], axis=-1)
    iu = np.triu_indices(x.shape[1], k=1)
    dd = d[:, iu[0], iu[1]]
    with np.errstate(invalid='ignore'):
        ext = np.nanmax(np.where(np.isfinite(dd), dd, np.nan), axis=1)
        mnp = np.nanmin(np.where(np.isfinite(dd), dd, np.nan), axis=1)
    ok = finite & (ext <= max_extent) & (mnp >= min_pair)
    return {'finite': finite, 'extent': ext, 'min_pair': mnp, 'ok': ok}


def backmap_mols(mol_backmapping, cg_coords, per_mol_onehot_aa, per_mol_onehot_cg, mol_ids=None,
                 aa_coords=None, aa_onehot=None, validate='warn', diagnostics=None):
    """
    Provided with a molecular backmapping class, a CG trajectory in the shape (N_frames, N_molecules, 8, 3),
    single molecule one-hot encoding for all-atom coordinates, single molecule one-hot for CG coordinates,
    optional molecule indices, optional all-atom coordinates, and optional all-atom one-hot encodings, backmaps
    all molecules (or those in molecule indices) from CG coordinates to all-atom.

    validate : 'off' | 'warn' | 'raise'
        Each decoded molecule is checked with check_molecule_geometry BEFORE it is appended to
        the context that later molecules condition on. A ruptured molecule is not just a bad
        output row -- it becomes conditioning input for every molecule after it. 'warn' reports
        and continues (the default, so a long run is never killed by one bad molecule);
        'raise' stops on the first failure.
    diagnostics : dict or None
        If a dict is supplied it is filled in with per-(molecule, frame) arrays 'ok', 'finite',
        'extent' and 'min_pair', each shaped (len(mol_ids), N_frames), plus 'mol_ids'.

    NOTE ON THE RETURNED LOG-PROBS: decoded_log_probs is SUMMED over molecules, so for a box it
    is one whole-box number per frame and its variance scales with the number of molecules.
    """
    if validate not in ('off', 'warn', 'raise'):
        raise ValueError("validate must be 'off', 'warn' or 'raise', got %r" % (validate,))

    n_frames = cg_coords.shape[0]
    n_types = per_mol_onehot_cg.shape[-1]
    if aa_coords is None:
        aa_coords = np.zeros((n_frames, 0, 3))
        aa_onehot = np.zeros((n_frames, 0, n_types))
    elif aa_coords.shape[0] != n_frames:
        raise ValueError("Number of frames must match between cg_cords and aa_coords, but have %i and %i"%(n_frames, aa_coords.shape[0]))

    if mol_ids is None:
        mol_ids = np.arange(cg_coords.shape[1])

    if per_mol_onehot_aa.shape[-1] != n_types:
        raise ValueError("AA and CG one-hot widths disagree (%i vs %i)"
                         % (per_mol_onehot_aa.shape[-1], n_types))

    per_mol_onehot_aa = np.tile(per_mol_onehot_aa[None, ...], (n_frames, 1, 1))

    decoded_coords = []
    decoded_log_probs = []
    decoded_onehot = []
    checks = []
    for ind in mol_ids:
        this_cg = cg_coords[:, ind, :, :]
        this_other_cg = np.concatenate([cg_coords[:, :ind, :, :], cg_coords[:, (ind+1):, :, :]], axis=1)
        this_other_cg_onehot = np.tile(per_mol_onehot_cg[None, None, :, :], (n_frames, this_other_cg.shape[1], 1, 1))
        this_other_coords = np.concatenate([np.reshape(this_other_cg, (n_frames, -1, 3)), aa_coords] + decoded_coords, axis=1)
        this_other_onehot = np.concatenate([np.reshape(this_other_cg_onehot, (n_frames, -1, n_types)), aa_onehot] + decoded_onehot, axis=1)

        if this_other_coords.shape[1] != this_other_onehot.shape[1]:
            raise ValueError("context coords/one-hot row mismatch for molecule %i: %i vs %i"
                             % (ind, this_other_coords.shape[1], this_other_onehot.shape[1]))

        this_decoded_coords, this_decoded_log_probs = mol_backmapping(tf.cast(this_cg, tf.float32),
                                                                      tf.cast(this_other_coords, tf.float32),
                                                                      tf.cast(this_other_onehot, tf.float32)
                                                                     )

        this_np = this_decoded_coords.numpy()

        if validate != 'off':
            chk = check_molecule_geometry(this_np)
            checks.append(chk)
            n_bad = int((~chk['ok']).sum())
            if n_bad:
                bad = np.where(~chk['ok'])[0]
                msg = ("molecule %i: %i/%i frames failed the geometry check (frames %s; "
                       "max extent %.2f A, min pair %.3f A). These are appended to the context "
                       "that later molecules condition on."
                       % (ind, n_bad, n_frames, bad[:10].tolist(),
                          np.nanmax(chk['extent']), np.nanmin(chk['min_pair'])))
                if validate == 'raise':
                    raise RuntimeError(msg)
                # Deliberately NOT warned per molecule: each message is a unique string, so
                # Python's warning registry cannot dedup them, and a 120-molecule x 200-chunk
                # run emits ~24,000 lines and megabytes of registry keys. One aggregate warning
                # is emitted below; the per-molecule detail is in the diagnostics dict (and in
                # the driver's molecule_quality.csv).

        decoded_coords.append(this_np)
        decoded_log_probs.append(this_decoded_log_probs.numpy())
        decoded_onehot.append(per_mol_onehot_aa)

    if checks:
        all_ok = np.stack([c['ok'] for c in checks], axis=0)
        n_bad_tot = int((~all_ok).sum())
        if n_bad_tot:
            worst = np.argsort(all_ok.sum(axis=1))[:5]
            warnings.warn(
                "geometry gate: %i/%i molecule-decodes failed (%.1f%% clean). Worst molecule "
                "indices %s. A ruptured molecule is conditioning input for every molecule "
                "decoded after it; inspect the per-molecule diagnostics before using this run."
                % (n_bad_tot, all_ok.size, 100.0 * all_ok.mean(),
                   np.asarray(mol_ids)[worst].tolist()),
                RuntimeWarning)
        if diagnostics is not None:
            diagnostics['mol_ids'] = np.asarray(mol_ids)
            for k in ('ok', 'finite', 'extent', 'min_pair'):
                diagnostics[k] = np.stack([c[k] for c in checks], axis=0)

    decoded_coords = np.transpose(np.array(decoded_coords), axes=(1, 0, 2, 3))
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


def backmap_traj(aa_ref_pdb, aa_traj_file, coord_system, use_normalizing_flow, model_dir='./', bat_obj_dir='./',
                 n_rosenbluth=10, rosen_beta=200.0):
    """
    Starting with all-atom trajectory, converts to CG trajectory and backmaps all molecules.
    """

    mm_pdb = mmapp.PDBFile(aa_ref_pdb)
    mm_pdb = prep_inputs.modify_pdb_naming(mm_pdb)
    uni = mda.Universe(mm_pdb.topology, aa_traj_file)

    n_cg_types = 10
    a_types, unique_a_types, atom_type_dict = prep_inputs.get_unique_atom_types(mm_pdb)
    tot_types = n_cg_types + 2*len(unique_a_types)

    aa_atom_names = prep_inputs.get_atom_names_per_cg(uni)
    per_mol_onehot_aa = build_aa_onehot(uni, a_types, unique_a_types, n_cg_types, tot_types)
    per_mol_onehot_cg = prep_inputs.build_per_mol_cg_onehot(tot_types)

    internal_onehot_aa = prep_inputs.build_internal_aa_onehot(aa_atom_names, unique_a_types, atom_type_dict, n_cg_types, tot_types)
    internal_onehot_cg = prep_inputs.build_internal_cg_onehot(tot_types)

    # internal_onehot_aa[0] left as the empty (0, tot_types) block -- see the note in
    # backmap_from_cg_coords; MolBackmapping.__call__ omits the internal-AA block at i == 0.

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

    if coord_system == 'XYZ':
        bat_objs = None
    elif coord_system == 'BAT':
        bat_objs = load_bat_objs(bat_obj_dir)
    else:
        raise ValueError('Coordinate system should be XYZ or BAT')

    mol_backmapping = MolBackmapping([tf.cast(onehot, tf.float32) for onehot in internal_onehot_aa],
                                     [tf.cast(onehot, tf.float32) for onehot in internal_onehot_cg],
                                     use_normalizing_flow,
                                     aa_ag.dimensions[:3],
                                     bat_objs=bat_objs,
                                     mol_cg_atom_names=aa_atom_names,
                                     model_dir=model_dir,
                                     n_rosenbluth=n_rosenbluth,
                                     rosen_beta=rosen_beta,
                                    )

    decoded_aa_coords, decoded_log_probs = backmap_mols(mol_backmapping, cg_coords, per_mol_onehot_aa, per_mol_onehot_cg)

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

    return decoded_aa_coords, decoded_log_probs
