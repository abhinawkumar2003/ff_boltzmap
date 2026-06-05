import sys, os
import argparse
import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
import vaemolsim
import tf_data_io
from prep_inputs import get_h_bond_info


# Map to inputs for building models for each CG bead type to decode
# First specify distributions to use for decoded DOFs (order matters!)
# Note constraints on bonds involving hydrogens when using BAT coordinates (so fewer DOFs)
# Next specify domains to transform from and to for flows
# Then specify embedding dimensions (bigger for backbone, or where have more heavy atoms)
# 
# Really should think of way to get all of this from a topology (or BAT object) in an automated way
# Generally, need class to keep track of translational and rotational reference frames compared to global,
# mapping between XYZ and BAT coordinates, and topology within a molecule
# Will need all of this for decoding
bead_dists = {'BB_n_XYZ': [tfp.distributions.TruncatedNormal]*8*3,
              'BB_n_BAT': [tfp.distributions.TruncatedNormal]*3 + [tfp.distributions.VonMises, tfp.distributions.Kumaraswamy, tfp.distributions.VonMises] + [tfp.distributions.TruncatedNormal]*(3 + 1 + 5) + [tfp.distributions.VonMises]*5,
              'SC1_n_XYZ': [tfp.distributions.TruncatedNormal]*6*3,
              'SC1_n_BAT': [tfp.distributions.TruncatedNormal]*(3 + 6) + [tfp.distributions.VonMises]*6,
              'SC2_XYZ': [tfp.distributions.TruncatedNormal]*4*3,
              'SC2_BAT': [tfp.distributions.TruncatedNormal]*(2 + 4) + [tfp.distributions.VonMises]*4,
              'SC3_XYZ': [tfp.distributions.TruncatedNormal]*4*3,
              'SC3_BAT': [tfp.distributions.TruncatedNormal]*(2 + 4) + [tfp.distributions.VonMises]*4,
              'BB_c_XYZ': [tfp.distributions.TruncatedNormal]*7*3,
              'BB_c_BAT': [tfp.distributions.TruncatedNormal]*(5 + 7) + [tfp.distributions.VonMises]*7,
              'SC1_c_XYZ': [tfp.distributions.TruncatedNormal]*6*3,
              'SC1_c_BAT': [tfp.distributions.TruncatedNormal]*(3 + 6) + [tfp.distributions.VonMises]*6,
            }

bead_flow_domains = {'BB_n_XYZ': ( [[-10.0, 10.0]]*8*3,
                                   [[-10.0, 10.0]]*8*3 ),
                     'BB_n_BAT': ( [[-10.0, 10.0]]*3 + [[-np.pi, np.pi], [0.0, 1.0], [-np.pi, np.pi]] + [[0.0, 5.0]]*2 + [[0.0, np.pi]] + [[0.0, 5.0]] + [[0.0, np.pi]]*5 + [[-np.pi, np.pi]]*5,
                                   [[-10.0, 10.0]]*3 + [[-np.pi, np.pi], [0.0, np.pi], [-np.pi, np.pi]] + [[0.0, 5.0]]*2 + [[0.0, np.pi]] + [[0.0, 5.0]] + [[0.0, np.pi]]*5 + [[-np.pi, np.pi]]*5 ),
                     'SC1_n_XYZ': ( [[-10.0, 10.0]]*6*3,
                                  [[-10.0, 10.0]]*6*3 ),
                     'SC1_n_BAT': ( [[0.0, 5.0]]*3 + [[0.0, np.pi]]*6 + [[-np.pi, np.pi]]*6,
                                    [[0.0, 5.0]]*3 + [[0.0, np.pi]]*6 + [[-np.pi, np.pi]]*6 ),
                     'SC2_XYZ': ( [[-10.0, 10.0]]*4*3,
                                  [[-10.0, 10.0]]*4*3 ),
                     'SC2_BAT': ( [[0.0, 5.0]]*2 + [[0.0, np.pi]]*4 + [[-np.pi, np.pi]]*4,
                                  [[0.0, 5.0]]*2 + [[0.0, np.pi]]*4 + [[-np.pi, np.pi]]*4 ),
                     'SC3_XYZ': ( [[-10.0, 10.0]]*4*3,
                                  [[-10.0, 10.0]]*4*3 ),
                     'SC3_BAT': ( [[0.0, 5.0]]*2 + [[0.0, np.pi]]*4 + [[-np.pi, np.pi]]*4,
                                  [[0.0, 5.0]]*2 + [[0.0, np.pi]]*4 + [[-np.pi, np.pi]]*4 ),
                     'BB_c_XYZ': ( [[-10.0, 10.0]]*7*3,
                                   [[-10.0, 10.0]]*7*3 ),
                     'BB_c_BAT': ( [[0.0, 5.0]]*5 + [[0.0, np.pi]]*7 + [[-np.pi, np.pi]]*7,
                                   [[0.0, 5.0]]*5 + [[0.0, np.pi]]*7 + [[-np.pi, np.pi]]*7 ),
                     'SC1_c_XYZ': ( [[-10.0, 10.0]]*6*3,
                                  [[-10.0, 10.0]]*6*3 ),
                     'SC1_c_BAT': ( [[0.0, 5.0]]*3 + [[0.0, np.pi]]*6 + [[-np.pi, np.pi]]*6,
                                    [[0.0, 5.0]]*3 + [[0.0, np.pi]]*6 + [[-np.pi, np.pi]]*6 ),
            }

bead_embed = {'BB_n_XYZ': 50,
              'BB_n_BAT': 50,
              'SC1_n_XYZ': 30,
              'SC1_n_BAT': 30,
              'SC2_XYZ': 20,
              'SC2_BAT': 20,
              'SC3_XYZ': 20,
              'SC3_BAT': 20,
              'BB_c_XYZ': 50,
              'BB_c_BAT': 50,
              'SC1_c_XYZ': 30,
              'SC1_c_BAT': 30,
            }

bead_informed = {'BB_n_XYZ': True,
                 'BB_n_BAT': True,
                 'SC1_n_XYZ': True,
                 'SC1_n_BAT': True,
                 'SC2_XYZ': False,
                 'SC2_BAT': False,
                 'SC3_XYZ': False,
                 'SC3_BAT': False,
                 'BB_c_XYZ': True,
                 'BB_c_BAT': True,
                 'SC1_c_XYZ': True,
                 'SC1_c_BAT': True,
               }

# Also need masses so can remove COM with bijector for XYZ backmapping models
# Don't like hard-coding, but may work ok for this project
bead_atom_masses = {'BB_n_XYZ': [14.007, 1.008, 1.008, 12.011, 15.999, 12.011, 1.008, 1.008], 
                    'BB_n_BAT': None,
                    'SC1_n_XYZ': [12.011, 1.008, 1.008, 12.011, 12.011, 1.008],
                    'SC1_n_BAT': None,
                    'SC2_XYZ': [12.011, 1.008, 12.011, 1.008],
                    'SC2_BAT': None,
                    'SC3_XYZ': [12.011, 1.008, 12.011, 1.008],
                    'SC3_BAT': None,
                    'BB_c_XYZ': [14.007, 12.011, 15.999, 12.011, 1.008, 1.008, 15.999],
                    'BB_c_BAT': None,
                    'SC1_c_XYZ': [12.011, 1.008, 1.008, 12.011, 12.011, 1.008],
                    'SC1_c_BAT': None,
                   }


# ---------------------------------------------------------------------------
# Torsion recentering helpers
#
# Ring/planar dihedrals (the VonMises DOFs) pile at the +/-pi seam of the
# [-pi, pi] spline domain, where the RQS conditioner cannot smoothly shift a
# mode and torsion-torsion coupling is lost (SC2 torsion block retained ~55%
# vs ~100% for the angle block). Recentering each torsion by its circular mean
# relocates the mode to 0 (the interior of the spline), restoring the
# conditioner's ability to express coupling and relaxing the mild marginal
# under-dispersion. The shift is data-driven, saved once per bead next to the
# weights, applied to the TARGET during training and undone on the SAMPLES after
# prediction -- so the saved npz stays in the original BAT frame and nothing
# downstream (BAT->XYZ reconstruction, Cartesian RMSD figures) changes.
#
# Valid for UNIMODAL torsions straddling the seam (planar ring dihedrals at
# ~180 deg, where the circular mean lands at ~+/-pi). For genuinely MULTIMODAL
# torsions (backbone phi/psi, flexible chi in IDP ensembles) the circular mean
# can fall in a low-density well and recentering may split a mode across the new
# seam -- pass --recenter_torsions false for those beads and use periodic
# circular RQS splines instead.
# ---------------------------------------------------------------------------

def torsion_mask(bead_spec):
    """Boolean mask over a bead's DOFs selecting the VonMises (torsion) columns."""
    return np.array([d == tfp.distributions.VonMises for d in bead_dists[bead_spec]])


def circular_mean(angles):
    """Circular mean of each column of `angles` ([N, n_tor]) in radians, in (-pi, pi]."""
    return np.arctan2(np.sin(angles).mean(axis=0),
                      np.cos(angles).mean(axis=0)).astype('float32')


def make_com_removal_bijector(masses, dim=3):
    """
    Given a numpy array or list of masses of each atom, returns bijector that removes
    COM location of a set of coordinates assuming coordinates are in order:
    x1, y1, z1, x2, y2, z3, etc.
    (reshapable from N_batch x N_atoms*3 to N_batch x N_atoms x 3)
    dim is dimension (default 3 for 3D)
    """
    masses = np.array(masses)

    # Compute weights
    weights = masses / np.sum(masses)

    # Get number of atoms
    n_atoms = len(masses)

    # Build transformation matrix that will remove COM position
    single_atom_mat = np.zeros((dim, dim*n_atoms))
    for i in range(dim):
        single_atom_mat[i, i::dim] = weights

    mat = np.eye(dim*n_atoms) - np.tile(single_atom_mat, (n_atoms, 1))

    # Compute LU decomposition with Tensorflow
    lu, p = tf.linalg.lu(tf.cast(mat, tf.float32))

    # Create bijector
    bijector = tfp.bijectors.ScaleMatvecLU(lu, p)

    return bijector


def build_model(dists, flow_domains, bead_spec, embed_dim, use_normalizing_flow,
                informed_latent=True, masses=None, cutoff=10.0, num_particles=150, hidden_dim=100):
    """
    Defines a unified model that can switch between using bijectors or normalizing flows for decoding.

    Parameters:
    -----------
    dists : list
        List of base distributions that are used for decoding.
    flow_domains : list
        List of flow domains for transformations.
    bead_spec : str
        Specification of the bead type.
    embed_dim : int
        Dimensionality of the embedding space.
    use_normalizing_flow : bool, optional
        Whether to use normalizing flows (default is True).
    informed_latent : bool, optional
        Whether or not the latent distribution before the normalizing flow is informed by
        the embedding. (default True)
    masses : np.array-like
        Masses of atoms - if provided, will apply bijector
        to remove COM after flow (or just after distribution if no flow)
    cutoff : float, optional
        Cutoff distance for neighbor selection (default is 10.0).
    num_particles : int, optional
        Number of particles in the system (default is 150).
    hidden_dim : int, optional
        Size of the hidden layers (default is 100).

    Returns:
    --------
    model : vaemolsim.models.BackmappingOnly
        The final model object.
    """
    # Define distance-based embedding
    mask_dist = vaemolsim.mappings.DistanceSelection(cutoff, num_particles)
    particle_embed = vaemolsim.mappings.ParticleEmbedding(embed_dim, hidden_dim=hidden_dim, rot_eq=True)
    mask_and_embed = vaemolsim.mappings.LocalParticleDescriptors(mask_dist, particle_embed)

    if use_normalizing_flow.lower() == 'true':

        print("Using Normalized flow based model")
        print(f"use_normalizing_flow is: {use_normalizing_flow}")

        print("informed_latent is set to: %s"%informed_latent)

        if informed_latent:
            # Define parameter transforms to match up with domains
            # (only applicable for TruncatedNormal, but others will still work if done here)
            param_transforms = [vaemolsim.dists.make_param_transform(dist_class=dist, domain=dom)
                                for dist, dom in zip(dists, flow_domains[0])
                               ]
            # Define the base distribution
            latent_dist = vaemolsim.dists.IndependentBlockwise(len(dists), dists, param_transforms=param_transforms)
 
        else:
            # Define base distribution
            # Switched to make simple, not based on embedding
            # But does make it's construction more complicated
            # Need to ensure using relevant parameters in relevant domain
            # So set up for each distribution and flow domain specifically
            latent_p1 = []  # Will mostly be means
            latent_p2 = []  # Will mostly be scales or standard deviations
            for i in range(len(dists)):
                if dists[i] == tfp.distributions.Kumaraswamy:
                    latent_p1.append(1.0)
                    latent_p2.append(1.0)
                elif dists[i] == tfp.distributions.Normal or dists[i] == tfp.distributions.TruncatedNormal:
                    # First need to drop TruncatedNormal and just use Normal - ok because setting variance to domain
                    dists[i] = tfp.distributions.Normal
                    # Then set variance to domain so extremely unlikely to sample outside
                    this_domain = flow_domains[0][i]
                    this_mean = 0.5*(this_domain[0] + this_domain[1])
                    # std will be 1 for -10 to 10 domain and 0.25 for 0 to 5 domain
                    this_std = np.abs(this_domain[1] - this_domain[0]) / 20
                    latent_p1.append(this_mean)
                    latent_p2.append(this_std)
                else:
                    # Only catches VonMises for now
                    latent_p1.append(0.0)
                    latent_p2.append(1.0)

            latent_dist = tfp.layers.DistributionLambda(make_distribution_fn=lambda t:
                            tfp.distributions.Blockwise([d(p1*tf.ones((tf.shape(t)[0],)), p2*tf.ones((tf.shape(t)[0],)))
                                                 for d, p1, p2 in zip(dists, latent_p1, latent_p2)]
                                                 )
                                                )

        # Define flow-based decoder
        pre_transform = vaemolsim.flows.make_domain_transform(flow_domains[0], [0, 1], from_target=False)
        post_transform = vaemolsim.flows.make_domain_transform(flow_domains[1], [0, 1], from_target=True)

        if masses is not None:
            com_removal = make_com_removal_bijector(masses)
            bij_list = post_transform.bijectors
            # Insert first, which is last bijection
            bij_list.insert(0, com_removal)
            post_transform = tfp.bijectors.Chain(bijectors=bij_list)

        flow = vaemolsim.flows.RQSSplineMAF(
            num_blocks=3,  # Three RQS flows, middle with "random" ordering
            order_seed=42,  # Setting seed makes order deterministic (so can load weights)
            rqs_params={
                'bin_range': [0, 1],  # Mapping to and from this with transforms
                'num_bins': 20,
                'hidden_dim': hidden_dim,
                'conditional': True,
                'conditional_event_shape': embed_dim+9, # For rotation equivariance, add 9 to embed_dim
            },
            batch_norm=False,  # Batch norm messes with fixed domain for periodic flows
            before_flow_transform=pre_transform,
            after_flow_transform=post_transform,
        )
        decoder_dist = vaemolsim.dists.FlowedDistribution(flow, latent_dist)
        # Ensure flow is built
        _ = decoder_dist.flow(
            tf.ones([1, len(dists)]),
            conditional_input=tf.ones([1, embed_dim+9]) # For rotation equivariance, add 9 to embed_dim
        )

        if informed_latent:
            # Map embedding to distribution parameters
            map_embed_to_dist = vaemolsim.mappings.FCDeepNN(
                decoder_dist.params_size(),
                hidden_dim=hidden_dim,
                batch_norm=False,
            )

        else:
            # Directly provide embedding rather than mapping to initial parameters
            # So mapping function is identity
            map_embed_to_dist = tf.keras.layers.Identity()

    else:
        print("Using Standard model")

        # Define the base distribution
        latent_dist = vaemolsim.dists.IndependentBlockwise(len(dists), dists)

        # Define bijector-based decoder
        def scalefunc(domain, bead_spec):
            num_bounds = len(domain)
            scales = np.ones(num_bounds, dtype='float32')
            # Adjust scales based on the domain and required transformations
            if bead_spec == 'BB_n_BAT':
                scales[4] = np.pi  # Adjust the scale factor at index 4
            return scales
        
        scales = scalefunc(flow_domains[0], bead_spec)
        scale_bi = tfp.bijectors.Scale(scales)

        if masses is not None:
            com_removal = make_com_removal_bijector(masses)
            bi = tfp.bijectors.Chain(bijectors=[com_removal, scale_bi])
        else:
            bi = scale_bi

        decoder_dist = vaemolsim.dists.BijectedDistribution(bi, dist=latent_dist)

        # Map embedding to distribution parameters
        map_embed_to_dist = vaemolsim.mappings.FCDeepNN(
            decoder_dist.params_size(),
            hidden_dim=hidden_dim,
            batch_norm=False,
        )

    # Create decoder
    decoder = vaemolsim.models.MappingToDistribution(decoder_dist, mapping=map_embed_to_dist, name='decoder')

    # Combine embedding and decoder into the final model
    model = vaemolsim.models.BackmappingOnly(mask_and_embed, decoder)

    return model


def train_model(arg_list):
    """
    Creates and trains a model for a single CG bead in an FF molecule.
    """
    # Load in arguments
    parser = argparse.ArgumentParser(prog='train_and_analyze.train_model',
                                     description='Trains a decoding model based for a specified CG bead in FF',
                                     )
    parser.add_argument('bead_type', help='bead type can be BB_n, SC1_n, SC2, SC3, BB_c, or SC1_c')
    parser.add_argument('coord_system', help='coordinate system for decoding can be XYZ or BAT')
    parser.add_argument('--data', nargs='+', help='files containing training data')
    parser.add_argument('--use_normalizing_flow', choices=['true', 'false'], help='Specify whether to use normalized flow (true or false)')
    parser.add_argument('--recenter_torsions', choices=['true', 'false'], default='true',
                        help='Recenter torsion (VonMises) DOFs by their circular mean during training '
                             'so their mode sits at the interior of the spline (default true). '
                             'Set false for beads with multimodal torsions (e.g. backbone).')

    args = parser.parse_args(arg_list)

    if args.bead_type not in ['BB_n', 'SC1_n', 'SC2', 'SC3', 'BB_c', 'SC1_c']:
        raise ValueError('bead_type must be BB_n, SC1_n, SC2, SC3, BB_c, SC1_c but was %s'%args.bead_type)

    if args.coord_system not in ['XYZ', 'BAT']:
        raise ValueError('coord_system must be XYZ or BAT, but was %s'%args.coord_system)

    bead_spec = '%s_%s'%(args.bead_type, args.coord_system)

    # Read in data, randomly splitting based on .tfrecord files
    # Means will not be exactly 90/10, but will be close-ish
    train_files = []
    val_files = []
    for i, f in enumerate(args.data):
        if i % 10 == 0:
            val_files.append(f)
        else:
            train_files.append(f)
    # Randomize order of training files
    train_rng = np.random.default_rng()
    train_rng.shuffle(train_files) # Shuffles in place
    train_dset = tf_data_io.read_dataset(train_files, 38)
    val_dset = tf_data_io.read_dataset(val_files, 38)

    # Should shuffle and batch training dataset (prefetch added after optional recentering)
    # For validation, just batch (prefetch added after optional recentering)
    train_dset = train_dset.shuffle(10000, reshuffle_each_iteration=True).repeat().ragged_batch(64, drop_remainder=True)
    val_dset = val_dset.ragged_batch(64)

    # --- Torsion recentering -------------------------------------------------
    # Only torsion (VonMises) columns are shifted, by their data-driven circular
    # mean, so their mode lands at 0 inside the spline domain. Bonds/angles and
    # any bead without torsions are untouched (mask is all-False -> no-op). The
    # shift is saved next to the weights for the analysis step to undo.
    if args.recenter_torsions == 'true':
        tmask = torsion_mask(bead_spec)

        # Circular mean of torsions from a finite scan of the (still-unmapped) val set
        if tmask.any():
            tor_vals = []
            for _, tgt in iter(val_dset):
                tor_vals.append(tgt.numpy()[:, tmask])
            cmean = circular_mean(np.vstack(tor_vals))
        else:
            cmean = np.zeros(0, dtype='float32')

        os.makedirs('%s_decoder'%bead_spec, exist_ok=True)
        shift_save_path = os.path.join('%s_decoder'%bead_spec, '%s_tor_shift.npy'%bead_spec)
        np.save(shift_save_path, cmean)
        print('Recentering %d torsion DOF(s) for %s; circular means (rad): %s -> saved %s'
              % (int(tmask.sum()), bead_spec, np.array2string(cmean, precision=3), shift_save_path))

        # Dense shift vector over all DOFs (zeros on non-torsion columns)
        shift_full = np.zeros(len(tmask), dtype='float32')
        shift_full[tmask] = cmean
        tmask_row = tf.constant(tmask.reshape(1, -1))            # [1, n_dof] bool
        shift_row = tf.constant(shift_full.reshape(1, -1))       # [1, n_dof] float32

        def recenter(inp, target):
            # Wrap (target - shift) back into [-pi, pi]; apply only on torsion columns
            wrapped = tf.math.floormod(target - shift_row + np.pi, 2.0*np.pi) - np.pi
            return inp, tf.where(tmask_row, wrapped, target)

        train_dset = train_dset.map(recenter, num_parallel_calls=tf.data.AUTOTUNE)
        val_dset = val_dset.map(recenter, num_parallel_calls=tf.data.AUTOTUNE)
    else:
        # Remove any stale shift so the analysis step does not un-recenter by mistake
        stale_shift = os.path.join('%s_decoder'%bead_spec, '%s_tor_shift.npy'%bead_spec)
        if os.path.exists(stale_shift):
            os.remove(stale_shift)
        print('Torsion recentering disabled for %s (--recenter_torsions false).'%bead_spec)
    # -------------------------------------------------------------------------

    # Set up prefetching now that any recentering map is in place
    train_dset = train_dset.prefetch(tf.data.AUTOTUNE)
    val_dset = val_dset.prefetch(tf.data.AUTOTUNE)

    # Use normalized flow based on the argument passed
    use_normalizing_flow = args.use_normalizing_flow

    model = build_model(bead_dists[bead_spec],
                        bead_flow_domains[bead_spec],
                        bead_spec,
                        bead_embed[bead_spec],
                        use_normalizing_flow,
                        informed_latent=bead_informed[bead_spec],
                        masses=bead_atom_masses[bead_spec],
                       )

    # Set optimizer and compile
    model.compile(tf.keras.optimizers.Adam(),
                  loss=vaemolsim.losses.LogProbLoss(),
                 )

    # Any callbacks needed?
    callback_list = [tf.keras.callbacks.ModelCheckpoint(os.path.join('%s_decoder'%bead_spec, '%s_weights.ckpt'%bead_spec),
                                                        monitor='val_loss',
                                                        mode='min',
                                                        save_best_only=True, 
                                                        save_weights_only=True
                                                       ),
                     tf.keras.callbacks.TerminateOnNaN(),
                    ]

    # Fit the model (assume max of 240,000 samples with batch size of 64)
    history = model.fit(train_dset, epochs=100, validation_data=val_dset, steps_per_epoch=3375, verbose=2, callbacks=callback_list)

    print(model.summary())

    # Save history
    np.savez(os.path.join('%s_history.npz'%bead_spec), **history.history)


def analyze_single_model(arg_list):
    """
    Analyzes model for a single CG bead in an FF molecule.
    """
    # Load in arguments
    parser = argparse.ArgumentParser(prog='train_and_analyze.analyze_single_model',
                                     description='Trains a decoding model based for a specified CG bead in FF',
                                     )
    parser.add_argument('bead_type', help='bead type can be BB_n, SC1_n, SC2, SC3, BB_c, or SC1_c')
    parser.add_argument('coord_system', help='coordinate system for decoding can be XYZ or BAT')
    parser.add_argument('--model_ckpt', '-m', help='where model checkpoint is saved - should end in .ckpt')
    parser.add_argument('--data', nargs='+', help='files containing training data')

    parser.add_argument('--use_normalizing_flow', choices=['true', 'false'], help='Specify if the normalized flow is used (true or false)')

    args = parser.parse_args(arg_list)

    # Read in data
    dset = tf_data_io.read_dataset(args.data, 38)
    dset = dset.ragged_batch(64).prefetch(tf.data.AUTOTUNE)

    # Create a model
    bead_spec = '%s_%s'%(args.bead_type, args.coord_system)
    use_normalizing_flow = args.use_normalizing_flow

    model = build_model(bead_dists[bead_spec],
                        bead_flow_domains[bead_spec],
                        bead_spec,
                        bead_embed[bead_spec],
                        use_normalizing_flow,
                        informed_latent=bead_informed[bead_spec],
                        masses=bead_atom_masses[bead_spec],
                       )

    # Compile and pass data to build
    model.compile(tf.keras.optimizers.Adam(),
                  loss=vaemolsim.losses.LogProbLoss(),
                 )
    build_data = next(iter(dset))[0]
    _ = model(build_data)

    # Load weights
    model.load_weights(args.model_ckpt).expect_partial()

    # Predict for full dataset
    # Means will pass in inputs to create probability distributions, then draw an AA sample
    # (in the specified coordinate system)
    samples = model.predict(dset, verbose=2)

    # --- Undo torsion recentering --------------------------------------------
    # If this bead was trained with recentering, a per-bead shift was saved next
    # to the weights. Add it back to the torsion columns and wrap to [-pi, pi] so
    # the saved samples are in the original BAT frame, matching the targets and
    # everything downstream (BAT->XYZ, RMSD). If no shift file exists, the model
    # was trained without recentering and the samples are left untouched.
    shift_candidates = [
        os.path.join(os.path.dirname(args.model_ckpt) if args.model_ckpt else '', '%s_tor_shift.npy'%bead_spec),
        os.path.join('%s_decoder'%bead_spec, '%s_tor_shift.npy'%bead_spec),
    ]
    shift_path = next((p for p in shift_candidates if p and os.path.exists(p)), None)
    if shift_path is not None:
        tmask = torsion_mask(bead_spec)
        cmean = np.load(shift_path)
        if tmask.any() and cmean.size > 0:
            tor = samples[:, tmask] + cmean
            samples[:, tmask] = (tor + np.pi) % (2.0*np.pi) - np.pi
            print('Un-recentered %d torsion DOF(s) for %s using shift from %s.'
                  % (int(tmask.sum()), bead_spec, shift_path))
    else:
        print('No torsion shift found for %s; samples assumed already in original frame.'%bead_spec)
    # -------------------------------------------------------------------------

    # Extract only targets for comparison
    targets = []
    for (inputs, target) in iter(dset):
        targets.append(target.numpy())
    targets = np.vstack(targets)

    # Save samples and targets in npz format
    np.savez('%s_samples_targets.npz'%bead_spec,
             samples=samples,
             targets=targets,
            )


if __name__ == '__main__':
    if sys.argv[1] == 'train':
        train_model(sys.argv[2:])
    elif sys.argv[1] == 'analyze_single':
        analyze_single_model(sys.argv[2:])
    else:
        print("Argumnent \'%s\' not recognized. For the first argument, supply either \'train\' or \'analyze_single\'."%sys.argv[1])
