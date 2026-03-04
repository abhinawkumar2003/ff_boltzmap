import sys, os
import argparse
import pickle
import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
import vaemolsim
import tf_data_io
from coord_transforms import get_h_bond_info, fill_in_h_bonds, xyz_from_bat_numpy


def build_model(bat_obj, n_latent=2):
    """
    Defines a VAE model to predict low-dimensional and atomistic representations of diphenylalanine.

    Parameters:
    -----------
    bat_obj : MDAnalysis BAT object
        The BAT object defining the internal coordinate representation of the molecule.
    n_latent : int (default 2)
        Dimensionality of the latent (or CG) dimension

    Returns:
    --------
    model : vaemolsim.models.VAE
        The final model object.
    """
    # Gather information about the molecule
    h_inds, non_h_inds, hbond_lengths = get_h_bond_info(bat_obj)
    # Above does not include two bonds and angles involving root atoms, but want to do that here
    # Note that an H will never serve as a root atom
    h_inds = [ind + 3 for ind in h_inds]
    non_h_inds = [0, 1, 2] + [ind + 3 for ind in non_h_inds]
    # Exclude modeling of bonded degrees of freedom involving hydrogens because will be fixed length
    n_dofs = len(non_h_inds)
    n_torsions = len(bat_obj._torsions)
    non_torsion_inds = np.arange(n_dofs)[:-n_torsions]
    periodic_dofs = np.ones(n_dofs, dtype='bool')
    periodic_dofs[non_torsion_inds] = False
    periodic_dofs = periodic_dofs.tolist()

    # Define encoding
    # Use independent von Mises distributions to allow periodic degrees of freedom
    # Apparently have NaN issue with using classes that inherit DistributionLambda
    # NaNs occur for all weights of first neural net layer of encoder mapping after random amount of training
    # Don't seem to get NaNs when instead use IndependentBlockwise
    # Doesn't use concretization, so maybe that's it?
    # But does run slower... maybe need tf.map instead of for loop to create distributions
    # Do still see larger spikes in validation loss at large numbers of epochs
    # That is ok since training loss stays stable, so only indicates overfitting
    # encoder_dist = vaemolsim.dists.IndependentVonMises(event_shape=n_latent)
    encoder_dist = vaemolsim.dists.IndependentBlockwise(n_latent, tfp.distributions.Normal)
    # Create mapping 
    encoder_mapping = vaemolsim.mappings.FCDeepNN(encoder_dist.params_size(),
                                                  hidden_dim=[400, 600, 600, 400],
                                                  periodic_dofs=periodic_dofs,
                                                  batch_norm=True,
                                                 )
    _ = encoder_mapping(tf.ones((5, n_dofs))) # Build mapping
    encoder = vaemolsim.models.MappingToDistribution(encoder_dist, mapping=encoder_mapping, name='encoder')

    # Define prior
    # Remember operating on von Mises distributions for encoding, so do same with prior
    prior_flow = vaemolsim.flows.RQSSplineRealNVP(
                    num_blocks=6, 
                    rqs_params={'bin_range': [-10.0, 10.0],
                                'num_bins': 20, 
                                'hidden_dim': 50, 
                    },
    )
    _ = prior_flow(tf.ones((5, n_latent))) # Build prior flow
    prior_latent = tfp.layers.DistributionLambda(
                    make_distribution_fn=lambda t: tfp.distributions.Independent(
                            # tfp.distributions.VonMises(loc=tf.zeros((tf.shape(t)[0], n_latent)),
                            # concentration=tf.ones((tf.shape(t)[0], n_latent))
                            # ),
                            tfp.distributions.Normal(loc=tf.zeros((tf.shape(t)[0], n_latent)),
                            scale=tf.ones((tf.shape(t)[0], n_latent))
                            ),
                        reinterpreted_batch_ndims=1)
    )
    prior_dist = vaemolsim.dists.FlowedDistribution(prior_flow, prior_latent, name='prior')

    # Define decoding
    decoder_base_types = [tfp.distributions.Normal] * (n_dofs - n_torsions) + [tfp.distributions.VonMises] * (n_torsions)
    decoder_base_dist = vaemolsim.dists.IndependentBlockwise(n_dofs, decoder_base_types)
    before_trans = vaemolsim.flows.make_domain_transform([[-10.0, 10.0]] * (n_dofs - n_torsions)
                                                         + [[-np.pi, np.pi]] * n_torsions,
                                                         [0.0, 1.0],
                                                         from_target=False,
                                                         )
    after_trans = vaemolsim.flows.make_domain_transform([[0.0, 5.0]] * 2 # root bonds
                                                         + [[0.0, np.pi]] # root angle
                                                         + [[0.0, 5.0]] * (n_dofs - 3 - 2*n_torsions) # bonds
                                                         + [[0.0, np.pi]] * (n_torsions) # angles
                                                         + [[-np.pi, np.pi]] * (n_torsions), # torsions
                                                         [0.0, 1.0],
                                                         from_target=True,
                                                         )
    decoder_flow = vaemolsim.flows.RQSSplineMAF(num_blocks=3,
                                        order_seed=42,
                                        rqs_params={'bin_range': [0.0, 1.0],
                                                    'num_bins': 20,
                                                    'hidden_dim': 100,
                                                    'conditional': True,
                                                    'conditional_event_shape': n_latent,
                                                    },
                                        before_flow_transform=before_trans,
                                        after_flow_transform=after_trans,
                                        )
    decoder_dist = vaemolsim.dists.FlowedDistribution(decoder_flow, decoder_base_dist)
    _ = decoder_dist.flow(tf.ones((5, n_dofs)), conditional_input=tf.ones((5, n_latent))) # Build decoder flow
    decoder_mapping = vaemolsim.mappings.FCDeepNN(decoder_dist.params_size(),
                                                  hidden_dim=[400, 600, 400],
                                                  periodic_dofs=False,
                                                  batch_norm=True,
                                                 )
    _ = decoder_mapping(tf.ones((5, n_latent))) # Build mapping
    decoder = vaemolsim.models.MappingToDistribution(decoder_dist, mapping=decoder_mapping, name='decoder')

    # Combine into full model
    model = vaemolsim.models.VAE(encoder, decoder, prior_dist)

    return model


def train_model(arg_list):
    """
    Creates and trains a VAE model for a single FF.
    """
    # Load in arguments
    parser = argparse.ArgumentParser(prog='vae_train_analyze.train_model',
                                     description='Trains a VAE for a single FF molecule',
                                     )
    parser.add_argument('bat_obj_file', help='location of MDAnalysis BAT object to load')
    parser.add_argument('data_file', help='file containing training data (raw BAT data for each frame as .npy format)')

    args = parser.parse_args(arg_list)

    # Read in data
    data = np.load(args.data_file)

    # Read in BAT object
    with open(args.bat_obj_file, 'rb') as f:
        bat_obj = pickle.load(f)

    # Get information on molecule
    h_inds, non_h_inds, hbond_lengths = get_h_bond_info(bat_obj)
    # Above does not include two bonds and angles involving root atoms, but want to do that here
    # Note that an H will never serve as a root atom
    h_inds = [ind + 3 for ind in h_inds]
    non_h_inds = [0, 1, 2] + [ind + 3 for ind in non_h_inds]
    
    # Adjust data to exclude global translation and rotation, as well as rigid bonds involving hydrogens
    data = data[:, 6:][:, non_h_inds]

    # Build model
    model = build_model(bat_obj)

    # Set optimizer and compile
    model.compile(tf.keras.optimizers.Adam(),
                  loss=vaemolsim.losses.LogProbLoss()
                  )

    # Set up callbacks
    callback_list = [tf.keras.callbacks.ModelCheckpoint('ff_vae_model/ff_vae_weights.ckpt',
                                                        monitor='val_loss',
                                                        model='min',
                                                        save_best_only=True,
                                                        save_weights_only=True,
                                                        ),
                     # tf.keras.callbacks.TerminateOnNaN(),
                     ]

    # Fit the model
    history = model.fit(x=data, y=data, epochs=200, verbose=2, callbacks=callback_list,
                        batch_size=128, validation_split=0.1, shuffle=True,
                       )

    print(model.summary())

    # Save history
    np.savez('ff_vae_history.npz', **history.history)


def analyze_model(arg_list):
    """
    Analyzes VAE model of a single FF molecule.
    """
    # Load in arguments
    parser = argparse.ArgumentParser(prog='vae_train_analyze.analyze_model',
                                     description='Analyzes a VAE model trained for a single FF molecule',
                                     )
    parser.add_argument('bat_obj_file', help='location of MDAnalysis BAT object to load')
    parser.add_argument('data_file', help='file containing training data (raw BAT data for each frame as .npy format)')
    parser.add_argument('model_ckpt', help='where model checkpoint is saved - should end in .ckpt')

    args = parser.parse_args(arg_list)

    # Read in data
    data = np.load(args.data_file)

    # Read in BAT object
    with open(args.bat_obj_file, 'rb') as f:
        bat_obj = pickle.load(f)

    # Get information on molecule
    h_inds, non_h_inds, hbond_lengths = get_h_bond_info(bat_obj)
    # Above does not include two bonds and angles involving root atoms, but want to do that here
    # Note that an H will never serve as a root atom
    h_inds = [ind + 3 for ind in h_inds]
    non_h_inds = [0, 1, 2] + [ind + 3 for ind in non_h_inds]
    n_torsions = len(bat_obj._torsions)
    
    # Adjust data to exclude global translation and rotation, as well as rigid bonds involving hydrogens
    data = data[:, 6:][:, non_h_inds]

    # Build model
    model = build_model(bat_obj)

    # Set optimizer and compile
    model.compile(tf.keras.optimizers.Adam(),
                  loss=vaemolsim.losses.LogProbLoss()
                  )

    # Finish building model
    _ = model(data[:2, :])

    # Load weights
    model.load_weights(args.model_ckpt).expect_partial()

    # Evaluate over full dataset
    eval_loss = model.evaluate(data, data, batch_size=128, verbose=2)
    print("\nModel evaluation loss info: ")
    print(eval_loss, "\n")

    # Sample many configurations using model
    # Make sure to include log probabilities to use for reweighting
    n_samples = 1000000
    n_chunk = 500
    cg_sample = []
    cg_logprobs = []
    aa_sample = []
    aa_logprobs = []
    encode_logprobs = []
    for i in range(n_samples // n_chunk):
        print("Sample %i..."%i)
        this_cg_sample, this_cg_logprob = model.prior(tf.ones((n_chunk, 1))).experimental_sample_and_log_prob()
        this_aa_sample, this_aa_logprob = model.decoder(this_cg_sample).experimental_sample_and_log_prob()
        this_encode_logprob = model.encoder(this_aa_sample).log_prob(this_cg_sample)
        cg_sample.append(this_cg_sample.numpy())
        cg_logprobs.append(this_cg_logprob.numpy())
        aa_sample.append(this_aa_sample.numpy())
        aa_logprobs.append(this_aa_logprob.numpy())
        encode_logprobs.append(this_encode_logprob.numpy())
    
    # Clean up samples
    cg_sample = np.concatenate(cg_sample, axis=0)
    cg_logprobs = np.hstack(cg_logprobs)
    aa_sample = np.concatenate(aa_sample, axis=0)
    aa_logprobs = np.hstack(aa_logprobs)
    encode_logprobs = np.hstack(encode_logprobs)

    # Add in global translation and rotation and convert back to XYZ
    # After first adding bond lengths back for rigid bonds involving hydrogens
    full_aa_sample = fill_in_h_bonds(aa_sample, h_inds, non_h_inds, hbond_lengths)
    # Setting translational coordinates to origin and rotational with zeros except polar angle of 90 degrees
    # (issues with log of Jacobian determinant if polar angle is exactly zero)
    trans_rot = np.tile([[0.0, 0.0, 0.0, 0.0, np.pi/2, 0.0]], (n_samples, 1))
    full_aa_sample = np.concatenate([trans_rot, full_aa_sample], axis=1)
    # Convert to XYZ
    full_xyz_sample = xyz_from_bat_numpy(full_aa_sample, bat_obj)

    # Add log-determinant of Jacobian from BAT to XYZ to AA log probabilities (for XYZ coordinates)
    log_det_jac = full_aa_sample[:, 9:(9+n_torsions)]**2 * np.sin(full_aa_sample[:, (9+n_torsions):(9+2*n_torsions)])
    log_det_jac = np.sum(np.log(log_det_jac), axis=1)
    # 2nd root atom
    log_det_jac += np.log((full_aa_sample[:, 6]**2) * np.sin(full_aa_sample[:, 4]))
    # 3rd root atom
    log_det_jac += np.log((full_aa_sample[:, 7]**2) * np.sin(full_aa_sample[:, 8]))
    xyz_logprobs = aa_logprobs - log_det_jac

    # Save samples and log probabilities
    np.savez('vae_samples_logprobs.npz',
             cg_sample=cg_sample,
             partial_bat_sample=aa_sample,
             full_bat_sample=full_aa_sample,
             xyz_sample=full_xyz_sample,
             cg_logprobs=cg_logprobs,
             partial_bat_logprobs=aa_logprobs,
             xyz_logprobs=xyz_logprobs,
             cg_given_aa_logprobs=encode_logprobs,
            )


if __name__ == '__main__':
    if sys.argv[1] == 'train':
        train_model(sys.argv[2:])
    elif sys.argv[1] == 'analyze':
        analyze_model(sys.argv[2:])
    else:
        print("Argumnent \'%s\' not recognized. For the first argument, supply either \'train\' or \'analyze\'."%sys.argv[1])

