"""
Trains a normalizing flow model (Boltzmann Generator) for the CG representation from an all-atom trajectory.
"""
import sys, os
import pickle
import argparse

import numpy as np

import tensorflow as tf
import tensorflow_probability as tfp

import vaemolsim

import parmed as pmd
import MDAnalysis as mda
from MDAnalysis.analysis.bat import BAT


def build_flow_model(n_beads=8, hidden_dim=100):
    """
    Defines the model to be used for effectively learning to sample a CG system
    """

    # Define starting distribution - will be static as standard normals and standard VonMises
    # Will exclude first 6 DoFs in BAT coordinates (rigid translation and rotation) but include the first two bonds and angle 
    # of the root beads, which adds 3 degrees of freedom to the normal distributions
    latent_dist = tfp.layers.DistributionLambda(make_distribution_fn=lambda t: tfp.distributions.Blockwise(
        [tfp.distributions.Normal(loc=tf.zeros((tf.shape(t)[0],)),
                                  scale=tf.ones((tf.shape(t)[0],)))] * (3 + 2 * (n_beads - 3))
        + [tfp.distributions.VonMises(loc=tf.zeros((tf.shape(t)[0],)),
                                  concentration=tf.ones((tf.shape(t)[0],)))] * (n_beads - 3))
        )

    # Define the flow domains
    before_trans = vaemolsim.flows.make_domain_transform([[-10.0, 10.0]] * (3 + 2 * (n_beads - 3))
                                                         + [[-np.pi, np.pi]] * (n_beads - 3),
                                                         [0.0, 1.0],
                                                         from_target=False,
                                                         )
    after_trans = vaemolsim.flows.make_domain_transform([[0.0, 5.0]] * 2 # root bonds
                                                         + [[0.0, np.pi]] # root angle
                                                         + [[0.0, 5.0]] * (n_beads - 3) # bonds
                                                         + [[0.0, np.pi]] * (n_beads - 3) # angles
                                                         + [[-np.pi, np.pi]] * (n_beads - 3), # torsions
                                                         [0.0, 1.0],
                                                         from_target=True,
                                                         )
    flow = vaemolsim.flows.RQSSplineMAF(num_blocks=5,
                                        order_seed=42,
                                        rqs_params={'bin_range': [0.0, 1.0],
                                                    'num_bins': 20,
                                                    'hidden_dim': hidden_dim,
                                                    'conditional': False},
                                        batch_norm=False,
                                        before_flow_transform=before_trans,
                                        after_flow_transform=after_trans,
                                        )
    model = vaemolsim.models.FlowModel(flow, latent_dist)
    _ = model.flowed_dist.flow(tf.ones([1, 3 + (n_beads - 3) * 3])) # Build flow

    return model


def train_flow_model(train_data_file, save_dir='./'):
    """
    Loads training data, creates and trains a flow model for CG configurations
    """
    out_name = 'FF_CG_flow'

    # Load in training data
    raw_dat = np.load(train_data_file)

    # Exclude rigid-body translational and rotational degrees of freedom
    train_data = raw_dat[:, 6:]

    # Build model
    model = build_flow_model()

    # Set optimizer and compile
    model.compile(tf.keras.optimizers.Adam(),
                  loss=vaemolsim.losses.LogProbLoss()
                  )

    # Set up callbacks
    callback_list = [tf.keras.callbacks.ModelCheckpoint(os.path.join(save_dir, out_name, '%s_weights.ckpt'%out_name),
                                                        monitor='val_loss',
                                                        model='min',
                                                        save_best_only=True,
                                                        save_weights_only=True,
                                                        ),
                     tf.keras.callbacks.TerminateOnNaN(),
                     ]

    # Fit the model
    history = model.fit(x=train_data, y=train_data, epochs=100, verbose=2, callbacks=callback_list,
                        batch_size=256, validation_split=0.1, shuffle=True,
                       )

    print(model.summary())

    # Save history
    np.savez(os.path.join(save_dir, '%s_history.npz'%out_name), **history.history)


def sample_flow_model(model_ckpt, save_dir='./', n_samples=1000):
    """
    Draw a CG sample from a trained flow model.
    """
    out_name = 'FF_CG_flow'
   
    # Build the model
    model = build_flow_model()

    # Compile
    model.compile(tf.keras.optimizers.Adam(),
                  loss=vaemolsim.losses.LogProbLoss()
                  )

    # Create fake input for predict method, which will sample from flow model
    inputs = tf.ones((n_samples, 3 + (8 - 3) * 3))

    # Build and load weights
    _ = model(inputs[:2])
    model.load_weights(model_ckpt).expect_partial()
    
    # Run predict step to generate samples
    samples = model.predict(inputs, batch_size=256, verbose=2)
    if isinstance(samples, tf.Tensor):
        samples = samples.numpy()

    # Run evaluate on samples to get negative log-probabilities
    # Do in batches to avoid memory errors
    n_chunk = 100
    log_probs = []
    for i in range(0, samples.shape[0], n_chunk):
        log_probs.append(model.flowed_dist(inputs[i:i+n_chunk, :]).log_prob(samples[i:i+n_chunk, :]))

    # Put all log-probabilites together
    log_probs = np.hstack(log_probs)

    # Save log-probabilities
    np.save('log_probs_%s.npy'%out_name, log_probs)

    # Save just BAT samples
    np.save('gen_BAT_%s.npy'%out_name, samples)


def main_train(arg_list):
    """
    Builds and trains model after loading training data.
    """
    parser = argparse.ArgumentParser(prog='CG_flow.py train',
                                     description='Trains flow model for CG BAT coordinates from all-atom trajectory'
                                     )
    parser.add_argument('train_data_file', help='npy file containing data')
    parser.add_argument('--save_dir', '-s', default='./', help='directory to save outputs to')

    args = parser.parse_args(arg_list)

    train_flow_model(args.train_data_file,
                     save_dir=args.save_dir,
                    )

def main_sample(arg_list):
    """
    Samples a CG trajectory from a trained model
    """
    parser = argparse.ArgumentParser(prog='CG_flow.py sample',
                                     description='Loads a trained model and samples from it'
                                     )
    parser.add_argument('model_ckpt', help='model checkpoint file name')
    parser.add_argument('--save_dir', '-s', default='./', help='directory to save outputs to')
    parser.add_argument('--n_samples', '-n', type=int, default=100000, help='number of samples to draw')

    args = parser.parse_args(arg_list)

    sample_flow_model(args.model_ckpt,
                     save_dir=args.save_dir,
                     n_samples=args.n_samples,
                    )


if __name__ == '__main__':
    if sys.argv[1] == 'train':
        main_train(sys.argv[2:])
    elif sys.argv[1] == 'sample':
        main_sample(sys.argv[2:])
    else:
        print("Argument \'%s\' not recognized. For the first argument select \'train\' or \'sample\'."%sys.argv[1])
