
import numpy as np
import tensorflow as tf
import vaemolsim

import train_and_analyze
import prep_inputs



class MolBackmappingXYZ(tf.Module):
    """
    Combines CG bead backmapping models in specific sequence for backmapping a whole molecule.

    Specific to models backmapping XYZ coordinates.
    """

    def __init__(self, use_normalizing_flow, model_kwargs, model_dir='./'):
        """
        Initializes full, sequential backmapping model for an FF molecule.
        """
        
        # Start by loading models necessary for backmapping
        # Data to build will be same for all models (since one-hot encoding same)
        # Should be able to automate this process for list of models
        # Or provide tool to first compile and build models for specific cases
        # then generic "sequential model" for performing backmappings sequentially
        # At some point, even automated for any molecule with trained CG beads
        build_data = (tf.zeros((1, 3), dtype=tf.float32),
                      tf.ones((1, 1, 3), dtype=tf.float32),
                      tf.reshape(tf.cast(tf.range(37) < 1, tf.float32), (1, 1, -1)),
                     )

        BB_c = train_and_analyze.build_model(train_and_analyze.bead_dists['BB_c_XYZ'],
                                             train_and_analyze.bead_flow_domains['BB_c_XYZ'],
                                             'BB_c_XYZ',
                                             train_and_analyze.bead_embed['BB_c_XYZ'],
                                             use_normalizing_flow,
                                            )
        BB_c.compile(tf.keras.optimizers.Adam(),
                     loss=vaemolsim.losses.LogProbLoss(),
                    )
        _ = BB_c(build_data)

        SC1 = train_and_analyze.build_model(train_and_analyze.bead_dists['SC1_XYZ'],
                                            train_and_analyze.bead_flow_domains['SC1_XYZ'],
                                            'SC1_XYZ',
                                            train_and_analyze.bead_embed['SC1_XYZ'],
                                            use_normalizing_flow,
                                           )
        SC1.compile(tf.keras.optimizers.Adam(),
                    loss=vaemolsim.losses.LogProbLoss(),
                   )
        _ = SC1(build_data)

        SC2 = train_and_analyze.build_model(train_and_analyze.bead_dists['SC2_XYZ'],
                                            train_and_analyze.bead_flow_domains['SC2_XYZ'],
                                            'SC2_XYZ',
                                            train_and_analyze.bead_embed['SC2_XYZ'],
                                            use_normalizing_flow,
                                           )
        SC2.compile(tf.keras.optimizers.Adam(),
                    loss=vaemolsim.losses.LogProbLoss(),
        _ = SC2(build_data)

        SC3 = train_and_analyze.build_model(train_and_analyze.bead_dists['SC3_XYZ'],
                                            train_and_analyze.bead_flow_domains['SC3_XYZ'],
                                            'SC3_XYZ',
                                            train_and_analyze.bead_embed['SC3_XYZ'],
                                            use_normalizing_flow,
                                           )
        SC3.compile(tf.keras.optimizers.Adam(),
                    loss=vaemolsim.losses.LogProbLoss(),
        _ = SC3(build_data)

        BB_n = train_and_analyze.build_model(train_and_analyze.bead_dists['BB_n_XYZ'],
                                             train_and_analyze.bead_flow_domains['BB_n_XYZ'],
                                             'BB_n_XYZ',
                                             train_and_analyze.bead_embed['BB_n_XYZ'],
                                             use_normalizing_flow,
                                            )
        BB_n.compile(tf.keras.optimizers.Adam(),
                     loss=vaemolsim.losses.LogProbLoss(),
                    )
        _ = BB_n(build_data)

        # Need to create list specifying order of sequence for backmapping
        self.model_sequence = [BB_c, SC1, SC2, SC3, BB_n, SC1, SC2, SC3]

        # Still need to gather single-molecule AA one-hot, CG one-hot,
        # the AA one-hot associated with each CG bead, and the atom indices
        # to re-order the backmapped atoms to correspond to the PDB reference structure
        # Most of this should be available from prep_inputs.py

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
        cg_config = tf.ensure_shape(cg_config, [None, self.one_hot_cg.shape[0], 3])
        batch_shape = tf.shape(cg_config)[0]

        # Need to tile the one-hot indicators to match the input cg configuration
        cg_one_hot = tf.tile(tf.expand_dims(tf.cast(self.one_hot_cg, tf.float32), axis=0), (batch_shape, 1, 1))

        # Need to keep track of decoded atoms, decoded one-hot, and decoded probabilities
        decoded_coords = tf.TensorArray(tf.float32, size=0, dynamic_size=True,
                                        clear_after_read=False, infer_shape=False)
        decoded_one_hot = tf.TensorArray(tf.float32, size=0, dynamic_size=True,
                                         clear_after_read=False, infer_shape=False)
        decoded_probs = tf.TensorArray(tf.float32, size=(self.num_uncond + self.num_cond),
                                       clear_after_read=False, infer_shape=True)

        # Loop over CG beads and decode
        for i, bead in enumerate(self.model_sequence):

            # Add coordinates and one-hot encodings decoded up to this point to CG configuration
            if decoded_coords.size() != 0:
                current_decoded = tf.transpose(decoded_coords.concat(), perm=[1, 0, 2])
                this_config = tf.concat([cg_config, current_decoded], axis=1)
                current_one_hot = tf.transpose(decoded_one_hot.concat(), perm=[1, 0, 2])
                this_one_hot = tf.concat([cg_one_hot, current_one_hot], axis=1)
            else:
                this_config = cg_config
                this_one_hot = cg_one_hot

            # Grab reference sidechain location to decode
            this_ref = cg_config[:, i, :]

            # Collect input
            this_input = (this_ref, this_config, this_one_hot)
        
            # Apply decoding model
            dist = bead(this_input)
            sample = dist.sample()
            prob = dist.log_prob(sample)

            # Add to decoded information
            decoded_probs = decoded_probs.write(i, prob)
            decoded_coords = decoded_coords.write(i, tf.transpose(sample_xyz, perm=[1, 0, 2]))
            # Get one-hot encoding for this set of decoded atoms
            one_hot = tf.tile(tf.expand_dims(tf.cast(self.internal_aa_one_hot[i], tf.float32), axis=0), (batch_shape, 1, 1))
            decoded_one_hot = decoded_one_hot.write(i, tf.transpose(one_hot, perm=[1, 0, 2]))

        # Finally, need to stitch the configuration back together
        decoded_configs = tf.transpose(decoded_coords.concat(), perm=[1, 0, 2])
        decoded_configs = tf.gather(decoded_configs, self.sort_inds, axis=1)

        # Sum over log probabilities (for each decoding model)
        decoded_probs = tf.math.reduce_sum(decoded_probs.stack(), axis=0)

        # Close decoded_one_hot and mark as used to avoid error in eager execution mode
        decoded_one_hot = decoded_one_hot.close()

        return decoded_configs, decoded_probs



