"""
Defines routines for generating training inputs and reading that data for training.
"""

import numpy as np
import tensorflow as tf


def _create_example(refs, coords, infos, targets):
    """
    A function to create a serialized tf.train.Example object describing training data.

    Parameters
    ----------
    refs : tf.Tensor
        A tensor describing the reference CG positions to be decoded.
    coords : tf.Tensor
        All coordinate information to be passed as inputs (excluding the atoms to be decoded).
    infos : tf.Tensor
        Information, like one-hot encoding or parameters, associated with coords.
    targets : tf.Tensor
        The BAT coordinates to be predicted by the model (targets for training).

    Returns
    -------
    serialized string of tf.train.Example object
    """
    input_list = [tf.io.serialize_tensor(t).numpy() for t in [refs, coords, infos]]
    input_feature = tf.train.Feature(bytes_list=tf.train.BytesList(value=input_list))
    target_serialized = tf.io.serialize_tensor(targets)
    target_feature = tf.train.Feature(bytes_list=tf.train.BytesList(value=[target_serialized.numpy()]))
    features = tf.train.Features(feature={'inputs': input_feature, 'targets': target_feature})
    example = tf.train.Example(features=features)
    return example.SerializeToString()


def _tf_serialize_example(inputs, targets):
    """
    Returns a serialized string representing a tf.train.Example object of training inputs and targets.

    This function is intened to be used to map a dataset of inputs and targets to a serialized
    format that can be saved as a TFRecord.

    Parameters
    ----------
    inputs : list of tf.Tensor objects
        A list of tf.Tensor objects containing the reference CG positions to be decoded, all XYZ
        coordinate information provided for decoding, and particle type information, in that order.
    targets : tf.Tensor
        A tensor containing all training targets (the BAT coordinates to predict).

    Returns
    -------
    example_str : tf.Tensor with dtype str
        Serialized string wrapped in a tensor representing a training example.
    """
    example_str = tf.py_function(_create_example, (inputs[0], inputs[1], inputs[2], targets), tf.string)
    return tf.reshape(example_str, ())


def _create_data_from_serialized_strs(input_str, targets_str):
    """
    Parses a single serialized example, recovering tensors from serialized strings.

    Parameters
    ----------
    input_str : tf.Tensor of dtype str
        The serialized string representing the inputs for training (reference CG
        coordinates, all other coordinates, and particle info).
    targets_str : tf.Tensor of dtype str
        The serialized string representing the targets for training.

    Returns
    -------
    refs_read : tf.Tensor
        Reference CG particle coordinates to decode
    coords_read : tf.Tensor
        Coordinates to be used as inputs the decoding (excludes coordinates
        that are being predicted).
    info_read : tf.Tensor
        One-hot or other information concerning particle types for the supplied
        coordinates.
    targets_read : tf.Tensor
        Targets parsed from the serialized string (BAT coordinates to predict).
    """
    np_inputs = input_str.numpy()
    refs_read = tf.io.parse_tensor(np_inputs[0], out_type='float32')
    coords_read = tf.io.parse_tensor(np_inputs[1], out_type='float32')
    info_read = tf.io.parse_tensor(np_inputs[2], out_type='float32')
    targets_read = tf.io.parse_tensor(targets_str[0].numpy(), out_type='float32')
    return refs_read, coords_read, info_read, targets_read


def _tf_parse_example(example_str, n_types):
    """
    Takes a single serialized example string and parses the data from it.

    This is intended to be applied with tf.data.Dataset.map to convert all
    serialized string data into training inputs and targets.

    Parameters
    ----------
    example_str : serialized str
        A serialized string representing a tf.train.Example object.
    n_types : int
        Number of particle types or parameters to expect in info_spec

    Returns
    -------
    tuple of tf.Tensors
        The inputs to the decoding model, as a tuple.
    tf.Tensor
        The targets for the decoding model.
    """
    example_read = tf.io.parse_single_example(
                    example_str,
                    features = {
                                'inputs': tf.io.RaggedFeature(dtype=tf.string),
                                'targets': tf.io.RaggedFeature(dtype=tf.string)}
                    )
    # Must specify shapes for ragged tensors
    refs_spec = tf.TensorSpec(shape=(3,), dtype=tf.float32)
    coords_spec = tf.RaggedTensorSpec(shape=(None, 3), dtype=tf.float32, ragged_rank=0)
    info_spec = tf.RaggedTensorSpec(shape=(None, n_types), dtype=tf.float32, ragged_rank=0)
    data = tf.py_function(_create_data_from_serialized_strs,
                          (example_read['inputs'], example_read['targets']),
                          (refs_spec, coords_spec, info_spec, tf.float32),
                         )
    return (data[0], data[1], data[2]), data[3]


def data_as_tensors(refs, coords, info, targets):
    """
    Takes lists of NumPy arrays (or NumPy arrays) and converts them into tensors.

    Parameters
    ----------
    refs : list of NumPy arrays (or just a NumPy array)
        The CG reference coordinates to decode.
    coords : list of NumPy arrays
        Atomic and CG coordinates for the decoder to use.
    info : list of NumPy arrays
        A list of particle info (one-hot encodings for types or parameters) corresponding to coords.
    targets : list of NumPy arrays
        A list of targets for the model to predict.

    Returns
    -------
    refs : tf.Tensor
        Converted refs
    coords : tf.RaggedTensor
        Converted coords, noting that may be ragged with different
        numbers of particles in each entry.
    info : tf.RaggedTensor
        Converted info, matching numbers of particles in coords.
    targets : tf.Tensor
        Converted targets
    """
    refs = tf.convert_to_tensor(np.array(refs, dtype='float32'))
    targets = tf.convert_to_tensor(np.array(targets, dtype='float32'))

    coords = [np.array(c, dtype='float32') for c in coords]
    info = [np.array(i, dtype='float32') for i in info]
    lens = [c.shape[0] for c in coords]

    coords = np.vstack(coords)
    info = np.vstack(info)

    coords = tf.RaggedTensor.from_row_splits(coords, np.hstack([0, np.cumsum(lens)]))
    info = tf.RaggedTensor.from_row_splits(info, np.hstack([0, np.cumsum(lens)]))

    return refs, coords, info, targets


def save_dataset(refs, coords, info, targets, save_file_name):
    """
    Saves a TFRecord-based dataset from tensors of inputs and targets.

    Parameters
    ----------
    refs : tf.Tensor
        The CG reference coordinates to decode.
    coords : tf.RaggedTensor
        Atomic and CG coordinates for the decoder to use.
    info : tf.RaggedTensor
        Info like one-hot particle types or parameters corresponding to coords.
    targets : tf.Tensors
        Targets for the model to predict.
    save_file_name : str
        The name of the file to save the dataset to.

    Returns
    -------
    Writes file save_file_name

    """
    inputs_dset = tf.data.Dataset.from_tensor_slices((refs, coords, info))
    targets_dset = tf.data.Dataset.from_tensor_slices(targets)
    full_dset = tf.data.Dataset.zip((inputs_dset, targets_dset))
    serialized_full_dset = full_dset.map(_tf_serialize_example)
    writer = tf.io.TFRecordWriter(save_file_name, options='GZIP')
    for seri_example in serialized_full_dset:
        writer.write(seri_example.numpy())
    writer.close()


def read_dataset(files, n_info_types):
    """
    Reads a TFRecord-based dataset, producing a parsed dataset.

    Parsing is necessary to deserialize the serialized strings representing tf.train.Example objects.

    Parameters
    ----------
    files : list of str
        A list of file names to load data from.
    n_info_types : int
        Number of particle types or parameters to expect in extra info

    Returns
    -------
    parsed_dset : tf.data.Dataset
        A tf dataset of parsed examples.
    """
    raw_dset = tf.data.TFRecordDataset(files, compression_type='GZIP')
    parsed_dset = raw_dset.map(lambda x: _tf_parse_example(x, n_info_types))
    # Also need to ensure shape of target values
    target_shape = next(iter(parsed_dset))[1].shape
    shaped_dset = parsed_dset.map(lambda inputs, targets: (inputs, tf.ensure_shape(targets, target_shape)))

    return shaped_dset
