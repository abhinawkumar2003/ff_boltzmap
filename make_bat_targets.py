"""
Generate TFRecords containing conditioning environments and atomistic targets for bead-specific normalizing-flow models.

Supports trajectory partitioning and generation of BAT or XYZ targets for individual molecules.
"""

import os
import time

import numpy as np

# Bead labels in autoregressive decoding order
SAVE_LABELS = [
    'BB_n', 'SC1_n', 'SC2_n', 'SC3_n',
    'BB_c', 'SC1_c', 'SC2_c', 'SC3_c'
]

PRNG_SEED = 42



# ---------------------------------------------------------------------------------------
# shard writer
# ---------------------------------------------------------------------------------------

def load_topology(pdb_file):
    from openmm import app as mmapp
    import prep_inputs
    return prep_inputs.modify_pdb_naming(mmapp.PDBFile(str(pdb_file)))


def make_universe(mm_pdb, traj_file, start=None, stop=None):
    """MDAnalysis universe of the trajectory; with start/stop, only those frames (in memory)."""
    import MDAnalysis as mda
    u = mda.Universe(mm_pdb.topology, str(traj_file))
    if start is not None or stop is not None:
        u.transfer_to_memory(start=start, stop=stop)
    return u


def encodings(mm_pdb, uni):
    """The one-hot encodings exactly as prep_inputs.main builds them (lines 611-637)."""
    import prep_inputs
    n_cg_types = 10
    a_types, unique_a_types, atom_type_dict = prep_inputs.get_unique_atom_types(mm_pdb)
    tot_types = n_cg_types + 2*len(unique_a_types)
    per_mol_onehot_aa = prep_inputs.build_per_mol_aa_onehot(a_types, unique_a_types, n_cg_types, tot_types)
    per_mol_onehot_cg = prep_inputs.build_per_mol_cg_onehot(tot_types)
    aa_atom_names = prep_inputs.get_atom_names_per_cg(uni)
    internal_onehot_aa = prep_inputs.build_internal_aa_onehot(aa_atom_names, unique_a_types, atom_type_dict, n_cg_types, tot_types)
    internal_onehot_cg = prep_inputs.build_internal_cg_onehot(tot_types)
    return per_mol_onehot_aa, per_mol_onehot_cg, internal_onehot_aa, internal_onehot_cg, tot_types


def skip_frames(rng, n_segments, n_frames):
    """Advance rng past ``n_frames`` frames of one molecule, drawing exactly what
    prep_inputs.create_inputs_for_mol draws per frame (lines 533-540)."""
    if n_segments == 1:
        return
    for _ in range(n_frames):
        this_num_sel = rng.choice(n_segments - 1)
        rng.choice(n_segments - 1, size=this_num_sel, replace=False)


def package(inputs):
    """Verbatim copy of prep_inputs.main's packaging (lines 652-687) for one molecule.

    ``inputs`` is the tuple returned by ``create_inputs_for_mol``. Returns the per-bead
    lists (cg_pos, all_coords, all_onehot, aa_pos_xyz, aa_pos_bat) that main passes to
    ``tf_data_io.data_as_tensors``.
    """
    box_dims, cg_pos, cg_onehot, aa_pos_xyz, aa_pos_bat, aa_onehot, all_other, all_other_onehot, bat_objs = inputs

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
    from prep_inputs import wrap_coords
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

    return cg_pos, all_coords, all_onehot, aa_pos_xyz, aa_pos_bat


def append_records(writer, refs, coords, info, targets):
    """``tf_data_io.save_dataset`` with an already open writer: same serialization."""
    import tensorflow as tf
    import tf_data_io
    inputs_dset = tf.data.Dataset.from_tensor_slices((refs, coords, info))
    targets_dset = tf.data.Dataset.from_tensor_slices(targets)
    full_dset = tf.data.Dataset.zip((inputs_dset, targets_dset))
    for seri_example in full_dset.map(tf_data_io._tf_serialize_example):
        writer.write(seri_example.numpy())


def write_chunk(writers, packed, coord_systems):
    """Write one chunk into the open writers, in the order and with the arrays of main
    (lines 691-701). Labels without an open writer are skipped."""
    import tf_data_io
    cg_pos, all_coords, all_onehot, aa_pos_xyz, aa_pos_bat = packed
    if 'XYZ' in coord_systems:
        for j, label in enumerate(SAVE_LABELS):
            if ('XYZ', label) not in writers:
                continue
            append_records(writers[('XYZ', label)],
                           *tf_data_io.data_as_tensors(cg_pos[j], all_coords[j], all_onehot[j],
                                                       np.reshape(aa_pos_xyz[j], (aa_pos_xyz[j].shape[0], -1))))
    if 'BAT' in coord_systems:
        for j, label in enumerate(SAVE_LABELS):
            if ('BAT', label) not in writers:
                continue
            append_records(writers[('BAT', label)],
                           *tf_data_io.data_as_tensors(cg_pos[j], all_coords[j], all_onehot[j], aa_pos_bat[j]))


def validation_molecules(n_mol=120):
    """Molecules whose shards train_model holds out: every 10th file of the sorted
    ``<stem>_BAT_*.tfrecord`` list (C-locale order: 0, 1, 10, 100, 101, ...)."""
    names = sorted('X_BAT_%d.tfrecord' % i for i in range(n_mol))
    return [int(n.split('_')[-1].split('.')[0]) for k, n in enumerate(names) if k % 10 == 0]


def parse_molecules(spec, n_mol):
    if spec in (None, 'all'):
        return list(range(n_mol))
    if spec == 'val':
        return validation_molecules(n_mol)
    out = []
    for part in str(spec).split(','):
        if '-' in part:
            a, b = part.split('-')
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    bad = [m for m in out if not 0 <= m < n_mol]
    if bad:
        raise SystemExit(f'molecules out of range 0..{n_mol - 1}: {bad}')
    return sorted(set(out))


def write_shards(pdb_file, traj_file, out_dir, molecules=None, start=0, stop=None,
                 coord_systems=('XYZ', 'BAT'), chunk_frames=None, labels=None, log=print):
    """Write ``<label>_<coords>_<mol>.tfrecord`` for the selected molecules and frames
    (and, with ``labels``, only those bead labels; the records do not depend on it).

    Records equal those of ``prep_inputs.main(pdb_file, traj_file)`` for the same
    molecules and frames (see the module docstring). Returns the list of files written.
    """
    import tensorflow as tf
    import prep_inputs
    os.makedirs(out_dir, exist_ok=True)
    mm_pdb = load_topology(pdb_file)
    uni = make_universe(mm_pdb, traj_file)
    n_full = len(uni.trajectory)
    n_seg = len(uni.segments)
    stop = n_full if stop is None else min(int(stop), n_full)
    start = int(start or 0)
    if not 0 <= start < stop:
        raise SystemExit(f'empty frame range [{start}, {stop}) of {n_full} frames')
    if molecules is None or isinstance(molecules, str):
        mols = parse_molecules(molecules, n_seg)
    else:
        mols = sorted(set(int(m) for m in molecules))
    if chunk_frames is None:
        chunk_frames = 100 if n_seg > 1 else 20000
    per_mol_onehot_aa, per_mol_onehot_cg, internal_onehot_aa, internal_onehot_cg, tot_types = encodings(mm_pdb, uni)
    log(f'[shards] {os.path.basename(str(traj_file))}: {n_seg} molecules x {n_full} frames; '
        f'writing molecules {mols if len(mols) <= 16 else str(len(mols)) + " molecules"}, '
        f'frames [{start}, {stop}), coords {list(coord_systems)}, chunks of {chunk_frames} frames, '
        f'one-hot width {tot_types}')

    rng = np.random.default_rng(seed=PRNG_SEED)
    written = []
    for i in range(n_seg):
        if i not in mols:
            skip_frames(rng, n_seg, n_full)
            continue
        t0 = time.time()
        writers = {}
        for cs in ('XYZ', 'BAT'):
            if cs in coord_systems:
                for label in (labels or SAVE_LABELS):
                    fn = os.path.join(out_dir, '%s_%s_%i.tfrecord' % (label, cs, i))
                    writers[(cs, label)] = tf.io.TFRecordWriter(fn, options='GZIP')
                    written.append(fn)
        skip_frames(rng, n_seg, start)
        for c0 in range(start, stop, chunk_frames):
            c1 = min(c0 + chunk_frames, stop)
            u_chunk = uni if (c0, c1) == (0, n_full) else make_universe(mm_pdb, traj_file, c0, c1)
            inputs = prep_inputs.create_inputs_for_mol(u_chunk, i, per_mol_onehot_aa, per_mol_onehot_cg,
                                                       internal_onehot_aa, internal_onehot_cg, rng=rng)
            write_chunk(writers, package(inputs), coord_systems)
            del inputs
        skip_frames(rng, n_seg, n_full - stop)
        for w in writers.values():
            w.close()
        log(f'  molecule {i}: {stop - start} frames, {time.time() - t0:.1f} s', flush=True)
    return written
