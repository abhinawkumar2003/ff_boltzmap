import numpy as np
import tensorflow as tf
import pickle
from coord_transforms import bat_cartesian_tf, fill_in_bat_tf, get_h_bond_info, fill_in_h_bonds_tf

def extract_root_indices(bat_obj, prev_bat_obj):
    """
    Extract indices of the atoms in the previous structure (prev_bat_obj)
    that match the atoms in the root of the current BAT object (bat_obj).
    """
    # Get list of tuples (atom name, residue id) for each atom in the root of bat_obj.
    root_atoms = [(a.name, a.resid) for a in bat_obj._root.atoms]
    # Get list of atoms from the previous structure's atom group.
    prev_atoms = list(prev_bat_obj._ag.atoms)
    indices = []
    # For each atom in the root, find the matching atom in the previous atom group.
    for name, resid in root_atoms:
        for i, atom in enumerate(prev_atoms):
            if atom.name == name and atom.resid == resid:
                indices.append(i)
    return indices

def data_bat_to_xyz(bead_pred, bat_obj, prev_bat_obj=None, prev_xyz_coords=None):
    """
    Convert BAT representation to Cartesian (XYZ) coordinates.
    
    Parameters:
    - bead_pred: Predicted bead data.
    - bat_obj: Current BAT object.
    - prev_bat_obj: (Optional) Previous BAT object for beads other than BB_c.
    - prev_xyz_coords: (Optional) Previously computed XYZ coordinates.
    
    Returns:
    - Cartesian coordinates (XYZ) as a numpy array.
    """
    # Get hydrogen bond information:
    # h_inds: indices of hydrogen atoms
    # non_h_inds: indices of non-hydrogen atoms
    # h_bond_lengths: bond lengths for the hydrogen bonds
    h_inds, non_h_inds, h_bond_lengths = get_h_bond_info(bat_obj)
    
    # When no previous XYZ coordinates are provided, for beads other than BB_c:
    if prev_xyz_coords is None:
        # Fill in hydrogen bond data from bead predictions (skip the first 9 columns)
        filled = fill_in_h_bonds_tf(bead_pred[:, 9:], h_inds, non_h_inds, h_bond_lengths).numpy()
        # Concatenate the first 9 columns (assumed to be other features) with the filled hydrogen bond info.
        bat_frame = np.hstack([bead_pred[:, :9], filled])
    else:
        # When previous XYZ coordinates are available, use the previous structure to help position atoms.
        indices = extract_root_indices(bat_obj, prev_bat_obj)
        # Gather root positions from the previous coordinates.
        root_pos = tf.gather(prev_xyz_coords, indices, axis=1)
        # Fill in hydrogen bonds using the full bead_pred.
        filled = fill_in_h_bonds_tf(bead_pred, h_inds, non_h_inds, h_bond_lengths).numpy()
        # Fill in the BAT frame using the previously computed root positions.
        bat_frame = fill_in_bat_tf(filled, root_pos)
    # Convert the BAT frame to Cartesian coordinates.
    return bat_cartesian_tf(bat_frame, bat_obj).numpy()

#Load BAT objects from pickled files for each part.
#Returns: Dictionary mapping part names to loaded BAT objects.
def load_bat_objects(parts):
    return {p: pickle.load(open(f"{p}_bat_object.pkl", "rb")) for p in parts}

#Load numpy NPZ data files for each part.
#Returns Dictionary mapping part names to a dict with keys 'samples' and 'targets'.
def load_npz_data(parts):
    files = {
        p: np.load(f"{p if p in ['BB_c', 'BB_n'] else p.split('_')[0]}_BAT_samples_targets.npz")
        for p in parts
    }
    return {k: {'samples': v['samples'], 'targets': v['targets']} for k, v in files.items()}

def process_xyz_from_data(parts, bat_objs, preds, prev_map, data_key="targets", prev_xyz_coords=None):
    # Dictionary to store computed XYZ coordinates for each part.
    xyz = {}
    for part in parts:
        # Get previous part (if any) and corresponding prediction data.
        prev = prev_map.get(part)
        data = preds[part][data_key]
        # Use full data for backbone parts; for sidechains, split based on naming convention.
        data = data[:] if part in ['BB_c', 'BB_n'] else (data[:120000] if '_c' in part else data[120000:])
        # Choose BAT object: previous if available, otherwise current.
        prev_bat = bat_objs[prev] if prev else bat_objs[part]
        # Use computed XYZ from previous part if available.
        prev_xyz = xyz.get(prev) if prev else None
        # Convert BAT data to XYZ coordinates.
        xyz[part] = data_bat_to_xyz(data, bat_objs[part], prev_bat, prev_xyz)
    return xyz

#Retrieve the list of atom IDs from the BAT object's atom group.
#For backbone part 'BB_c', return all IDs;
#for other parts, skip the first three atoms.
def get_atom_ids(bat_obj, part):
    ids = [a.id for a in bat_obj._ag]
    return ids if part == 'BB_c' else ids[3:]

#Write the Cartesian coordinates to an XYZ file.
def write_xyz(filename, xyz, atom_ids, n_mol):
    total, n_atoms, _ = xyz.shape
    n_xyz = len(atom_ids)
    # Determine the number of frames based on the total number of coordinate sets and number of molecules.
    n_frames = total // n_mol
    # Reshape the xyz array to (n_frames, n_mol, n_atoms, 3)
    xyz = xyz.reshape(n_frames, n_mol, n_atoms, 3)
    # Sort atom indices based on their integer value.
    indices = sorted(range(len(atom_ids)), key=lambda i: int(atom_ids[i]))
    with open(filename, 'w') as f:
        for frame in range(n_frames):
            # Write header for each frame: total number of atoms and frame comment.
            #f.write(f"{n_mol * n_atoms}\nFrame {frame}\n")
            f.write(f"{n_mol * n_xyz}\nFrame {frame}\n")
            for mol in range(n_mol):
                # Write each atom's id and its x, y, z coordinates.
                for i in indices:
                    x, y, z = xyz[frame, mol, i]
                    f.write(f"{atom_ids[i]} {x:.6f} {y:.6f} {z:.6f}\n")

def main():
    molecule_parts = ['BB_c', 'SC1_c', 'SC2_c', 'SC3_c', 'BB_n', 'SC1_n', 'SC2_n', 'SC3_n']
    # Load BAT objects for each part.
    bat_objs = load_bat_objects(molecule_parts)
    # Load sample and target data from npz files.
    preds = load_npz_data(molecule_parts)
    # Define mapping for previous parts, used to align structures.
    prev_map = {
        'SC1_c': 'BB_c', 'SC2_c': 'SC1_c', 'SC3_c': 'SC1_c',
        'BB_n': 'BB_c', 'SC1_n': 'BB_n', 'SC2_n': 'SC1_n', 'SC3_n': 'SC1_n'
    }
    # Process target coordinates.
    targets_xyz = process_xyz_from_data(molecule_parts, bat_objs, preds, prev_map, data_key="targets")
    # Process sample coordinates using the previously computed target coordinates.
    samples_xyz = process_xyz_from_data(molecule_parts, bat_objs, preds, prev_map, data_key="samples", prev_xyz_coords=targets_xyz)

    n_mol = 120  # Number of molecules per frame
    for part in molecule_parts:
        atom_ids = get_atom_ids(bat_objs[part], part)
        write_xyz(f"{part}_samples_xyz_from_bat.xyz", samples_xyz[part], atom_ids, n_mol)
        print(f"Saved {part} trajectory")

if __name__ == '__main__':
    main()
