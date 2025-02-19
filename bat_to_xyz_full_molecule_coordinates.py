import numpy as np
import tensorflow as tf
import pickle
from coord_transforms import (
    bat_cartesian_tf, fill_in_bat_tf, get_h_bond_info, fill_in_h_bonds_tf
)


def extract_atom_indices(bat_obj, prev_bat_obj):
    """
    Extract atom indices using both atom name and residue id to ensure correct mapping.
    
    Parameters:
        bat_obj: Current BAT object.
        prev_bat_obj: Previous BAT object (used for obtaining the atom group order).
        
    Returns:
        List of indices corresponding to the positions in the previous atom group.
    """
    # Create a list of (atom.name, atom.resid) for the root atoms of the current BAT object.
    root_atoms = [(a.name, a.resid) for a in bat_obj._root.atoms]
    
    # Create a mapping from (atom.name, atom.resid) to its index in the previous BAT object's atom group.
    prev_atoms_dict = {(a.name, a.resid): i for i, a in enumerate(prev_bat_obj._ag)}
    
    # Extract indices that exist in both objects.
    indices = [prev_atoms_dict[atom] for atom in root_atoms if atom in prev_atoms_dict]
    return indices

def data_bat_to_xyz(bat_obj, prev_bat_obj, bead_pred, prev_xyz=None):
    """
    Convert BAT prediction data to Cartesian coordinates (XYZ format).
    
    Parameters:
        bat_obj: Current BAT object.
        prev_bat_obj: Previous BAT object (for root mapping).
        bead_pred: Prediction tensor/array containing BAT predictions.
        prev_xyz: Cartesian coordinates from the previous frame/part (optional).
        
    Returns:
        Numpy array of Cartesian coordinates derived from the BAT predictions.
    """
    # Get hydrogen bond indices, non-hydrogen indices, and hydrogen bond lengths.
    h_inds, non_h_inds, h_bond_lengths = get_h_bond_info(bat_obj)

    if prev_xyz is None:
        # If there is no previous XYZ data, fill in the hydrogen bonds using a slice of bead_pred.
        filled = fill_in_h_bonds_tf(bead_pred[:, 9:], h_inds, non_h_inds, h_bond_lengths).numpy()
        # Combine the initial 9 values (root positions) with the filled hydrogen bond values.
        bat_frame = np.hstack([bead_pred[:, :9], filled])
    else:
        # Map the root atoms between current and previous BAT objects.
        indices = extract_atom_indices(bat_obj, prev_bat_obj)
        # Gather the root positions from the previous XYZ data.
        root_positions = tf.gather(prev_xyz, indices, axis=1)
        
        # Fill in the hydrogen bonds using all bead_pred values.
        filled = fill_in_h_bonds_tf(bead_pred, h_inds, non_h_inds, h_bond_lengths).numpy()
        # Combine filled values with the root positions.
        bat_frame = fill_in_bat_tf(filled, root_positions)

    # Convert the BAT frame to Cartesian coordinates.
    return bat_cartesian_tf(bat_frame, bat_obj).numpy()

def load_bat_objects(molecule_parts):
    """
    Load BAT objects from pickle files.
    
    Parameters:
        molecule_parts: List of molecule part names.
        
    Returns:
        Dictionary mapping part names to loaded BAT objects.
    """
    bat_objects = {}
    for part in molecule_parts:
        filename = f"{part}_bat_object.pkl"
        with open(filename, "rb") as f:
            bat_objects[part] = pickle.load(f)
    return bat_objects

def load_npz_data(molecule_parts):
    """
    Load NPZ files containing BAT samples and targets.
    
    Parameters:
        molecule_parts: List of molecule part names.
        
    Returns:
        Dictionary mapping part names to dictionaries containing 'samples' and 'targets'.
    """
    npz_files = {}
    for p in molecule_parts:
        # For backbone parts the file name is directly based on the part.
        if p in ['BB_c', 'BB_n']:
            npz_files[p] = np.load(f"{p}_BAT_samples_targets.npz")
        else:
            # For side-chain parts, the NPZ file name is based on the backbone identifier.
            npz_files[p] = np.load(f"{p.split('_')[0]}_BAT_samples_targets.npz")
    
    # Create a simplified dictionary with just samples and targets.
    pred_list = {k: {'samples': v['samples'], 'targets': v['targets']} for k, v in npz_files.items()}
    return pred_list

def process_xyz_coordinates(molecule_parts, bat_objects, pred_list, prev_map):
    """
    Process and convert BAT predictions to Cartesian coordinates for each molecule part.
    
    Parameters:
        molecule_parts: List of molecule part names.
        bat_objects: Dictionary of BAT objects for each part.
        pred_list: Dictionary of predictions (samples and targets) for each part.
        prev_map: Mapping of parts to their predecessor parts.
        
    Returns:
        Dictionary mapping part names to their computed Cartesian coordinates.
    """
    xyz_coords = {}
    for part in molecule_parts:
        prev = prev_map.get(part)
        samples = pred_list[part]['samples']
        
        # Choose the appropriate slice of targets based on the part.
        if part in ['BB_c', 'BB_n']:
            samples = samples[:]  # Use all sampes for backbone parts.
        else:
            # For side-chain parts, different slices are used based on naming convention.
            samples = samples[:120000] if '_c' in part else samples[120000:]
        
        # Determine the previous BAT object and previous XYZ coordinates if applicable.
        if prev:
            prev_bat = bat_objects[prev]
            prev_xyz = xyz_coords.get(prev)
        else:
            prev_bat = bat_objects[part]
            prev_xyz = None
        
        # Convert BAT predictions to Cartesian coordinates.
        xyz_coords[part] = data_bat_to_xyz(bat_objects[part], prev_bat, samples, prev_xyz=prev_xyz)
    
    return xyz_coords

def combine_trajectories(xyz_coords, molecule_parts):
    """
    Combine trajectories from different molecule parts into a single trajectory.
    
    Parameters:
        xyz_coords: Dictionary of Cartesian coordinates for each molecule part.
        molecule_parts: List of molecule part names.
        
    Returns:
        Numpy array containing the combined trajectory.
    """
    # For non-backbone parts, remove the first 3 atoms.
    xyz_mod = {
        p: xyz_coords[p][:, 3:, :] if p != 'BB_c' else xyz_coords[p]
        for p in molecule_parts
    }
    # Concatenate all parts along the atom dimension.
    combined = tf.concat([xyz_mod[p] for p in molecule_parts], axis=1).numpy()
    return combined

def write_xyz_trajectory(filename, final_xyz, atom_ids, n_molecules):
    """
    Write the Cartesian trajectory to an XYZ file, sorting atom IDs numerically.
    
    Parameters:
        filename: Output file name.
        final_xyz: Numpy array of shape (total_entries, n_atoms, 3).
        atom_ids: List of extracted atom identifiers (as strings convertible to int).
        n_molecules: Number of molecules per frame.
    """
    total_entries, n_atoms, _ = final_xyz.shape
    n_frames = total_entries // n_molecules
    # Reshape the trajectory into (n_frames, n_molecules, n_atoms, 3)
    final_xyz = final_xyz.reshape(n_frames, n_molecules, n_atoms, 3)
    
    # Sort atom indices numerically based on their integer value.
    indices = sorted(range(len(atom_ids)), key=lambda i: int(atom_ids[i]))
    sorted_atom_ids = [atom_ids[i] for i in indices]

    with open(filename, 'w') as f:
        for frame in range(n_frames):
            # Write the header: number of atoms and frame information.
            f.write(f"{n_molecules * n_atoms}\nFrame {frame}\n")
            for mol in range(n_molecules):
                for i in indices:
                    x, y, z = final_xyz[frame, mol, i]
                    f.write(f"{sorted_atom_ids[i]} {x:.6f} {y:.6f} {z:.6f}\n")


def extract_atom_order(bat_obj):
    """
    Extract the atom order from a BAT object by returning a list of atom names.
    
    Parameters:
        bat_obj: A BAT object that has an '_ag' attribute (atom group).
        
    Returns:
        List of atom objects in the order they appear in bat_obj._ag.
    """
    return bat_obj._ag


def extract_unique_atom_ids(molecule_parts, bat_objects):
    """
    Extract a unique list of atom IDs from the BAT objects.
    
    Parameters:
        molecule_parts: List of molecule part names.
        bat_objects: Dictionary of BAT objects.
        
    Returns:
        List of unique atom IDs (as strings).
        
    Note:
        The function 'extract_atom_order' should be defined or imported elsewhere.
    """
    unique_atom_ids = []
    for part in molecule_parts:
        # Assumes extract_atom_order returns a list of atom objects in order.
        atoms = extract_atom_order(bat_objects[part])
        ids = [(atom.id) for atom in atoms]
        # For non-backbone parts, skip the first 3 atoms.
        if part != 'BB_c':
            ids = ids[3:]
        for aid in ids:
            if aid not in unique_atom_ids:
                unique_atom_ids.append(aid)
    return unique_atom_ids


def main():
    # Define the parts of the molecule to process.
    molecule_parts = ['BB_c', 'SC1_c', 'SC2_c', 'SC3_c', 'BB_n', 'SC1_n', 'SC2_n', 'SC3_n']
    
    # Load BAT objects from pickle files.
    bat_objects = load_bat_objects(molecule_parts)
    
    # Load NPZ data containing BAT samples and targets.
    pred_list = load_npz_data(molecule_parts)
    
    # Define connectivity: map each part to its predecessor part (if applicable).
    prev_map = {
        'SC1_c': 'BB_c', 'SC2_c': 'SC1_c', 'SC3_c': 'SC1_c',
        'BB_n': 'BB_c', 'SC1_n': 'BB_n', 'SC2_n': 'SC1_n', 'SC3_n': 'SC1_n'
    }
    
    # Process BAT predictions to obtain Cartesian coordinates for each molecule part.
    xyz_coords = process_xyz_coordinates(molecule_parts, bat_objects, pred_list, prev_map)
    
    # Combine coordinates from all parts into a single trajectory.
    combined_trajectory = combine_trajectories(xyz_coords, molecule_parts)
    
    # Extract a unique list of atom IDs.
    unique_atom_ids = extract_unique_atom_ids(molecule_parts, bat_objects)
    
    # Write the combined trajectory to an XYZ file.
    # Adjust 'n_molecules' as needed; here it is set to 120.
    write_xyz_trajectory("sample_full_molecules.xyz", combined_trajectory, unique_atom_ids, n_molecules=120)

if __name__ == '__main__':
    main()

