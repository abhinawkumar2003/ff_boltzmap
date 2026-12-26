import numpy as np
import pickle
import MDAnalysis as mda
from MDAnalysis.analysis.bat import BAT
from coord_transforms import get_h_bond_info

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

def data_xyz_to_bat(xyz_coords, bat_obj, prev_xyz_coords=None, prev_bat_obj=None):
    # Retrieve the atom group from the BAT object for later reference.
    bat_ag = bat_obj._ag
    
    # Reshape the input Cartesian coordinates into a 3D array:
    # Dimensions: (number of frames, number of atoms, 3)
    xyz_coords = np.reshape(xyz_coords, (xyz_coords.shape[0], -1, 3))
    # If previous XYZ coordinates and previous BAT object are provided,
    # we use them to insert the root atoms' coordinates into the current data.
    if prev_xyz_coords is not None and prev_bat_obj is not None:
        # Reshape the previous coordinates in a similar fashion.
        prev_xyz_coords = np.reshape(prev_xyz_coords, (prev_xyz_coords.shape[0], -1, 3))
        # Extract the indices of the root atoms.
        root_inds = extract_root_indices(bat_obj, prev_bat_obj)
        # Gather the root atoms' coordinates from the previous data.
        root_xyz = prev_xyz_coords[:, root_inds, :]
        # Concatenate the root coordinates with the current coordinates along the atom dimension.
        xyz_coords = np.concatenate([root_xyz, xyz_coords], axis=1)
        root_info = [(a.name, a.resid) for a in bat_obj._root.atoms]
        n_root = len(root_info)
        child_info = [(atom.name, atom.resid) for atom in bat_ag.atoms[:]]
        xyz_atom_order = root_info + [ci for ci in child_info if ci not in root_info]
    else:
        xyz_atom_order = [(atom.name, atom.resid) for atom in bat_ag.atoms]
   
    bat_atom_order = [(atom.name, atom.resid) for atom in bat_ag.atoms] 
    bat_inds = [xyz_atom_order.index(exp) for exp in bat_atom_order]
    # Reorder the xyz_coords based on the computed indices.
    xyz_coords = xyz_coords[:, bat_inds, :]

    # Convert the BAT object's atom group to a ParmEd structure.
    structure = bat_ag.atoms.convert_to('PARMED')
    # Create a MDAnalysis Universe with the structure and the current xyz coordinates.
    uni = mda.Universe(structure, xyz_coords)
    # Select all atoms from the universe.
    ag = uni.select_atoms('all')

    # Identify the root atom from the BAT object's root attribute.
    root_atom = bat_obj._root.atoms[0]
    # Select the corresponding initial atom from the MDAnalysis atom group.
    # We use the root atom's name and residue id to find the match.
    init_atom = ag.select_atoms(f"name {root_atom.name} and resid {root_atom.resid}", sorted=False).atoms[0]

    # Initialize a new BAT object with the selected atom group and the identified initial atom.
    new_bat_obj = BAT(ag, initial_atom=init_atom)
    # Run the BAT conversion algorithm to convert the Cartesian coordinates into BAT representation.
    new_bat_obj.run()

    # Extract hydrogen bond information from the new BAT object.
    h_inds, non_h_inds, _ = get_h_bond_info(new_bat_obj)
    # Extract the BAT coordinates: take columns after the first 9 and then select only the non-hydrogen bond indices.
    out_bat = new_bat_obj.results.bat[:, 9:][:, non_h_inds]

    # If previous data was used, prepend the first 9 columns to maintain additional information.
    if prev_xyz_coords is not None and prev_bat_obj is not None:
        out_bat = np.hstack([new_bat_obj.results.bat[:, :9], out_bat])

    # Return the computed BAT coordinates along with the (possibly modified) xyz coordinates.
    return out_bat, xyz_coords

#Load BAT objects from pickled files for each part.
#Returns: Dictionary mapping part names to loaded BAT objects.
def load_bat_objects(molecule_parts):
    return {p: pickle.load(open(f"{p}_bat_object.pkl", "rb")) for p in molecule_parts}

#Load numpy NPZ data files for each part.
#Returns Dictionary mapping part names to a dict with keys 'samples' and 'targets'.
def load_npz_data(parts):
    files = {
        p: np.load(f"{p if p in ['BB_c', 'BB_n'] else p.split('_')[0]}_XYZ_samples_targets.npz")
        for p in parts
    }
    return {k: {'samples': v['samples'], 'targets': v['targets']} for k, v in files.items()}


def process_bat_parts_from_data(molecule_parts, prev_map, data_key='samples'):
    #Process molecule parts by converting XYZ coordinates to BAT representation.
    bat_objs = load_bat_objects(molecule_parts)  # Load BAT objects
    pred_list = load_npz_data(molecule_parts)      # Load prediction data

    bat_coordinates_dict, full_xyz_dict = {}, {}
    for part in molecule_parts:
        bat_obj = bat_objs[part]
        # Use full key if exists; otherwise, use the substring before '_'
        part_key = part if part in pred_list else part.split('_')[0]
        coords_data = pred_list[part_key][data_key]
        # Select full data for backbone parts; slice for sidechains.
        xyz_coords = (coords_data[:] if part in ['BB_c', 'BB_n']
                      else coords_data[:120000] if '_c' in part
                      else coords_data[120000:])
        
        # Get previous part info for alignment, if available.
        prev_part = prev_map.get(part)
        if prev_part:
            prev_xyz_coords = full_xyz_dict.get(prev_part, pred_list[prev_part]['targets'][:])
            prev_bat_obj = bat_objs[prev_part]
        else:
            prev_xyz_coords, prev_bat_obj = None, None
        
        #try:
        bat_coords, full_xyz = data_xyz_to_bat(xyz_coords, bat_obj, prev_xyz_coords, prev_bat_obj)
        #except Exception:
        #    continue

        bat_coordinates_dict[part] = bat_coords
        full_xyz_dict[part] = full_xyz

    return bat_coordinates_dict, full_xyz_dict


def main():
    data_key = "samples"  # Change this to "targets" if needed
    molecule_parts = ['BB_c', 'SC1_c', 'SC2_c', 'SC3_c', 'BB_n', 'SC1_n', 'SC2_n', 'SC3_n']
    prev_map = {
        'SC1_c': 'BB_c', 'SC2_c': 'SC1_c', 'SC3_c': 'SC1_c',
        'BB_n': 'BB_c', 'SC1_n': 'BB_n', 'SC2_n': 'SC1_n', 'SC3_n': 'SC1_n'
    }
    bat_coords_dict, _ = process_bat_parts_from_data(molecule_parts, prev_map, data_key=data_key)
    for part, bat_coords in bat_coords_dict.items():
        filename = f"{part}_{data_key}_bat_from_xyz.npz"
        # Save using the key corresponding to data_key (e.g., "samples" or "targets")
        np.savez(filename, **{data_key: bat_coords})
        print(f"BAT coordinates for {part} ({data_key}) -> shape: {bat_coords.shape}")

if __name__ == '__main__':
    main()
