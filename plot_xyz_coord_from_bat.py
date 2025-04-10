import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

def read_xyz(fp):
    """Read an XYZ file and return a NumPy array of shape (n_frames, n_atoms, 3)."""
    with open(fp, 'r') as f:
        lines = f.readlines()
    frames = []
    i = 0
    while i < len(lines):
        n_atoms = int(lines[i].strip())
        i += 2  # Skip header lines (atom count and comment)
        frame = [list(map(float, lines[i+j].split()[1:4])) for j in range(n_atoms)]
        frames.append(np.array(frame))
        i += n_atoms
    return np.array(frames)

# ----- Parameters -----
parts = ['BB_c', 'SC1_c', 'SC2_c', 'SC3_c', 'BB_n', 'SC1_n', 'SC2_n', 'SC3_n']
n_mols = 120  # Number of molecules per frame

pdf_filename = "1_out_bat_to_xyz_plot_comaprison.pdf"

with PdfPages(pdf_filename) as pdf:
    for part in parts:
        print(f"Processing part: {part}")

        # Construct the file names.
        # For BB_c and BB_n, leave the name unchanged.
        # For other parts, remove '_c' or '_n' when building the NPZ filename.
        xyz_file = f'1_{part}_samples_xyz_from_bat.xyz'
        if part in ['BB_c', 'BB_n']:
            npz_part = part
        else:
            npz_part = part.replace('_c', '').replace('_n', '')
        npz_file = f'{npz_part}_XYZ_samples_targets.npz'

        # Check if files exist
        if not os.path.exists(xyz_file):
            print(f"XYZ file {xyz_file} not found. Skipping {part}.")
            continue
        if not os.path.exists(npz_file):
            print(f"NPZ file {npz_file} not found. Skipping {part}.")
            continue

        # ----- Load sample data from the XYZ file -----
        frames = read_xyz(xyz_file)  # shape: (n_frames, total_atoms, 3)
        n_frames = frames.shape[0]
        total_atoms = frames.shape[1]

        # Compute atoms per molecule automatically
        atoms_per_mol = total_atoms // n_mols
        if total_atoms % n_mols != 0:
            raise ValueError(f"For part {part}: total_atoms ({total_atoms}) is not a multiple of n_mols ({n_mols}).")

        # Reshape to (n_frames, n_mols, atoms_per_mol, 3) and flatten each molecule into a DOF vector
        frames = frames.reshape(n_frames, n_mols, atoms_per_mol, 3)
        samples = frames.reshape(-1, atoms_per_mol * 3)  # shape: (n_frames*n_mols, DOFs)

        # ----- Load target data from the NPZ file -----
        data = np.load(npz_file)
        targets_full = data['targets']

        # Apply slicing rules:
        # - For BB_c and BB_n: use full targets.
        # - For parts ending with '_c': use first 120000 rows.
        # - For parts ending with '_n': use rows starting at 120000.
        if part in ['BB_c', 'BB_n']:
            targets = targets_full
        elif part.endswith('_c'):
            targets = targets_full[:120000]
        elif part.endswith('_n'):
            targets = targets_full[120000:]
        else:
            targets = targets_full

        # ----- Plot histograms for each coordinate DOF -----
        num_dofs = samples.shape[1]
        cols = min(6, num_dofs)
        rows_plt = int(np.ceil(num_dofs / cols))
        fig, ax = plt.subplots(rows_plt, cols, figsize=(20, 3 * rows_plt))
        ax = np.atleast_2d(ax)  # Ensure ax is 2D for indexing

        for i in range(rows_plt):
            for j in range(cols):
                idx = i * cols + j
                if idx < num_dofs:
                    data_sample = samples[:, idx]
                    data_target = targets[:, idx] 
                    # Define common bins based on the combined data range
                    bin_min = min(np.min(data_sample), np.min(data_target))
                    bin_max = max(np.max(data_sample), np.max(data_target))
                    bins = np.linspace(bin_min, bin_max, 101)

                    # Compute density histograms for both sample and target
                    hist_sample, bin_edges = np.histogram(data_sample, bins=bins, density=True)
                    hist_target, _ = np.histogram(data_target, bins=bins, density=True)
                    bin_width = np.diff(bin_edges)

                    # Calculate the histogram overlap metric (area of intersection)
                    overlap = np.sum(np.minimum(hist_sample, hist_target) * bin_width)

                    ax[i, j].hist(data_sample, bins=100, density=True, alpha=0.5, label='Samples')
                    ax[i, j].hist(data_target, bins=100, density=True, alpha=0.5, label='Targets')
                    
                    dof_label = idx+1
                    ax[i, j].set_title(f'{part} DOF {dof_label}\nOverlap: {overlap:.2f}')
                else:
                    ax[i, j].axis('off')

        ax[0, 0].legend()
        plt.tight_layout()
        # Save current figure to the PDF
        pdf.savefig(fig)
        print(f"Figure for {part} added to {pdf_filename}")
        plt.close(fig)

print(f"All figures saved in {pdf_filename}")
