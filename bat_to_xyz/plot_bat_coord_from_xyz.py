import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

def load_npz_files(molecule_parts):
    return {
        part: np.load(f"{part}_BAT_samples_targets.npz") if part in ['BB_c', 'BB_n']
        else np.load(f"{part.split('_')[0]}_BAT_samples_targets.npz")
        for part in molecule_parts
    }

# Define molecule parts
molecule_parts = ['BB_c', 'SC1_c', 'SC2_c', 'SC3_c', 'BB_n', 'SC1_n', 'SC2_n', 'SC3_n']

# Load target NPZ files using the provided function
target_npz_files = load_npz_files(molecule_parts)

# Create a PdfPages object to save all figures to one PDF file
with PdfPages('output_xyz_to_bat_fig_comaprison.pdf') as pdf:
    # Loop over each molecule part to process and plot
    for part in molecule_parts:
        # Load sample data from the corresponding file (e.g., "BB_c_samples_bat_from_xyz.npz")
        sample_file = f"{part}_samples_bat_from_xyz.npz"
        sample_npz = np.load(sample_file)
        
        # Exclude the first 9 columns for all others except BB_c
        if part == 'BB_c':
            sample_data = sample_npz['samples'][:, :]
        else:
            sample_data = sample_npz['samples'][:, 9:]
        
        # Load target data from the pre-loaded NPZ files
        targets_all = target_npz_files[part]['targets']
        
        # Apply slicing rules for targets:
        # - For backbone parts ('BB_c', 'BB_n'): use full targets.
        # - For parts with '_c': take the first 120000 rows.
        # - For parts with '_n': take rows starting at 120000.
        if part in ['BB_c']:
            target_data = targets_all[:,9:]  # use full targets for backbone parts
        elif part in ['BB_n']:
            target_data = targets_all[:]
        else:
            target_data = targets_all[:120000] if '_c' in part else targets_all[120000:]
    
        # Use the minimum number of DOFs between sample_data and target_data to avoid indexing errors
        num_dof = min(sample_data.shape[1], target_data.shape[1])
        rows = int(np.ceil(num_dof / 6))
        cols = min(6, num_dof)
        
        # Create a grid of subplots for the histogram comparison
        fig, axs = plt.subplots(rows, cols, figsize=(20, 3 * rows))
        axs = np.atleast_2d(axs)  # Ensure axs is 2D for consistent indexing
        
        # Loop over each DOF (column) and plot the histograms
        for i in range(rows):
            for j in range(cols):
                idx = i * 6 + j
                if idx < num_dof:
                    # Extract the data for the current DOF
                    data_sample = sample_data[:, idx]
                    data_target = target_data[:, idx]
                    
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
                    
                    # Plot the histograms
                    axs[i, j].hist(data_sample, bins=bins, density=True, alpha=0.7, label='Sample')
                    axs[i, j].hist(data_target, bins=bins, density=True, alpha=0.5, label='Target')
                    # Adjust DOF label, exclude first 9 
                    dof_label = idx + 10
                    axs[i, j].set_title(f'{part} DOF {dof_label}\nOverlap: {overlap:.2f}')
                    
                    # Add legend only on the first subplot
                    if i == 0 and j == 0:
                        axs[i, j].legend()
                else:
                    axs[i, j].axis('off')
        
        # Adjust layout and add an overall title for the current part
        plt.tight_layout()
        plt.suptitle(f'Histogram Overlap for {part}', fontsize=16, y=1.02)
        # Save the current figure as a new page in the PDF
        pdf.savefig(fig)
        plt.show()
        plt.close(fig)

