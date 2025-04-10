import numpy as np
import matplotlib.pyplot as plt

def mutual_information_hist(x, y, bins=100):
    """
    Compute mutual information between two variables using a 2D histogram.
    
    Parameters:
        x, y: 1D numpy arrays of the same length.
        bins: Number of bins for the histogram.
    
    Returns:
        mi: The mutual information (in nats) between x and y.
    """
    # Compute the joint histogram
    joint_hist, x_edges, y_edges = np.histogram2d(x, y, bins=bins)

    # Convert histogram counts to joint probability distribution
    joint_prob = joint_hist / np.sum(joint_hist)

    # Compute marginal probabilities
    p_x = np.sum(joint_prob, axis=1)
    p_y = np.sum(joint_prob, axis=0)

    # Compute mutual information using the definition:
    # I(X;Y) = sum_{i,j} p(x_i,y_j) * log( p(x_i,y_j) / (p(x_i)*p(y_j)) )
    mi = 0.0
    for i in range(joint_prob.shape[0]):
        for j in range(joint_prob.shape[1]):
            if joint_prob[i, j] > 0:  # only sum over nonzero probabilities
                mi += joint_prob[i, j] * np.log(joint_prob[i, j] / (p_x[i] * p_y[j]))
    return mi

# Define the datasets and their file paths
datasets = {
    "BB_c":    r'/Users/u0819028/Desktop/project/ff_assembly/analysis/BB_c_BAT_samples_targets.npz',
    "SC1_BAT": r'/Users/u0819028/Desktop/project/ff_assembly/analysis/SC1_BAT_samples_targets.npz',
    "SC2_BAT": r'/Users/u0819028/Desktop/project/ff_assembly/analysis/SC2_BAT_samples_targets.npz',
    "SC3_BAT": r'/Users/u0819028/Desktop/project/ff_assembly/analysis/SC3_BAT_samples_targets.npz',
    "BB_n":    r'/Users/u0819028/Desktop/project/ff_assembly/analysis/BB_n_BAT_samples_targets.npz',
}

bins = 100  # Number of bins for MI computation

# Create figures for Samples MI, Targets MI, and the Difference (Samples - Targets)
nrows, ncols = 3, 2
fig_samples, axs_samples = plt.subplots(nrows, ncols, figsize=(16, 18))
axs_samples = axs_samples.flatten()

fig_targets, axs_targets = plt.subplots(nrows, ncols, figsize=(16, 18))
axs_targets = axs_targets.flatten()

fig_diff, axs_diff = plt.subplots(nrows, ncols, figsize=(16, 18))
axs_diff = axs_diff.flatten()

for idx, (dataset_name, file_path) in enumerate(datasets.items()):
    # Load the dataset
    data = np.load(file_path)

    # --- Compute MI for Samples ---
    samples = data['samples']
    num_dofs = samples.shape[1]
    mi_matrix_samples = np.zeros((num_dofs, num_dofs))

    for i in range(num_dofs):
        for j in range(i + 1, num_dofs):
            x = samples[:, i]
            y = samples[:, j]
            mi = mutual_information_hist(x, y, bins=bins)
            mi_matrix_samples[i, j] = mi
            mi_matrix_samples[j, i] = mi  # symmetric matrix

    # --- Compute MI for Targets ---
    targets = data['targets']
    num_dofs_targets = targets.shape[1]
    mi_matrix_targets = np.zeros((num_dofs_targets, num_dofs_targets))

    for i in range(num_dofs_targets):
        for j in range(i + 1, num_dofs_targets):
            x = targets[:, i]
            y = targets[:, j]
            mi = mutual_information_hist(x, y, bins=bins)
            mi_matrix_targets[i, j] = mi
            mi_matrix_targets[j, i] = mi  # symmetric matrix

    # --- Compute the Difference ---
    diff_mi = mi_matrix_samples - mi_matrix_targets

    # --- Plot Samples MI ---
    im_samples = axs_samples[idx].imshow(mi_matrix_samples, cmap='viridis', interpolation='nearest')
    axs_samples[idx].set_title(f"MI Histogram (Samples) - {dataset_name}", fontsize=14)
    axs_samples[idx].set_xticks(np.arange(num_dofs))
    axs_samples[idx].set_yticks(np.arange(num_dofs))
    axs_samples[idx].set_xticklabels([f"DOF {i+1}" for i in range(num_dofs)], rotation=45, fontsize=10)
    axs_samples[idx].set_yticklabels([f"DOF {i+1}" for i in range(num_dofs)], fontsize=10)
    cbar_samples = fig_samples.colorbar(im_samples, ax=axs_samples[idx], fraction=0.046, pad=0.04)
    cbar_samples.ax.tick_params(labelsize=10)

    # --- Plot Targets MI ---
    im_targets = axs_targets[idx].imshow(mi_matrix_targets, cmap='viridis', interpolation='nearest')
    axs_targets[idx].set_title(f"MI Histogram (Targets) - {dataset_name}", fontsize=14)
    axs_targets[idx].set_xticks(np.arange(num_dofs_targets))
    axs_targets[idx].set_yticks(np.arange(num_dofs_targets))
    axs_targets[idx].set_xticklabels([f"DOF {i+1}" for i in range(num_dofs_targets)], rotation=45, fontsize=10)
    axs_targets[idx].set_yticklabels([f"DOF {i+1}" for i in range(num_dofs_targets)], fontsize=10)
    cbar_targets = fig_targets.colorbar(im_targets, ax=axs_targets[idx], fraction=0.046, pad=0.04)
    cbar_targets.ax.tick_params(labelsize=10)

    # --- Plot Difference (Samples MI - Targets MI) ---
    im_diff = axs_diff[idx].imshow(diff_mi, cmap='coolwarm', interpolation='nearest')
    axs_diff[idx].set_title(f"Difference MI (Samples - Targets) - {dataset_name}", fontsize=14)
    axs_diff[idx].set_xticks(np.arange(num_dofs))
    axs_diff[idx].set_yticks(np.arange(num_dofs))
    axs_diff[idx].set_xticklabels([f"DOF {i+1}" for i in range(num_dofs)], rotation=45, fontsize=10)
    axs_diff[idx].set_yticklabels([f"DOF {i+1}" for i in range(num_dofs)], fontsize=10)
    cbar_diff = fig_diff.colorbar(im_diff, ax=axs_diff[idx], fraction=0.046, pad=0.04)
    cbar_diff.ax.tick_params(labelsize=10)

# Hide any unused subplots in each figure
for ax in axs_samples[len(datasets):]:
    ax.axis('off')
for ax in axs_targets[len(datasets):]:
    ax.axis('off')
for ax in axs_diff[len(datasets):]:
    ax.axis('off')

fig_samples.tight_layout()
fig_targets.tight_layout()
fig_diff.tight_layout()

# Save the figures to files
fig_samples.savefig("MI_Histogram_Samples.png", dpi=300)
fig_targets.savefig("MI_Histogram_Targets.png", dpi=300)
fig_diff.savefig("MI_Histogram_Difference.png", dpi=300)

plt.show()

