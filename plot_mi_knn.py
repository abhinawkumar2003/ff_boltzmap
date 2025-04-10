import numpy as np
import matplotlib.pyplot as plt
from scipy.special import digamma
from sklearn.neighbors import NearestNeighbors

def mutual_information_knn(x, y, k=3):
    """
    Estimate the mutual information between two variables using a k-nearest neighbor approach (Kraskov estimator).
    
    Parameters:
        x, y: 1D numpy arrays of the same length.
        k: Number of nearest neighbors to consider.
        
    Returns:
        mi: The estimated mutual information (in nats) between x and y.
    """
    # Ensure the variables are column vectors
    x = x.reshape(-1, 1)
    y = y.reshape(-1, 1)
    data = np.hstack((x, y))
    n_samples = data.shape[0]
    
    # Build the k-NN tree for the joint data using the Chebyshev (max) norm
    nn = NearestNeighbors(n_neighbors=k+1, metric='chebyshev')
    nn.fit(data)
    distances, indices = nn.kneighbors(data)
    # The kth nearest neighbor distance for each sample (skip the first column, which is the point itself)
    epsilons = distances[:, k]
    
    # For each point, count the number of neighbors in the marginal spaces within the distance epsilon
    n_x = np.empty(n_samples)
    n_y = np.empty(n_samples)
    
    for i in range(n_samples):
        # Count points in x within epsilon (excluding the point itself)
        n_x[i] = np.sum(np.abs(x - x[i]) <= epsilons[i] - 1e-15) - 1
        n_y[i] = np.sum(np.abs(y - y[i]) <= epsilons[i] - 1e-15) - 1
    
    # Estimate mutual information using Kraskov's estimator
    mi = digamma(k) - np.mean(digamma(n_x + 1) + digamma(n_y + 1)) + digamma(n_samples)
    return mi

# Define the datasets and their file paths
datasets = {
    "BB_c":    r'/Users/u0819028/Desktop/project/ff_assembly/analysis/BB_c_BAT_samples_targets.npz',
    "SC1_BAT": r'/Users/u0819028/Desktop/project/ff_assembly/analysis/SC1_BAT_samples_targets.npz',
    "SC2_BAT": r'/Users/u0819028/Desktop/project/ff_assembly/analysis/SC2_BAT_samples_targets.npz',
    "SC3_BAT": r'/Users/u0819028/Desktop/project/ff_assembly/analysis/SC3_BAT_samples_targets.npz',
    "BB_n":    r'/Users/u0819028/Desktop/project/ff_assembly/analysis/BB_n_BAT_samples_targets.npz',
}

k = 3  # Number of nearest neighbors to use in the MI estimation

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
            mi = mutual_information_knn(x, y, k=k)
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
            mi = mutual_information_knn(x, y, k=k)
            mi_matrix_targets[i, j] = mi
            mi_matrix_targets[j, i] = mi  # symmetric matrix

    # --- Compute the Difference ---
    diff_mi = mi_matrix_samples - mi_matrix_targets

    # --- Plot Samples MI ---
    im_samples = axs_samples[idx].imshow(mi_matrix_samples, cmap='viridis', interpolation='nearest')
    axs_samples[idx].set_title(f"kNN MI (Samples) - {dataset_name}", fontsize=14)
    axs_samples[idx].set_xticks(np.arange(num_dofs))
    axs_samples[idx].set_yticks(np.arange(num_dofs))
    axs_samples[idx].set_xticklabels([f"DOF {i+1}" for i in range(num_dofs)], rotation=45, fontsize=10)
    axs_samples[idx].set_yticklabels([f"DOF {i+1}" for i in range(num_dofs)], fontsize=10)
    cbar_samples = fig_samples.colorbar(im_samples, ax=axs_samples[idx], fraction=0.046, pad=0.04)
    cbar_samples.ax.tick_params(labelsize=10)
    
    # --- Plot Targets MI ---
    im_targets = axs_targets[idx].imshow(mi_matrix_targets, cmap='viridis', interpolation='nearest')
    axs_targets[idx].set_title(f"kNN MI (Targets) - {dataset_name}", fontsize=14)
    axs_targets[idx].set_xticks(np.arange(num_dofs_targets))
    axs_targets[idx].set_yticks(np.arange(num_dofs_targets))
    axs_targets[idx].set_xticklabels([f"DOF {i+1}" for i in range(num_dofs_targets)], rotation=45, fontsize=10)
    axs_targets[idx].set_yticklabels([f"DOF {i+1}" for i in range(num_dofs_targets)], fontsize=10)
    cbar_targets = fig_targets.colorbar(im_targets, ax=axs_targets[idx], fraction=0.046, pad=0.04)
    cbar_targets.ax.tick_params(labelsize=10)
    
    # --- Plot Difference (Samples MI - Targets MI) ---
    im_diff = axs_diff[idx].imshow(diff_mi, cmap='coolwarm', interpolation='nearest')
    axs_diff[idx].set_title(f"Difference kNN MI (Samples - Targets) - {dataset_name}", fontsize=14)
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
fig_samples.savefig("kNN_MI_Samples.png", dpi=300)
fig_targets.savefig("kNN_MI_Targets.png", dpi=300)
fig_diff.savefig("kNN_MI_Difference.png", dpi=300)

plt.show()

