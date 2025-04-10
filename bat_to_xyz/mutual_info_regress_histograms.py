import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_selection import mutual_info_regression

import numpy as np
from sklearn.feature_selection import mutual_info_regression

from joblib import Parallel, delayed

def compute_mi_matrix(data, random_state=0, n_jobs=-1):
    n_features = data.shape[1]
    mi_matrix = np.zeros((n_features, n_features))
    
    def compute_mi(i, j):
        X = data[:, [i]]
        y = data[:, j]
        return mutual_info_regression(X, y, random_state=random_state)[0]
    
    # Parallelize upper triangle computations
    results = Parallel(n_jobs=n_jobs)(
        delayed(compute_mi)(i, j) 
        for i in range(n_features) 
        for j in range(i + 1, n_features)
    )
    
    # Reconstruct matrix from results
    idx = 0
    for i in range(n_features):
        for j in range(i + 1, n_features):
            mi = results[idx]
            mi_matrix[i, j] = mi
            mi_matrix[j, i] = mi
            idx += 1
    
    return mi_matrix

'''
def compute_mi_matrix(data, random_state=0):
    """
    Compute a mutual information matrix for each pair of columns in data using mutual_info_regression.
    
    Parameters:
        data : 2D numpy array of shape (n_samples, n_features)
        random_state : int, random seed for reproducibility
    
    Returns:
        mi_matrix : 2D numpy array of shape (n_features, n_features)
    """
    n_features = data.shape[1]
    mi_matrix = np.zeros((n_features, n_features))
    for i in range(n_features):
        for j in range(i+1, n_features):
            # mutual_info_regression expects X as 2D array and y as 1D array.
            mi = mutual_info_regression(data[:, i].reshape(-1, 1), data[:, j],
                                        random_state=random_state)[0]
            mi_matrix[i, j] = mi
            mi_matrix[j, i] = mi  # Ensure symmetry
    return mi_matrix
'''
def compute_and_save_mi(datasets, output_file="mi_results.npz"):
    """
    Compute MI matrices for each dataset, then save the results in a single .npz file.
    
    The saved file will have keys of the form:
        <dataset_name>_samples, <dataset_name>_targets, <dataset_name>_diff
    """
    mi_results = {}
    for dataset_name, file_path in datasets.items():
        data = np.load(file_path)
        samples = data['samples']
        targets = data['targets']
    
        mi_matrix_samples = compute_mi_matrix(samples, random_state=0)
        mi_matrix_targets = compute_mi_matrix(targets, random_state=0)
        diff_mi = mi_matrix_samples - mi_matrix_targets
        
        mi_results[dataset_name + '_samples'] = mi_matrix_samples
        mi_results[dataset_name + '_targets'] = mi_matrix_targets
        mi_results[dataset_name + '_diff'] = diff_mi
        
    np.savez(output_file, **mi_results)
    print(f"MI data saved to {output_file}")

def plot_mi_data(mi_results, dataset_name, samples_shape, targets_shape, vmin=0, vmax=0.3):
    """
    Load MI data from the mi_results dictionary and plot the MI matrices for a single dataset.
    
    Parameters:
        mi_results: dict-like object loaded from .npz file.
        dataset_name: string key for the dataset (e.g. "BB_c", "SC1_BAT", etc.).
        samples_shape: shape of the samples array (to set tick labels).
        targets_shape: shape of the targets array (to set tick labels).
        vmin, vmax: color scale limits for the Samples and Targets plots.
    """
    # --- Plot MI for Samples ---
    fig_samples, ax_samples = plt.subplots(figsize=(8, 6))
    im_samples = ax_samples.imshow(mi_results[dataset_name + '_samples'],
                                   cmap='viridis', interpolation='nearest',
                                   vmin=vmin, vmax=vmax)
    ax_samples.set_title(f"mutual_info_regression MI (Samples) - {dataset_name}", fontsize=14)
    ax_samples.set_xticks(np.arange(samples_shape[1]))
    ax_samples.set_yticks(np.arange(samples_shape[1]))
    ax_samples.set_xticklabels([f"DOF {i+1}" for i in range(samples_shape[1])],
                               rotation=45, fontsize=10)
    ax_samples.set_yticklabels([f"DOF {i+1}" for i in range(samples_shape[1])],
                               fontsize=10)
    fig_samples.colorbar(im_samples, ax=ax_samples, fraction=0.046, pad=0.04)
    fig_samples.savefig(f"mutual_info_regression_MI_Samples_{dataset_name}.png", dpi=300)

    # --- Plot MI for Targets ---
    fig_targets, ax_targets = plt.subplots(figsize=(8, 6))
    im_targets = ax_targets.imshow(mi_results[dataset_name + '_targets'],
                                   cmap='viridis', interpolation='nearest',
                                   vmin=vmin, vmax=vmax)
    ax_targets.set_title(f"mutual_info_regression MI (Targets) - {dataset_name}", fontsize=14)
    ax_targets.set_xticks(np.arange(targets_shape[1]))
    ax_targets.set_yticks(np.arange(targets_shape[1]))
    ax_targets.set_xticklabels([f"DOF {i+1}" for i in range(targets_shape[1])],
                               rotation=45, fontsize=10)
    ax_targets.set_yticklabels([f"DOF {i+1}" for i in range(targets_shape[1])],
                               fontsize=10)
    fig_targets.colorbar(im_targets, ax=ax_targets, fraction=0.046, pad=0.04)
    fig_targets.savefig(f"mutual_info_regression_MI_Targets_{dataset_name}.png", dpi=300)

    # --- Plot Difference (Samples MI - Targets MI) ---
    fig_diff, ax_diff = plt.subplots(figsize=(8, 6))
    im_diff = ax_diff.imshow(mi_results[dataset_name + '_diff'],
                             cmap='coolwarm', interpolation='nearest')
    ax_diff.set_title(f"Difference MI (Samples - Targets) - {dataset_name}", fontsize=14)
    ax_diff.set_xticks(np.arange(samples_shape[1]))
    ax_diff.set_yticks(np.arange(samples_shape[1]))
    ax_diff.set_xticklabels([f"DOF {i+1}" for i in range(samples_shape[1])],
                            rotation=45, fontsize=10)
    ax_diff.set_yticklabels([f"DOF {i+1}" for i in range(samples_shape[1])],
                            fontsize=10)
    fig_diff.colorbar(im_diff, ax=ax_diff, fraction=0.046, pad=0.04)
    fig_diff.savefig(f"mutual_info_regression_MI_Difference_{dataset_name}.png", dpi=300)
    
    plt.show()

'''
def plot_mi_data(mi_results, dataset_name, samples_shape, targets_shape, vmin=0, vmax=0.3):
    """
    Load MI data from the mi_results dictionary and plot the MI matrices.
    
    Parameters:
        mi_results: dict-like object loaded from .npz file.
        dataset_name: string key for the dataset.
        samples_shape: shape of the samples array (to set tick labels).
        targets_shape: shape of the targets array (to set tick labels).
        vmin, vmax: color scale limits for samples and targets plots.
    """
    # Plot MI for Samples
    fig_samples, ax_samples = plt.subplots(figsize=(8, 6))
    im_samples = ax_samples.imshow(mi_results[dataset_name + '_samples'], cmap='viridis', 
                                   interpolation='nearest', vmin=vmin, vmax=vmax)
    ax_samples.set_title(f"mutual_info_regression MI (Samples) - {dataset_name}", fontsize=14)
    ax_samples.set_xticks(np.arange(samples_shape[1]))
    ax_samples.set_yticks(np.arange(samples_shape[1]))
    ax_samples.set_xticklabels([f"DOF {i+1}" for i in range(samples_shape[1])], rotation=45, fontsize=10)
    ax_samples.set_yticklabels([f"DOF {i+1}" for i in range(samples_shape[1])], fontsize=10)
    fig_samples.colorbar(im_samples, ax=ax_samples, fraction=0.046, pad=0.04)
    fig_samples.savefig(f"saved_mutual_info_regression_MI_Samples_{dataset_name}.png", dpi=300)
    
    # Plot MI for Targets
    fig_targets, ax_targets = plt.subplots(figsize=(8, 6))
    im_targets = ax_targets.imshow(mi_results[dataset_name + '_targets'], cmap='viridis', 
                                   interpolation='nearest', vmin=vmin, vmax=vmax)
    ax_targets.set_title(f"mutual_info_regression MI (Targets) - {dataset_name}", fontsize=14)
    ax_targets.set_xticks(np.arange(targets_shape[1]))
    ax_targets.set_yticks(np.arange(targets_shape[1]))
    ax_targets.set_xticklabels([f"DOF {i+1}" for i in range(targets_shape[1])], rotation=45, fontsize=10)
    ax_targets.set_yticklabels([f"DOF {i+1}" for i in range(targets_shape[1])], fontsize=10)
    fig_targets.colorbar(im_targets, ax=ax_targets, fraction=0.046, pad=0.04)
    fig_targets.savefig(f"saved_mutual_info_regression_MI_Targets_{dataset_name}.png", dpi=300)
    
    # Plot Difference (Samples MI - Targets MI)
    fig_diff, ax_diff = plt.subplots(figsize=(8, 6))
    im_diff = ax_diff.imshow(mi_results[dataset_name + '_diff'], cmap='coolwarm', 
                             interpolation='nearest')
    ax_diff.set_title(f"Difference MI (Samples - Targets) - {dataset_name}", fontsize=14)
    ax_diff.set_xticks(np.arange(samples_shape[1]))
    ax_diff.set_yticks(np.arange(samples_shape[1]))
    ax_diff.set_xticklabels([f"DOF {i+1}" for i in range(samples_shape[1])], rotation=45, fontsize=10)
    ax_diff.set_yticklabels([f"DOF {i+1}" for i in range(samples_shape[1])], fontsize=10)
    fig_diff.colorbar(im_diff, ax=ax_diff, fraction=0.046, pad=0.04)
    fig_diff.savefig(f"saved_mutual_info_regression_MI_Difference_{dataset_name}.png", dpi=300)
    
    plt.show()
'''

# -------------------------------
# Main script
# -------------------------------

# 1) Define the datasets and their file paths
datasets = {
    "BB_c":    r'/Users/u0819028/Desktop/project/ff_assembly/analysis/BB_c_BAT_samples_targets.npz',
    "SC1_BAT": r'/Users/u0819028/Desktop/project/ff_assembly/analysis/SC1_BAT_samples_targets.npz',
    "SC2_BAT": r'/Users/u0819028/Desktop/project/ff_assembly/analysis/SC2_BAT_samples_targets.npz',
    "SC3_BAT": r'/Users/u0819028/Desktop/project/ff_assembly/analysis/SC3_BAT_samples_targets.npz',
    "BB_n":    r'/Users/u0819028/Desktop/project/ff_assembly/analysis/BB_n_BAT_samples_targets.npz',
}

# 2) Compute and save MI matrices for each dataset into a single .npz file
compute_and_save_mi(datasets, output_file="mi_results.npz")

# 3) Load the saved MI data
mi_results = np.load("mi_results.npz")

# 4) For each dataset, load its .npz file to get shapes and then plot
for dataset_name, file_path in datasets.items():
    data = np.load(file_path)
    samples = data['samples']
    targets = data['targets']
    # Plot the MI data for the current dataset
    plot_mi_data(mi_results, dataset_name, samples.shape, targets.shape)
