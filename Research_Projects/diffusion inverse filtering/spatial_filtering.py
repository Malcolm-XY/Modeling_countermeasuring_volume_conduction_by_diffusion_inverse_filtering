# -*- coding: utf-8 -*-
"""
Created on Tue Jul 21 01:01:26 2026

@author: 18307
"""

import numpy as np

import feature_engineering
from utils import utils_feature_loading
from utils import utils_visualization

# %% apply filters
def estimate_sigma_from_dm_knn(distance_matrix, k=3):
    """
    Estimate the Gaussian-kernel sigma from a distance matrix based on the mean K-nearest-neighbor (KNN) distance.
    
    Parameters:
    distance_matrix: Distance matrix with shape (N, N).
    k: Number of nearest neighbors (default: the 3 nearest neighbors).
    
    Returns:
    sigma: Estimated standard-deviation parameter sigma.
    """
    # Ensure the input is a NumPy array
    dm = np.array(distance_matrix)
    num_nodes = dm.shape[0]
    
    # Robustness check: k must not exceed the maximum available number of neighbors
    if k >= num_nodes:
        raise ValueError(f"k ({k}) must be smaller than the total number of electrodes ({num_nodes})")
    
    # 1. Replace diagonal zeros with infinity (np.inf) to avoid interfering with nearest-neighbor selection
    dm_no_diag = dm.copy()
    np.fill_diagonal(dm_no_diag, np.inf)
    
    # 2. Use np.partition to find the k smallest distances in each row
    # np.partition moves the k smallest values to the left side of the array (not necessarily in sorted order)
    knn_distances = np.partition(dm_no_diag, k, axis=1)[:, :k]
    
    # 3. Compute the mean distance to the k nearest neighbors for each electrode
    # First average the KNN distances for each electrode by row, then take the global mean across all electrodes
    avg_knn_distance = np.mean(knn_distances)
    
    # 4. Set sigma based on the Gaussian-kernel scale
    # With multiple neighbors, the mean distance is usually slightly larger than when using only the nearest neighbor (NN),
    # providing a smoother reference scale
    sigma = avg_knn_distance
    
    return sigma

# Diffusion inverse filtering; The proposed method
def apply_diffusion_inverse_filtering(matrix, distance_matrix,
                                      filtering_params={"filter": "DIF",
                                                        "sigma": "knn_median", "k": 3,
                                                        "kernel_normalization": True,
                                                        "lambda_reg": 0.018873918221350976,
                                                        "lateral_mode": "bilateral",}):
    matrix = np.array(matrix, dtype=float, copy=True)
    distance_matrix = np.array(distance_matrix, dtype=float, copy=True)
    # Avoid zero distances
    distance_matrix = np.where(distance_matrix == 0, 1e-6, distance_matrix)
    
    sigma, k = filtering_params.get("sigma", None), int(filtering_params.get("k", 3))
    
    lambda_reg = float(filtering_params.get("lambda_reg", 0.01))
    kernel_normalization = bool(filtering_params.get("kernel_normalization", True))
    lateral_mode = str(filtering_params.get("lateral_mode", "bilateral"))
    
    if isinstance(sigma, (int, float)):
        pass  # use directly
    elif sigma == "mean_nonzero" or sigma is None:
        sigma = np.mean(distance_matrix[distance_matrix > 1e-5])
    elif sigma == "knn_median":
        sigma = estimate_sigma_from_dm_knn(distance_matrix, k)
    else:
        raise ValueError(f"Unknown sigma mode: {sigma}")

    # Step 1: Construct Gaussian kernel (W)    
    W = np.exp(-np.square(distance_matrix) / (2 * sigma ** 2))

    if kernel_normalization:
        D_inv_sqrt = 1.0 / np.sqrt(W.sum(axis=1) + 1e-12)
        W = W * np.outer(D_inv_sqrt, D_inv_sqrt)
        
    G, I = W, np.eye(W.shape[0])
    
    # Step 2: Resolve residual kernel (Tikhonov regularized inverse)
    try:
        residual_kernel = np.linalg.inv(G.T @ G + lambda_reg * I) @ G.T
    except np.linalg.LinAlgError:
        print("LinAlgError: fallback to pseudo-inverse")
        residual_kernel = np.linalg.pinv(G)
    
    # Test
    # utils_visualization.draw_projection(distance_matrix, "distance_matrix")
    # utils_visualization.draw_projection(residual_kernel, "residual_kernel")
    
    # Step 3: Apply filtering
    if lateral_mode == "bilateral":
        filtered_matrix = residual_kernel @ matrix @ residual_kernel.T
    elif lateral_mode == "unilateral":
        filtered_matrix = residual_kernel @ matrix
    else:
        raise ValueError(f"Unknown lateral_mode: {lateral_mode}")
    
    return filtered_matrix

# Graph spectral filtering-FO
def apply_graph_spectral_filtering_fo(matrix, distance_matrix,
                                      filtering_params={"filter": "GSF-FO",
                                                        "sigma": "knn_median", "k": 3,
                                                        "kernel_normalization": False,
                                                        "laplacian_normalization": True,
                                                        "alpha": 1, "mode": "highpass",
                                                        "lateral_mode": "bilateral"}):
    matrix = np.array(matrix, dtype=float, copy=True)
    distance_matrix = np.array(distance_matrix, dtype=float, copy=True)
    
    sigma, k = filtering_params.get("sigma", None), int(filtering_params.get("k", 3))
    
    kernel_normalization = bool(filtering_params.get("kernel_normalization", False))
    laplacian_normalization = bool(filtering_params.get("laplacian_normalization", True))
    
    alpha = float(filtering_params.get("alpha", 1))
    mode = str(filtering_params.get("mode", "highpass")) # "lowpass" or "highpass"
    lateral_mode = str(filtering_params.get("lateral_mode", "bilateral")) # 'unilateral' or 'bilateral'
    
    if isinstance(sigma, (int, float)):
        pass  # use directly
    elif sigma == "mean_nonzero" or sigma is None:
        sigma = np.mean(distance_matrix[distance_matrix > 0])
    elif sigma == "knn_median":
        sigma = estimate_sigma_from_dm_knn(distance_matrix, k)
    else:
        raise ValueError(f"Unknown sigma mode: {sigma}")
    
    # Avoid division by zero
    distance_matrix = np.where(distance_matrix == 0, 1e-6, distance_matrix)

    # Step 2: Construct adjacency matrix W (Gaussian kernel)
    W = np.exp(-np.square(distance_matrix) / (2 * sigma ** 2))
    np.fill_diagonal(W, 0)
    
    if kernel_normalization:
        D_inv_sqrt = 1.0 / np.sqrt(W.sum(axis=1) + 1e-12)
        W = W * np.outer(D_inv_sqrt, D_inv_sqrt)
    
    # Step 3: Compute Laplacian matrix L
    D = np.diag(W.sum(axis=1))
    if laplacian_normalization:
        d_inv_sqrt = np.diag(1.0 / np.sqrt(np.diag(D)))
        L = np.eye(W.shape[0]) - d_inv_sqrt @ W @ d_inv_sqrt
    else:
        L = D - W

    # Step 4: Construct filter matrix
    I = np.eye(W.shape[0])
    if mode == "lowpass":
        F = I - alpha * L
    elif mode == "highpass":
        F = alpha * L
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Step 5: Apply filtering
    if lateral_mode == "bilateral":
        filtered_matrix = F @ matrix @ F.T
    elif lateral_mode == "unilateral":
        filtered_matrix = F @ matrix
    else:
        raise ValueError(f"Unknown lateral_mode: {lateral_mode}")

    return filtered_matrix

# Graph spectral filteirng-HK
def apply_graph_spectral_filtering_hk(matrix, distance_matrix,
                                      filtering_params={"filter": "GSF-HK",
                                                        "sigma": "knn_median", "k": 3,
                                                        "kernel_normalization": False,
                                                        "laplacian_normalization": True,
                                                        "t": 1, "mode": "highpass",
                                                        "lateral_mode": "bilateral"}):
    matrix = np.array(matrix, dtype=float, copy=True)
    distance_matrix = np.array(distance_matrix, dtype=float, copy=True)
    
    sigma, k = filtering_params.get("sigma", None), int(filtering_params.get("k", 3))
    
    kernel_normalization = bool(filtering_params.get("kernel_normalization", False))
    laplacian_normalization = bool(filtering_params.get("laplacian_normalization", True))
    
    t = float(filtering_params.get("t", 1))
    mode = str(filtering_params.get("mode", "highpass")) # "lowpass" or "highpass"
    lateral_mode = str(filtering_params.get("lateral_mode", "bilateral")) # 'unilateral' or 'bilateral'
    
    if isinstance(sigma, (int, float)):
        pass  # use directly
    elif sigma == "mean_nonzero" or sigma is None:
        sigma = np.mean(distance_matrix[distance_matrix > 0])
    elif sigma == "knn_median":
        sigma = estimate_sigma_from_dm_knn(distance_matrix, k)
    else:
        raise ValueError(f"Unknown sigma mode: {sigma}")

    # Step 1: Construct adjacency matrix W (Gaussian kernel)
    distance_matrix = np.where(distance_matrix == 0, 1e-6, distance_matrix)
    
    # Step 2: Construct adjacency matrix W (Gaussian kernel)
    W = np.exp(-np.square(distance_matrix) / (2 * sigma ** 2))
    np.fill_diagonal(W, 0)
    
    if kernel_normalization:
        D_inv_sqrt = 1.0 / np.sqrt(W.sum(axis=1) + 1e-12)
        W = W * np.outer(D_inv_sqrt, D_inv_sqrt)
    
    # Step 3: Compute Laplacian matrix L
    D = np.diag(W.sum(axis=1))
    if laplacian_normalization:
        d_inv_sqrt = np.diag(1.0 / np.sqrt(np.diag(D)))
        L = np.eye(W.shape[0]) - d_inv_sqrt @ W @ d_inv_sqrt
    else:
        L = D - W
    
    # Step 4: Spectral decomposition of L
    eigenvalues, eigenvectors = np.linalg.eigh(L)
    idx = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # Step 5: Construct exponential filter
    if mode == "lowpass":
        h_lambda = np.exp(-t * eigenvalues)      # Low-pass: keep smooth components
    elif mode == "highpass":
        h_lambda = 1 - np.exp(-t * eigenvalues)  # High-pass: remove smooth components
    else:
        raise ValueError("Invalid mode. Use 'lowpass' or 'highpass'.")

    H = eigenvectors @ np.diag(h_lambda) @ eigenvectors.T

    # Step 6: Apply filtering
    if lateral_mode == "bilateral":
        filtered_matrix = H @ matrix @ H.T
    elif lateral_mode == "unilateral":
        filtered_matrix = H @ matrix
    else:
        raise ValueError(f"Unknown lateral_mode: {lateral_mode}")

    return filtered_matrix

# %% apply filters on fcs
def fcs_filtering_common(fcs,
                         projection_params={"source": "auto", "type": "3d_euclidean", "montage": "seed"},
                         filtering_params={"filter": "DIF",
                                           "sigma": "knn_median", "k": 3,
                                           "kernel_normalization": True,
                                           "lambda_reg": 0.018873918221350976,
                                           "lateral_mode": "bilateral",}, 
                         node_retention_list=None,
                         visualize=False):
    
    # Step 1: Compute spatial distance matrix
    montage = projection_params.get("montage")
    
    _, distance_matrix = feature_engineering.compute_distance_matrix(montage, projection_params=projection_params)
    distance_matrix = feature_engineering.normalize_matrix(distance_matrix)

    if node_retention_list is not None:
        distance_matrix = distance_matrix[node_retention_list, :][:, node_retention_list]
    
    # Step 2: Retrieve filter type
    apply_filter = filtering_params.get("filter")
    if apply_filter is None:
        raise ValueError("No filter specified")
        
    # Step 3: Apply filtering to each FC matrix
    filter_functions = {"DIF": apply_diffusion_inverse_filtering,
                        "GSF-FO": apply_graph_spectral_filtering_fo,
                        "GSF-HK": apply_graph_spectral_filtering_hk,}
    
    filter_func = filter_functions[apply_filter]
    
    if fcs.ndim == 2:
        fcs_filtered = filter_func(matrix=fcs, distance_matrix=distance_matrix,
                                   filtering_params=filtering_params)
    elif fcs.ndim == 3:
        fcs_filtered = np.array([
            filter_func(matrix=fc, distance_matrix=distance_matrix, filtering_params=filtering_params) for fc in fcs ])
        
    else:
        raise ValueError(f"Wrong dim: {fcs.ndim}")
    
    # Additioanl step: Visualization
    if visualize:
        if fcs.ndim == 2:
            utils_visualization.draw_projection(fcs)
            utils_visualization.draw_projection(fcs_filtered)
        elif fcs.ndim == 3:
            average = np.mean(fcs, axis=0)
            utils_visualization.draw_projection(average)
            average_filtered = np.mean(fcs_filtered, axis=0)
            utils_visualization.draw_projection(average_filtered)
        
    return np.stack(fcs_filtered)

# %% ================= Usage; test
if __name__ == "__main__":
    # Plot settings
    channel_names = utils_feature_loading.read_distribution("seed")["channel"].tolist()
    plot_settings = {"xticklabels": channel_names, "yticklabels": channel_names,
                     "show_colorbar": True, "max_labels": 20,
                     "title": "Functional Connectivity Matrix, \n averaged across temporal windows, for SEED)",
                     "title_position": "upper", "cmap": "viridis",} # cmap="RdBu_r", cmap="viridis"
    
    for fre_band in ["alpha", "beta", "gamma"]:
    # Construct samples
        fcs_sample = utils_feature_loading.read_fcs("seed", "sub1ex1", "pcc")[fre_band]
        fcs_filtered_sample = fcs_filtering_common(fcs_sample, visualize=False)
        
        # Set the diagonal to NaN for plotting
        fcs_sample_averaged = np.mean(fcs_sample, axis=0)
        np.fill_diagonal(fcs_sample_averaged, np.nan)
        
        fcs_filtered_sample_averaged = np.mean(fcs_filtered_sample, axis=0)
        np.fill_diagonal(fcs_filtered_sample_averaged, np.nan)
        
        # Plotting
        plot_settings["title"] = f"Original Observed Functional Connectivity Matrix, \n averaged across temporal windows ({fre_band}, SEED)"
        utils_visualization.draw_projection(fcs_sample_averaged, **plot_settings)
        
        plot_settings["title"] = f"Spatial Filtered Functional Connectivity Matrix, \n averaged across temporal windows ({fre_band}, SEED)"
        utils_visualization.draw_projection(fcs_filtered_sample_averaged, **plot_settings)