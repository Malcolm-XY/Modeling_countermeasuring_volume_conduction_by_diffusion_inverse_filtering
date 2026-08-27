# -*- coding: utf-8 -*-
"""
Created on Mon Jul  6 02:50:55 2026

@author: 18307
"""

import numpy as np

# %% Optimization; l_curve
def optimizer_lambda_l_curve(matrix, G, lambda_grid, lateral_mode='bilateral'):
    M = np.array(matrix, dtype=float, copy=False)
    G = np.array(G, dtype=float, copy=False)
    N = G.shape[0]
    I = np.eye(N)

    log_data = []
    log_sol = []
    
    GtG = G.T @ G
    Gt = G.T

    for lam in lambda_grid:
        try:
            P = np.linalg.inv(GtG + lam * I) @ Gt
        except np.linalg.LinAlgError:
            P = np.linalg.pinv(G)

        if lateral_mode == 'bilateral':
            F = P @ M @ P.T
            M_hat = G @ F @ G.T
        elif lateral_mode == 'unilateral':
            F = P @ M
            M_hat = G @ F
        else:
            raise ValueError(f"Unknown lateral_mode: {lateral_mode}")

        data_norm = max(np.linalg.norm(M_hat - M, ord='fro'), 1e-16)
        sol_norm  = max(np.linalg.norm(F,       ord='fro'), 1e-16)

        log_data.append(np.log10(data_norm))
        log_sol.append(np.log10(sol_norm))

    log_data = np.array(log_data)
    log_sol = np.array(log_sol)
    lambdas = np.array(lambda_grid)

    curvatures = np.zeros_like(lambdas, dtype=float)
    for i in range(1, len(lambdas) - 1):
        x1, y1 = log_data[i-1], log_sol[i-1]
        x2, y2 = log_data[i],   log_sol[i]
        x3, y3 = log_data[i+1], log_sol[i+1]

        area2 = abs((x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1))
        d12 = np.hypot(x2 - x1, y2 - y1)
        d23 = np.hypot(x3 - x2, y3 - y2)
        d13 = np.hypot(x3 - x1, y3 - y1)
        denom = d12 * d23 * d13

        curvatures[i] = (2.0 * area2 / denom) if denom > 0 else 0.0

    search_range = curvatures[1:-1]
    if len(search_range) > 0:
        idx_opt = int(np.argmax(search_range)) + 1
    else:
        idx_opt = 0
        
    lambda_opt = lambdas[idx_opt]

    diagnostics = {
        'lambda_grid': lambdas,
        'log_data_norms': log_data,
        'log_sol_norms': log_sol,
        'curvatures': curvatures,
        'idx_opt': idx_opt,
    }

    return lambda_opt, diagnostics

from spatial_filtering import estimate_sigma_from_dm_knn
def optimization_4_diffusion_inverse_l_curve(matrix, distance_matrix,
                                             filtering_params={"filter": "DIF",
                                                               "sigma": "knn_median", "k": 3,
                                                               "kernel_normalization": True,
                                                               "lambda_reg": 0.01,
                                                               "lateral_mode": "bilateral",},
                                             optimization_settings={"lambda_mode": "l_curve", # "fixed"
                                                                    "lambda_reg_dummy": 0.01,
                                                                    "lambda_min": 1e-6,
                                                                    "lambda_max": 1.0,
                                                                    "lambda_num": 20,
                                                                    "lateral_mode": "bilateral"}):

    matrix = np.array(matrix, dtype=float, copy=True)
    distance_matrix = np.array(distance_matrix, dtype=float, copy=True)
    distance_matrix = np.where(distance_matrix == 0, 1e-6, distance_matrix)
    
    sigma, k = filtering_params.get("sigma", None), int(filtering_params.get("k", 3))
    
    # lambda_reg = float(filtering_params.get("lambda_reg", 0.01))
    kernel_normalization = bool(filtering_params.get("kernel_normalization", True))
    lateral_mode = str(filtering_params.get("lateral_mode", "bilateral"))

    if isinstance(sigma, (int, float)):
        pass
    elif sigma == "mean_nonzero":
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
        
    # Start ------------
    # Search for best lambda_reg
    lambda_mode = optimization_settings.get("lambda_mode", "fixed")

    if lambda_mode == "l_curve":
        lam_min = optimization_settings.get("lambda_min", 1e-6)
        lam_max = optimization_settings.get("lambda_max", 1.0)
        lam_num = optimization_settings.get("lambda_num", 20)
        lambda_grid = np.logspace(np.log10(lam_min), np.log10(lam_max), lam_num)

        lambda_reg, diagnostics = optimizer_lambda_l_curve(
            matrix=matrix, G=G, lambda_grid=lambda_grid, lateral_mode=lateral_mode
        )
        print(f"Execute Optimization through -l_curve- Method with -lambda_reg- ranges of [{lam_min}, {lam_max}]")
    else:
        lambda_reg = float(optimization_settings.get("lambda_reg_dummy", 0.01))
        print(f"Execute -linalg.pinv()- with Fixed -lambda_reg-: lambda_reg={lambda_reg}")
      # End ------------

    # Step 2: Resolve residual kernel (Tikhonov regularized inverse)
    try:
        residual_kernel = np.linalg.inv(G.T @ G + lambda_reg * I) @ G.T
    except np.linalg.LinAlgError:
        print("LinAlgError: fallback to pseudo-inverse")
        residual_kernel = np.linalg.pinv(G)

    # Step 3: Apply filtering
    if lateral_mode == 'bilateral':
        filtered_matrix = residual_kernel @ matrix @ residual_kernel.T
    elif lateral_mode == 'unilateral':
        filtered_matrix = residual_kernel @ matrix
    else:
        raise ValueError(f"Unknown lateral_mode: {lateral_mode}")

    return filtered_matrix, diagnostics, sigma, lambda_reg

# %% Plotting
import matplotlib.pyplot as plt
def plot_l_curve_diagnostics(diagnostics_input):
    """
    Plot L-curve diagnostic figures, supporting overlays of 1 to 5 result sets.
    
    Parameters:
    diagnostics_input: Can be a single diagnostics dictionary,
                       or a list/tuple containing multiple diagnostics dictionaries (up to 5).
    """
    # Convert the input to a list for unified processing
    if isinstance(diagnostics_input, dict):
        diagnostics_list = [diagnostics_input]
    elif isinstance(diagnostics_input, (list, tuple)):
        diagnostics_list = list(diagnostics_input)
    else:
        raise TypeError("Input must be a dictionary or a list/tuple of dictionaries.")
        
    if len(diagnostics_list) > 5:
        print("Warning: More than 5 result sets are overlaid (currently {}). The figure may become crowded.".format(len(diagnostics_list)))
    
    plt.figure(figsize=(14, 6))
    
    # Prepare a set of base colors to ensure clear contrast among multiple curves
    colors = plt.cm.tab10(np.linspace(0, 1, 10)) 
    
    # ==================== Plot 1: Classical L-curve ====================
    plt.subplot(1, 2, 1)
    
    for i, diag in enumerate(diagnostics_list):
        # Extract data
        lambdas = diag['lambda_grid']
        log_data_norms = diag['log_data_norms']
        log_sol_norms = diag['log_sol_norms']
        idx_opt = diag['idx_opt']
        
        # Define labels
        run_label = f"Set {i+1}" if len(diagnostics_list) > 1 else "L-curve"
        color = colors[i]
        
        # Plot the main curve
        plt.plot(log_data_norms, log_sol_norms, '.-', color=color, markersize=6, alpha=0.8,
                 label=f'{run_label} Path')
        
        # Highlight the selected optimal lambda point
        plt.plot(log_data_norms[idx_opt], log_sol_norms[idx_opt], 'o', color=color, 
                 markeredgecolor='black', markersize=9, 
                 label=f'{run_label} Opt $\lambda$: {lambdas[idx_opt]:.2e}')
        
        # Annotate the two endpoints of the lambda grid only when few result sets are shown, to avoid overlap
        if len(diagnostics_list) <= 2:
            plt.text(log_data_norms[0], log_sol_norms[0], f' $\lambda_{{min}}$\n ({lambdas[0]:.1e})', 
                     fontsize=8, va='bottom', color=color)
            plt.text(log_data_norms[-1], log_sol_norms[-1], f' $\lambda_{{max}}$\n ({lambdas[-1]:.1e})', 
                     fontsize=8, va='top', color=color)
    
    plt.xlabel('Residual Norm $\log_{10}(\|G F G^T - M\|_F)$ (Data Fidelity)')
    plt.ylabel('Solution Norm $\log_{10}(\|F\|_F)$ (Regularization)')
    plt.title('L-curve Criterion')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(fontsize=9, loc='best')
    
    # ==================== Plot 2: Curvature versus Lambda ====================
    plt.subplot(1, 2, 2)
    
    for i, diag in enumerate(diagnostics_list):
        lambdas = diag['lambda_grid']
        curvatures = diag['curvatures']
        idx_opt = diag['idx_opt']
        
        run_label = f"Set {i+1}" if len(diagnostics_list) > 1 else "Curvature"
        color = colors[i]
        
        # Plot the curvature curve
        plt.semilogx(lambdas, curvatures, '.-', color=color, markersize=6, alpha=0.8,
                     label=f'{run_label}')
        
        # Mark the maximum-curvature location with a vertical dashed line
        plt.axvline(x=lambdas[idx_opt], color=color, linestyle='--', alpha=0.7,
                    label=f'{run_label} Opt ({lambdas[idx_opt]:.2e})')
    
    plt.xlabel('Regularization Parameter $\lambda$ (Log Scale)')
    plt.ylabel('Curvature')
    plt.title('Curvature vs. $\lambda$')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(fontsize=9, loc='best')
    
    plt.tight_layout()
    plt.show()

# %% ================= Usage
import feature_engineering as fe
from utils import utils_feature_loading as fl
def data_preparation(dataset_name, feature_name="pcc", err=1):
    # Parameters
    _projection_params={"source": "auto", "type": "3d_euclidean"} # "3d_spherical"
    _numbers = {"seed": 5, "dreamer": 8}
    _dataset_name = dataset_name
    _feature_name = feature_name
    _err = err

    # Read average functional matrices
    fcs_global_averaged = fl.read_fcs_global_average(_dataset_name, _feature_name, number=_numbers.get(_dataset_name, 5))

    fcs_alpha = fcs_global_averaged["alpha"]
    fcs_beta = fcs_global_averaged["beta"]
    fcs_gamma = fcs_global_averaged["gamma"]
    
    fcs_avg = fcs_alpha + fcs_beta + fcs_gamma #  np.mean([fcs_alpha, fcs_beta, fcs_gamma], axis=0)

    # Node strengths of functional matrices
    ele_strengths = np.mean(np.abs(fcs_avg), axis=0)
    
    # Electrode retention list
    electrode_retention_list_ar, electrode_retention_list_df = fe.compute_electrode_retention_list(ele_strengths, _err)
    
    # Electrode retention
    sub_fcs_avg = fcs_avg[electrode_retention_list_ar,:][:,electrode_retention_list_ar]
    
    # Distance matrix
    _, distance_matrix = fe.compute_distance_matrix(_dataset_name, _projection_params)
    distance_matrix = fe.normalize_matrix(distance_matrix)
    distance_matrix = distance_matrix[electrode_retention_list_ar, :][:, electrode_retention_list_ar]
    
    # Parameters
    filtering_params={"filter": "DIF",
                      "sigma": "knn_median", "k": 3,
                      "kernel_normalization": True,
                      "lambda_reg": 0.01,
                      "lateral_mode": "bilateral",}
    
    optimization_settings={"lambda_mode": "l_curve", # "fixed"
                           "lambda_reg_dummy": 0.01,
                           "lambda_min": 1e-6,
                           "lambda_max": 1.0,
                           "lambda_num": 20,
                           "lateral_mode": "bilateral"}
    
    return sub_fcs_avg, distance_matrix, filtering_params, optimization_settings

# %% ================= Usage
if __name__ == "__main__":
    matrix, dm, f_params, opt_params = data_preparation(dataset_name="seed", err=1)
    F_dif, diagnostics_1, sigma, lambda_reg = optimization_4_diffusion_inverse_l_curve(matrix, dm, f_params, opt_params)
    
    matrix, dm, f_params, opt_params = data_preparation(dataset_name="seed", err=0.5)
    F_dif, diagnostics_2, sigma, lambda_reg = optimization_4_diffusion_inverse_l_curve(matrix, dm, f_params, opt_params)
    
    matrix, dm, f_params, opt_params = data_preparation(dataset_name="seed", err=0.3)
    F_dif, diagnostics_3, sigma, lambda_reg = optimization_4_diffusion_inverse_l_curve(matrix, dm, f_params, opt_params)
    
    matrix, dm, f_params, opt_params = data_preparation(dataset_name="seed", err=0.2)
    F_dif, diagnostics_4, sigma, lambda_reg = optimization_4_diffusion_inverse_l_curve(matrix, dm, f_params, opt_params)
    
    matrix, dm, f_params, opt_params = data_preparation(dataset_name="seed", err=0.1)
    F_dif, diagnostics_5, sigma, lambda_reg = optimization_4_diffusion_inverse_l_curve(matrix, dm, f_params, opt_params)
    
    plot_l_curve_diagnostics([diagnostics_1, diagnostics_2, diagnostics_4, diagnostics_4, diagnostics_5])