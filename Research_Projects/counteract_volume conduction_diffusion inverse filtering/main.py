# -*- coding: utf-8 -*-
"""
Created on Fri Aug 28 00:16:48 2026

@author: 18307
"""
import numpy as np

from utils import utils_feature_loading
from utils import utils_visualization

# %% Distance matrix
from feature_engineering import compute_distance_matrix
channel_names, distance_matrix = compute_distance_matrix("seed", 
                                                         projection_params={"source": "auto", "type": "3d_euclidean"})

plot_settings = {"xticklabels": channel_names, "yticklabels": channel_names,
                 "show_colorbar": True, "max_labels": 20,
                 "title": "Inter-Electrode Distance Matrix, for SEED",
                 "title_position": "upper", "cmap": "RdBu",} # cmap="RdBu_r", cmap="viridis"

distance_matrix_copy = distance_matrix.copy()
np.fill_diagonal(distance_matrix_copy, np.nan)
utils_visualization.draw_projection(distance_matrix_copy, **plot_settings)

# %% Functional network examples; Originally obsered functional networks
fns_sample = utils_feature_loading.read_fcs_global_average("seed", "pcc", "alpha", number=5)
    
plot_settings["title"] = "Originally Observed Functional Network, \n averaged across temporal windows (PCC, Alpha, SEED)"
plot_settings["cmap"] = "RdBu_r"

fns_sample_copy = fns_sample.copy()

np.fill_diagonal(fns_sample_copy, np.nan)
utils_visualization.draw_projection(fns_sample_copy, **plot_settings)

# %% Parameter optimization
from optimization_l_curve import data_preparation, optimization_4_diffusion_inverse_l_curve, plot_l_curve_diagnostics

matrix, dm, f_params, opt_params = data_preparation("seed", "pcc", err=1)
F_dif, diagnostics_1, sigma, lambda_reg = optimization_4_diffusion_inverse_l_curve(matrix, dm, f_params, opt_params)
plot_l_curve_diagnostics(diagnostics_1)

# Transformed (spatial filtered) functional network samples
import spatial_filtering

filtering_params={"filter": "DIF",
                  "sigma": "knn_median", "k": 3,
                  "kernel_normalization": True,
                  "lambda_reg": lambda_reg,
                  "lateral_mode": "bilateral",}

fns_spatial_filtered_sample = spatial_filtering.apply_diffusion_inverse_filtering(fns_sample, distance_matrix, filtering_params)

plot_settings["title"] = ("Transformed (Spatial Filtered) Functional Network, \n " + 
                          "averaged across temporal windows (PCC, Alpha, SEED)")

fns_spatial_filtered_sample_copy = fns_spatial_filtered_sample.copy()
np.fill_diagonal(fns_spatial_filtered_sample_copy, np.nan)

utils_visualization.draw_projection(fns_spatial_filtered_sample_copy, **plot_settings)

# %% Evaluate the effectiveness through the performance comparison between original functional networks and transformed
# Labels
labels_seed = utils_feature_loading.read_labels("seed", header=True, subject_specific=False)

# import cnn_subnetworks_val_batch
# cnn_subnetworks_val_batch.cnn_subnetworks_evaluation_batch_common(dataset="seed", feature_cm="pcc",
#                                             valid_type="cross_validation",  # "hold_one_out_validation"
#                                             target_category="valence",
#                                             subject_range=range(6,7), experiment_range=range(1,2),
#                                             # subject_range=range(6,16), experiment_range=range(1,4),
#                                             network = "LeNet5Modern", padding = None, diagonal_rectify=False,
#                                             random_seed=42, stratified=True, shuffle=False,
#                                             # ------------ Blow for filtering
#                                             projection_params={"source": "auto", "type": "3d_euclidean", "montage": "seed"},
#                                             filtering_params={'computation': "DIF",
#                                                                "sigma": "knn_median", "k": 3,
#                                                                "kernel_normalization": True,
#                                                                "lambda_reg": 0.018873918221350976,
#                                                                # dreamer: 0.04175318936560404; seed: 0.018873918221350976
#                                                                "lateral_mode": "bilateral"},
#                                             # ------------ Blow for node retention
#                                             node_retention_list=None,  # default to None
#                                             selection_rate=0.5,
#                                             select_first=True,  # default to False; i.e., select first & filter after
#                                             adaptive_selection=False,
#                                             selection_creterion="avg",  # default to avg; 'avg', 'alpha', 'beta', 'gamma'
#                                             # default to False; False provides fair comparison,
#                                             # however True is more announced for performance
#                                             save=False)