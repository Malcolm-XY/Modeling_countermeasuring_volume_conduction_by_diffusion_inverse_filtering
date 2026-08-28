# -*- coding: utf-8 -*-
"""
Created on Wed Jul  8 04:38:41 2026

@author: 18307
"""

import numpy as np
import pandas as pd

import torch

import cnn_validation
import torch.nn.functional as F
from models import models
from utils import utils_feature_loading, utils_visualization
from utils.utils_tools import save_to_xlsx_sheet, end_program_actions
import feature_engineering

# Tools
def retrieve_lt(samples):
    W = samples.shape[2]
    H = samples.shape[3]

    assert W == H, "W == H is required"

    idx = np.tril_indices(W)

    # (S, C, W, H) -> (S, C, W*(W+1)/2)
    x = samples[:, :, idx[0], idx[1]]

    # -> (S, C*W*(W+1)/2)
    x = x.reshape(samples.shape[0], -1)

    print("Input Size:", x.shape[1])
    return x
    
# %% CNN subnetworks evaluation
def cnn_subnetworks_evaluation_batch_original_fns(dataset="seed", feature_cm="pcc",
                                                  valid_type="cross_validation",  # or "hold_one_out_validation"
                                                  target_category="valence",
                                                  network="LeNet5Modern", padding=None, diagonal_rectify=False,
                                                  random_seed=42, stratified=False, shuffle=False,
                                                  subject_range=range(6,16), experiment_range=range(1,4),
                                                  # ------------ Blow for node retention
                                                  node_retention_list=None,  # default to None, use selection rate
                                                  selection_rate=0.5,  # ranges 0-1, or None
                                                  selection_creterion="avg",
                                                  # default to avg; 'avg', 'alpha', 'beta', 'gamma'
                                                  save=False):
    # subnetworks selects;channel selects------start
    node_retention_mode = None
    if selection_rate is not None:
        node_retention_mode = "strength"
    elif selection_rate is None:
        if node_retention_list is not None:
            node_retention_mode = "montage"
        elif node_retention_list is None:
            node_retention_mode = "strength"
    
    if node_retention_mode == "montage":
        channel_selects = node_retention_list
        node_retention_number = len(node_retention_list)
        
    elif node_retention_mode == "strength":
        if dataset == "seed":
            fcs_global_averaged = utils_feature_loading.read_fcs_global_average("seed", feature_cm, number=5)
        elif dataset == "dreamer":
            fcs_global_averaged = utils_feature_loading.read_fcs_global_average("dreamer", feature_cm, number=8)
        else:
            NotImplementedError("currently only support for SEED dataset.")
            
        alpha_global_averaged = fcs_global_averaged["alpha"]
        beta_global_averaged = fcs_global_averaged["beta"]
        gamma_global_averaged = fcs_global_averaged["gamma"]
        
        # Test
        utils_visualization.draw_projection(alpha_global_averaged)
        utils_visualization.draw_projection(beta_global_averaged)
        utils_visualization.draw_projection(gamma_global_averaged)
        
        strength_alpha = np.sum(np.abs(alpha_global_averaged), axis=1)
        strength_beta = np.sum(np.abs(beta_global_averaged), axis=1)
        strength_gamma = np.sum(np.abs(gamma_global_averaged), axis=1)
        
        if selection_creterion == "avg":
            strength_comprehensive = (strength_alpha+strength_beta+strength_gamma)/3
        elif selection_creterion == "alpha":
            strength_comprehensive = strength_alpha
        elif selection_creterion == "beta":
            strength_comprehensive = strength_beta
        elif selection_creterion == "gamma":
            strength_comprehensive = strength_gamma
        
        # Exctraction
        channel_weights = strength_comprehensive
        k = max(1, int(len(channel_weights) * selection_rate))
        channel_ranking = np.argsort(channel_weights)[::-1]
        selected_by_importance = channel_ranking[:k]
        channel_selects = np.sort(selected_by_importance)
        
        # Rearrangement
        # channel_weights = strength_comprehensive
        # k = int(len(channel_weights) * selection_rate)
        # channel_selects = np.argsort(channel_weights)[-k:][::-1]
        
    else: 
        raise NotImplementedError("wrong node retention mode.")
    # subnetworks selects;channel selects------end
    
    # for traning and testing in CNN
    # data and evaluation circle
    all_results_list = []
    for sub in subject_range:
        for ex in experiment_range:
            subject_id = f"sub{sub}ex{ex}"
            print(f"Evaluating {subject_id}...")

            # labels
            if dataset == "seed":
                labels = utils_feature_loading.read_labels(dataset="seed", header=True)
                num_classes = 3
            elif dataset == "dreamer":
                labels = utils_feature_loading.read_labels(dataset="dreamer", header=True,
                                                           subject_specific=True, identifier=subject_id)[target_category]
                labels = feature_engineering.labels_upsampling(labels, categories="binary", ratio=1)
                num_classes = 2
            else:
                NotImplementedError("currently only support for SEED dataset.")
            
            y = torch.tensor(np.array(labels)).view(-1)
            
            # CM/H5
            features = utils_feature_loading.read_fcs(dataset, subject_id, feature_cm)
            alpha = features["alpha"]
            beta = features["beta"]
            gamma = features["gamma"]

            # Selected CM           
            alpha_selected = alpha[:,channel_selects,:][:,:,channel_selects]
            beta_selected = beta[:,channel_selects,:][:,:,channel_selects]
            gamma_selected = gamma[:,channel_selects,:][:,:,channel_selects]
            
            # Diagonal rectify
            if diagonal_rectify:
                diag_idx = np.arange(len(channel_selects))
                
                alpha_selected[:, diag_idx, diag_idx] = 0
                beta_selected[:, diag_idx, diag_idx] = 0
                gamma_selected[:, diag_idx, diag_idx] = 0
            
            # Test
            utils_visualization.draw_projection(alpha_selected[0])
            utils_visualization.draw_projection(beta_selected[0])
            utils_visualization.draw_projection(gamma_selected[0])
            
            x_selected = np.stack((alpha_selected, beta_selected, gamma_selected), axis=1)

            # cnn model
            if padding is not None:
                x_tensor = torch.from_numpy(x_selected).float() 
                x_selected = F.interpolate(x_tensor, size=(padding, padding), mode='bilinear', align_corners=False)
            
            cnn_validation.set_seed(random_seed)
            
            if network == "LeNet5Like":
                cnn_model = models.LeNet5Like(num_classes=num_classes, input_size=(x_selected.shape[2], x_selected.shape[3]))
            elif network == "LeNet5Adaptive":
                cnn_model = models.LeNetAdaptive(num_classes=num_classes)
            elif network == "LeNet5Modern":
                cnn_model = models.LeNet5Modern(num_classes=num_classes)
            elif network == "Linear_3layers":
                x_selected = retrieve_lt(x_selected)
                cnn_model = models.Linear_3layers(num_classes=num_classes, input_size=x_selected.shape[1])
        
            # traning and testing
            if valid_type == "cross_validation":
                result_CM = cnn_validation.cnn_cross_validation(cnn_model, x_selected, y, folds=5, seed=random_seed, 
                                                                stratified=stratified, stratified_shuffle=shuffle)
            elif valid_type == "hold_one_out_validation":
                result_CM = cnn_validation.cnn_validation(cnn_model, x_selected, y, 0.6, random_seed=random_seed, 
                                                          stratified=stratified, stratified_shuffle=shuffle)
            else:
                raise NotImplementedError("valid type must be defined.")
            
            # Flatten result and add identifier
            result_flat = {"Identifier": subject_id, **result_CM}
            all_results_list.append(result_flat)
            
    # Convert list of dicts to DataFrame
    df_results = pd.DataFrame(all_results_list)
    
    # Compute mean of all numeric columns (excluding Identifier)
    mean_row = df_results.select_dtypes(include=[np.number]).mean().to_dict()
    mean_row["Identifier"] = "Average"
    
    # Std
    std_row = df_results.select_dtypes(include=[np.number]).std(ddof=0).to_dict()
    std_row["Identifier"] = "Std"
    
    df_results = pd.concat([df_results, pd.DataFrame([mean_row, std_row])], ignore_index=True)
    
    # Summary
    df_summary = pd.DataFrame([mean_row, std_row])
    loss_col = df_summary.get("loss")
    summary_transpose = {
        "accuracy_avg": df_summary["accuracy"][0],
        "acc_std": df_summary["accuracy"][1],

        "f1_score_avg": df_summary["f1_score"][0],
        "f1_std": df_summary["f1_score"][1],

        "recall_avg": df_summary["recall"][0],
        "recall_std": df_summary["recall"][1],

        "loss_avg": loss_col.iloc[0] if loss_col is not None else None,
        "loss_std": loss_col.iloc[1] if loss_col is not None else None,
    }

    df_summary_transpose = pd.DataFrame([summary_transpose])
    
    # Save
    if save:        
        folder_name = "results_(stress_test)_original"
        file_name = f"cnn_validation_{feature_cm}_origin_{network}.xlsx"
        
        if node_retention_list is not None:
            sheet_name = f"rr_{node_retention_number}" 
        elif selection_rate is not None:
            sheet_name = f"rr_{selection_rate}" 
        
        save_to_xlsx_sheet(df_results, folder_name, file_name, sheet_name)
        
        # Save Summary
        save_to_xlsx_sheet(df_summary, folder_name, file_name, "summary")
        save_to_xlsx_sheet(df_summary_transpose, folder_name, file_name, "summary_t")  
        
    return df_results

import spatial_filtering
def cnn_subnetworks_evaluation_batch_common(dataset="seed", feature_cm="pcc",
                                            valid_type="cross_validation",  # "hold_one_out_validation"
                                            target_category="valence",
                                            subject_range=range(6,16), experiment_range=range(1,4),
                                            network = "LeNet5Modern", padding = None, diagonal_rectify=False,
                                            random_seed=42, stratified=False, shuffle=False,
                                            # ------------ Blow for filtering
                                            projection_params={"source": "auto", "type": "3d_euclidean", "montage": "seed"},
                                            filtering_params={'computation': "DIF",
                                                               "sigma": "knn_median", "k": 3,
                                                               "kernel_normalization": True,
                                                               "lambda_reg": 0.018873918221350976,
                                                               # dreamer: 0.04175318936560404; seed: 0.018873918221350976
                                                               "lateral_mode": "bilateral"},
                                            # ------------ Blow for node retention
                                            node_retention_list=None,  # default to None
                                            selection_rate=0.5,
                                            select_first=True,  # default to False; i.e., select first & filter after
                                            adaptive_selection=False,
                                            selection_creterion="avg",  # default to avg; 'avg', 'alpha', 'beta', 'gamma'
                                            # default to False; False provides fair comparison,
                                            # however True is more announced for performance
                                            save=False):
    # subnetworks selects;channel selects------start
    node_retention_mode = None
    if selection_rate is not None:
        node_retention_mode = "strength"
    elif selection_rate is None:
        if node_retention_list is not None:
            node_retention_mode = "montage"
        elif node_retention_list is None:
            node_retention_mode = "strength"
    
    if node_retention_mode == "montage":
        channel_selects = node_retention_list
        node_retention_number = len(node_retention_list)
        
    elif node_retention_mode == "strength":
        if dataset == "seed":
            fcs_global_averaged = utils_feature_loading.read_fcs_global_average("seed", feature_cm, number=5)
        elif dataset == "dreamer":
            fcs_global_averaged = utils_feature_loading.read_fcs_global_average("dreamer", feature_cm, number=8)
        else:
            NotImplementedError("currently only support for SEED dataset.")
    
        alpha_global_averaged = fcs_global_averaged["alpha"]
        beta_global_averaged = fcs_global_averaged["beta"]
        gamma_global_averaged = fcs_global_averaged["gamma"]
        
        if adaptive_selection:
            alpha_global_averaged = spatial_filtering.fcs_filtering_common(alpha_global_averaged, 
                                                                           projection_params, filtering_params)
            beta_global_averaged = spatial_filtering.fcs_filtering_common(alpha_global_averaged, 
                                                                          projection_params, filtering_params)
            gamma_global_averaged = spatial_filtering.fcs_filtering_common(alpha_global_averaged, 
                                                                           projection_params, filtering_params)
    
        strength_alpha = np.sum(np.abs(alpha_global_averaged), axis=1)
        strength_beta = np.sum(np.abs(beta_global_averaged), axis=1)
        strength_gamma = np.sum(np.abs(gamma_global_averaged), axis=1)
    
        if selection_creterion == "avg":
            strength_comprehensive = (strength_alpha+strength_beta+strength_gamma)/3
        elif selection_creterion == "alpha":
            strength_comprehensive = strength_alpha
        elif selection_creterion == "beta":
            strength_comprehensive = strength_beta
        elif selection_creterion == "gamma":
            strength_comprehensive = strength_gamma

        # Test
        channel_weights = strength_comprehensive
        k = max(1, int(len(channel_weights) * selection_rate))
        channel_ranking = np.argsort(channel_weights)[::-1]
        selected_by_importance = channel_ranking[:k]
        channel_selects = np.sort(selected_by_importance)

        # channel_weights = strength_comprehensive
        # k = int(len(channel_weights) * selection_rate)
        # channel_selects = np.argsort(channel_weights)[-k:][::-1]
        
    else: 
        raise NotImplementedError("wrong node retention mode.")
    # subnetworks selects;channel selects------end
    
    # for traning and testing in CNN------start
    # data and evaluation circle
    all_results_list = []
    for sub in subject_range:
        for ex in experiment_range:
            subject_id = f"sub{sub}ex{ex}"
            print(f"Evaluating {subject_id}...")
            
            # labels
            if dataset == "seed":
                labels = utils_feature_loading.read_labels(dataset="seed", header=True)
                num_classes = 3
            elif dataset == "dreamer":
                labels = utils_feature_loading.read_labels(dataset="dreamer", header=True,
                                                           subject_specific=True, identifier=subject_id)[target_category]
                labels = feature_engineering.labels_upsampling(labels, categories="binary", ratio=1)
                num_classes = 2
            else:
                NotImplementedError("currently only support for SEED dataset.")
            
            y = torch.tensor(np.array(labels)).view(-1)
            
            # CM/H5
            features = utils_feature_loading.read_fcs(dataset, subject_id, feature_cm)
            alpha = features["alpha"]
            beta = features["beta"]
            gamma = features["gamma"]
            
            # Node selection/retention
            if select_first:
                # RCM
                alpha_sub = alpha[:,channel_selects,:][:,:,channel_selects]
                beta_sub = beta[:,channel_selects,:][:,:,channel_selects]
                gamma_sub = gamma[:,channel_selects,:][:,:,channel_selects]
                    
                alpha_rebuilded = spatial_filtering.fcs_filtering_common(alpha_sub, projection_params, filtering_params, channel_selects)
                beta_rebuilded = spatial_filtering.fcs_filtering_common(beta_sub, projection_params, filtering_params, channel_selects)
                gamma_rebuilded = spatial_filtering.fcs_filtering_common(gamma_sub, projection_params, filtering_params, channel_selects)
                
            else:
                # RCM
                alpha_rebuilded = spatial_filtering.fcs_filtering_common(alpha, projection_params, filtering_params)
                beta_rebuilded = spatial_filtering.fcs_filtering_common(beta, projection_params, filtering_params)
                gamma_rebuilded = spatial_filtering.fcs_filtering_common(gamma, projection_params, filtering_params)
                
                alpha_rebuilded = alpha_rebuilded[:,channel_selects,:][:,:,channel_selects]
                beta_rebuilded = beta_rebuilded[:,channel_selects,:][:,:,channel_selects]
                gamma_rebuilded = gamma_rebuilded[:,channel_selects,:][:,:,channel_selects]
            
            # Diagonal_rectify
            if diagonal_rectify:
                diag_idx = np.arange(len(channel_selects))
                
                alpha_rebuilded[:, diag_idx, diag_idx] = 0
                beta_rebuilded[:, diag_idx, diag_idx] = 0
                gamma_rebuilded[:, diag_idx, diag_idx] = 0
            
            # Test
            utils_visualization.draw_projection(np.mean(alpha, axis=0), 
                                                title="Originally Observed Functional Network," +
                                                    f"averaged across temporal windows (alpha, {feature_cm}, {dataset.upper})")
            utils_visualization.draw_projection(np.mean(alpha_rebuilded, axis=0), 
                                                title="Originally Observed Functional Network," +
                                                    f"averaged across temporal windows (alpha, {feature_cm}, {dataset.upper})")
            utils_visualization.draw_projection(np.mean(beta, axis=0), 
                                                title="Originally Observed Functional Network," +
                                                    f"averaged across temporal windows (beta, {feature_cm}, {dataset.upper})")
            utils_visualization.draw_projection(np.mean(beta_rebuilded, axis=0), 
                                                title="Originally Observed Functional Network," +
                                                    f"averaged across temporal windows (beta, {feature_cm}, {dataset.upper})")
            utils_visualization.draw_projection(np.mean(gamma, axis=0), 
                                                title="Originally Observed Functional Network," +
                                                    f"averaged across temporal windows (gamma, {feature_cm}, {dataset.upper})")
            utils_visualization.draw_projection(np.mean(gamma_rebuilded, axis=0), 
                                                title="Originally Observed Functional Network," +
                                                    f"averaged across temporal windows (gamma, {feature_cm}, {dataset.upper})")
            
            x_rebuilded = np.stack((alpha_rebuilded, beta_rebuilded, gamma_rebuilded), axis=1)
            
            # cnn model
            if padding is not None:
                x_tensor = torch.from_numpy(x_rebuilded).float() 
                x_rebuilded = F.interpolate(x_tensor, size=(padding, padding), mode="bilinear", align_corners=False)
            
            cnn_validation.set_seed(random_seed)

            if network == "LeNet5Like":
                cnn_model = models.LeNet5Like(num_classes=num_classes, input_size=(x_rebuilded.shape[2], x_rebuilded.shape[3]))
            elif network == "LeNet5Adaptive":
                cnn_model = models.LeNetAdaptive(num_classes=num_classes)
            elif network == "LeNet5Modern":
                cnn_model = models.CNN_2layers_adaptive_maxpool_3(num_classes=num_classes)
            elif network == "Linear_3layers":
                x_rebuilded = retrieve_lt(x_rebuilded)
                cnn_model = models.Linear_3layers(num_classes=num_classes, input_size=x_rebuilded.shape[1])
            
            # traning and testing
            if valid_type == "cross_validation":
                result_RCM = cnn_validation.cnn_cross_validation(cnn_model, x_rebuilded, y, folds=5, seed=random_seed, 
                                                                stratified=stratified, stratified_shuffle=shuffle)
            elif valid_type == "hold_one_out_validation":
                result_RCM = cnn_validation.cnn_validation(cnn_model, x_rebuilded, y, 0.6, random_seed=random_seed, 
                                                          stratified=stratified, stratified_shuffle=shuffle)
            else:
                raise NotImplementedError("valid type must be defined.")
            
            # Flatten result and add identifier
            result_flat = {"Identifier": subject_id, **result_RCM}
            all_results_list.append(result_flat)
            
    # Convert list of dicts to DataFrame
    df_results = pd.DataFrame(all_results_list)
    
    # Compute mean of all numeric columns (excluding Identifier)
    mean_row = df_results.select_dtypes(include=[np.number]).mean().to_dict()
    mean_row["Identifier"] = "Average"
    
    # Std
    std_row = df_results.select_dtypes(include=[np.number]).std(ddof=0).to_dict()
    std_row["Identifier"] = "Std"
    
    df_results = pd.concat([df_results, pd.DataFrame([mean_row, std_row])], ignore_index=True)
    
    # Summary
    df_summary = pd.DataFrame([mean_row, std_row])
    loss_col = df_summary.get("loss")
    summary_transpose = {
        "accuracy_avg": df_summary["accuracy"][0],
        "acc_std": df_summary["accuracy"][1],

        "f1_score_avg": df_summary["f1_score"][0],
        "f1_std": df_summary["f1_score"][1],

        "recall_avg": df_summary["recall"][0],
        "recall_std": df_summary["recall"][1],

        "loss_avg": loss_col.iloc[0] if loss_col is not None else None,
        "loss_std": loss_col.iloc[1] if loss_col is not None else None,
    }
    
    df_summary_transpose = pd.DataFrame([summary_transpose])
    
    # Save
    apply_filter = filtering_params.get("filter")
    
    if adaptive_selection:
        selection = "adaptive"
    else: 
        selection = "unified"
    
    if save:
        folder_name = "results_(stress_test)"
        file_name = f"cnn_valid_{feature_cm}_by_{apply_filter}_with_{selection}_erl_{network}.xlsx"
        
        if node_retention_list is not None:
            sheet_name = f"rr_{node_retention_number}"
        elif selection_rate is not None:
            sheet_name = f"rr_{selection_rate}" 
        
        save_to_xlsx_sheet(df_results, folder_name, file_name, sheet_name)
        
        # Save Summary
        save_to_xlsx_sheet(df_summary, folder_name, file_name, "summary")
        save_to_xlsx_sheet(df_summary_transpose, folder_name, file_name, "summary_t")   
        
    return df_results

# %% Execution
def general_evaluation_framework():
    # Random Seed Experiments
    for _seed in [40, 41, 42, 43, 44]:
        #-----------------------------------------------------------------------
        # original functional connectivity networks        
        cnn_subnetworks_evaluation_batch_original_fns(dataset="seed", feature_cm="pcc",
                                                      valid_type="cross_validation",
                                                      # default to "cross_validation"; "hold_one_out_validation"
                                                      target_category="valence",  # "arousal"
                                                      network="LeNet5Modern",
                                                      padding=None, diagonal_rectify=False,
                                                      random_seed=_seed, stratified=True, shuffle=False,
                                                      subject_range=range(6,16), experiment_range=range(1,4),
                                                      # ------------ Blow for node retention
                                                      node_retention_list=None,  # _list, # do not use it
                                                      selection_rate=0.5,  # None, # sr,
                                                      selection_creterion='avg',
                                                      # default to avg; 'avg', 'alpha', 'beta', 'gamma'
                                                      save=True)
    
        #-----------------------------------------------------------------------
        # Diffusion Inverse Filtering;
        cnn_subnetworks_evaluation_batch_common(dataset="seed", feature_cm="pcc",
                                                valid_type="cross_validation",
                                                # default to "cross_validation"; "hold_one_out_validation"
                                                target_category="valence",  # "arousal"
                                                network="LeNet5Modern",
                                                padding=None, diagonal_rectify=False,
                                                random_seed=_seed, stratified=True, shuffle=False,
                                                subject_range=range(6,16), experiment_range=range(1,4),
                                                # ------------ Blow for filtering
                                                projection_params={"source": "auto", "type": "3d_euclidean", "montage": "seed"},
                                                filtering_params={"filter": "DIF",
                                                                   "sigma": "knn_median", "k": 3,
                                                                   "kernel_normalization": True, # default to True for better performance
                                                                   "lambda_reg": 0.018873918221350976,
                                                                   # dreamer: 0.04175318936560404; seed: 0.018873918221350976
                                                                   "lateral_mode": "bilateral"},
                                                # ------------ Blow for node retention
                                                node_retention_list=None,  # _list, # default to Nonel do not use it
                                                selection_rate=0.5,  # None, # sr,
                                                select_first=True,  # default to True; i.e., select first & filter after
                                                adaptive_selection=True,  # True to obtain better performance
                                                selection_creterion="avg",  # default to avg; 'avg', 'alpha', 'beta', 'gamma'
                                                # default to False; False provides fair comparison,
                                                # however True is more announced for performance
                                                save=True)
    
    # Experiments on SEED
    for sr in [1, 0.5, 0.3, 0.2, 0.1]: 
        #-----------------------------------------------------------------------
        # Originally Observed Functional Networks;
        cnn_subnetworks_evaluation_batch_original_fns(dataset="seed", feature_cm="pcc",
                                                      valid_type="cross_validation",
                                                      # default to "cross_validation"; "hold_one_out_validation"
                                                      target_category = "valence",  # "arousal"
                                                      network = "LeNet5Modern",
                                                      padding=None, diagonal_rectify=False,
                                                      random_seed=42, stratified=True, shuffle=False,
                                                      subject_range=range(6,16), experiment_range=range(1,4),
                                                      # ------------ Blow for node retention
                                                      node_retention_list=None,  # _list, # do not use it
                                                      selection_rate=sr,  # None, # sr,
                                                      selection_creterion='avg',
                                                      # default to avg; 'avg', 'alpha', 'beta', 'gamma'
                                                      save=True)
        
        #-----------------------------------------------------------------------
        # Diffusion Inverse Filtering;
        cnn_subnetworks_evaluation_batch_common(dataset="seed", feature_cm="pcc",
                                                valid_type="cross_validation",
                                                # default to "cross_validation"; "hold_one_out_validation"
                                                target_category = "valence",  # "arousal"
                                                network = "LeNet5Modern",
                                                padding=None, diagonal_rectify=False,
                                                random_seed=42, stratified=True, shuffle=False,
                                                subject_range=range(6,16), experiment_range=range(1,4),
                                                # ------------ Blow for filtering
                                                projection_params={"source": "auto", "type": "3d_euclidean", "montage": "seed"},
                                                filtering_params={"filter": "DIF",
                                                                   "sigma": "knn_median", "k": 3,
                                                                   "kernel_normalization": True, # default to True for better performance
                                                                   "lambda_reg": 0.018873918221350976,
                                                                   # dreamer: 0.04175318936560404; seed: 0.018873918221350976
                                                                   "lateral_mode": "bilateral"},
                                                # ------------ Blow for node retention
                                                node_retention_list=None,  # _list, # default to Nonel do not use it
                                                selection_rate=sr,  # None, # sr,
                                                select_first=True,  # default to True; i.e., select first & filter after
                                                adaptive_selection=True,  # True to obtain better performance
                                                selection_creterion="avg",  # default to avg; 'avg', 'alpha', 'beta', 'gamma'
                                                # default to False; False provides fair comparison,
                                                # however True is more announced for performance
                                                save=True)
    
        #-----------------------------------------------------------------------
        # Graph Spectral Filtering-Heat Kernel; highpass; t = 1;
        cnn_subnetworks_evaluation_batch_common(feature_cm="pcc",
                                                valid_type="cross_validation",
                                                # default to 'cross_validation'; 'hold_one_out_validation'
                                                target_category = "valence",  # "arousal"
                                                network = "LeNet5Modern",
                                                padding=None, diagonal_rectify=False,
                                                random_seed=42, stratified=True, shuffle=False,
                                                subject_range=range(6,16), experiment_range=range(1,4),
                                                # ------------ Blow for filtering
                                                projection_params={"source": "auto", "type": "3d_euclidean", "montage": "seed"},
                                                filtering_params={"filter": "GSF-HK",
                                                                   "sigma": 'knn_median', 'k': 3,
                                                                   "kernel_normalization": False, # default to False, use Laplacian norm
                                                                   "laplacian_normalization": True, # default to True
                                                                   "t": 1, "mode": "highpass", # 'highpass'
                                                                   "lateral_mode": "bilateral"},
                                                # ------------ Blow for node retention
                                                # node_retention_list=None, # default to Nonel do not use it
                                                node_retention_list=None,  # _list, # default to Nonel do not use it
                                                selection_rate=sr,  # None, # sr,
                                                select_first=True,  # default to True; i.e., select first & filter after
                                                adaptive_selection=True,  # True to obtain better performance
                                                selection_creterion="avg",  # default to avg; 'avg', 'alpha', 'beta', 'gamma'
                                                # default to False; False provides fair comparison,
                                                # however True is more announced for performance
                                                save=True)
        
        # #-----------------------------------------------------------------------
        # Graph Spectral Filtering-First Order; highpass; alpha = 1;
        cnn_subnetworks_evaluation_batch_common(feature_cm="pcc",
                                                valid_type="cross_validation",
                                                # default to 'cross_validation'; 'hold_one_out_validation'
                                                target_category = "valence",  # "arousal"
                                                network = "LeNet5Modern",
                                                padding=None, diagonal_rectify=False,
                                                random_seed=42, stratified=True, shuffle=False,
                                                subject_range=range(6,16), experiment_range=range(1,4),
                                                # ------------ Blow for filtering
                                                projection_params={"source": "auto", "type": "3d_euclidean", "montage": "seed"},
                                                filtering_params={"filter": "GSF-FO",
                                                                   "sigma": 'knn_median', 'k': 3,
                                                                   "kernel_normalization": False, # default to False, use Laplacian norm
                                                                   "laplacian_normalization": True, # default to True
                                                                   "alpha": 1, "mode": "highpass", # 'highpass'
                                                                   "lateral_mode": "bilateral"},
                                                # ------------ Blow for node retention
                                                # node_retention_list=None, # default to Nonel do not use it
                                                node_retention_list=None,  # _list, # default to Nonel do not use it
                                                selection_rate=sr,  # None, # sr,
                                                select_first=True,  # default to True; i.e., select first & filter after
                                                adaptive_selection=True,  # True to obtain better performance
                                                selection_creterion="avg",  # default to avg; 'avg', 'alpha', 'beta', 'gamma'
                                                # default to False; False provides fair comparison,
                                                # however True is more announced for performance
                                                save=True)
        
    # Experiments on DREAMER
    for sr in [1, 0.5, 0.3]:
        #-----------------------------------------------------------------------
        # Originally Observed Functional Networks;
        cnn_subnetworks_evaluation_batch_original_fns(dataset="dreamer", feature_cm='pcc',
                                                      valid_type="cross_validation",
                                                      # default to "cross_validation"; "hold_one_out_validation"
                                                      target_category="valence",  # "arousal"
                                                      network="LeNet5Modern",
                                                      padding=None, diagonal_rectify=False,
                                                      random_seed=42, stratified=True, shuffle=True,
                                                      subject_range=range(9,24), experiment_range=range(1,2),
                                                      # ------------ Blow for node retention
                                                      node_retention_list=None,  # _list, # do not use it
                                                      selection_rate=sr,  # None, # sr,
                                                      selection_creterion="avg",
                                                      # default to avg; 'avg', 'alpha', 'beta', 'gamma'
                                                      save=True)
            
        #-----------------------------------------------------------------------
        # Diffusion Inverse Filtering;
        cnn_subnetworks_evaluation_batch_common(dataset="dreamer", feature_cm="pcc",
                                                valid_type="cross_validation",
                                                # default to "cross_validation"; "hold_one_out_validation"
                                                target_category="valence",  # "arousal"
                                                network = "LeNet5Modern",
                                                padding=None, diagonal_rectify=False,
                                                random_seed=42, stratified=True, shuffle=True,
                                                subject_range=range(9,24), experiment_range=range(1,2),
                                                # ------------ Blow for filtering
                                                projection_params={"source": "auto", "type": "3d_euclidean", "montage": "seed"},
                                                filtering_params={"filter": "DIF",
                                                                   "sigma": "knn_median", "k": 3,
                                                                   "kernel_normalization": True, # default to True for better performance
                                                                   "lambda_reg": 0.04175318936560404,
                                                                   # dreamer: 0.04175318936560404; seed: 0.018873918221350976
                                                                   "lateral_mode": "bilateral"},
                                                # ------------ Blow for node retention
                                                node_retention_list=None,  # _list, # default to Nonel do not use it
                                                selection_rate=sr,  # None, # sr,
                                                select_first=True,  # default to True; i.e., select first & filter after
                                                adaptive_selection=True,  # True to obtain better performance
                                                selection_creterion="avg",  # default to avg; 'avg', 'alpha', 'beta', 'gamma'
                                                # default to False; False provides fair comparison,
                                                # however True is more announced for performance
                                                save=True)

if __name__ == '__main__':
    general_evaluation_framework()
    
    # %% End
    end_program_actions(play_sound=True, shutdown=False, countdown_seconds=120)