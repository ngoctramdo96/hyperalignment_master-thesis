import numpy as np
from scipy.linalg import orthogonal_procrustes
from hyperalign_perfmetrics import *
import matplotlib.pyplot as plt

def create_data_matrix(data_4D):
    """
    data_4D (Nifti1Image or np.ndarray): 4D fMRI data. If Nifti1Image, only load the data with nib.load(), no need to get_fdata()
    Load 4D fMRI data and return a data matrix of shape (timepoints, voxels)
    """
    #Load 4D fMRI data
    if str(type(data_4D).__name__) == "Nifti1Image":
        data_matrix = data_4D.get_fdata().reshape(-1, data_4D.shape[3]).T
    else:
        data_matrix = data_4D.reshape(-1, data_4D.shape[3]).T
    return data_matrix

def euclidean_normalize(data):
    """
    data (np.ndarray): data matrix of shape (timepoints, voxels) or (voxels, voxels) connectivity matrix
    Center and normalize the data matrix.
    """
    data_centered = data - np.mean(data, axis=0, keepdims=True)
    # Add epsilon to prevent underflow
    # data_centered += 1e-10

    data_norm = np.linalg.norm(data_centered, axis=0, keepdims=True)
    # avoid division by zero
    data_norm = np.where(data_norm == 0, 1e-10, data_norm)
    
    # Normalize
    normalized_data = data_centered / data_norm
    
    return normalized_data


def zscore(data, axis=0):
    """
    data (np.ndarray): data matrix of shape (timepoints, voxels) or (voxels, voxels) connectivity matrix/transformation matrix
    Center and normalize the data matrix.
    """
    data_centered = data - np.mean(data, axis=axis)
    data_std = np.std(data_centered, axis=axis)
    # avoid division by zero
    data_std = np.where(data_std == 0, 1e-10, data_std)
    return data_centered / data_std


# def euclidean_normalize(data, variance_threshold=None, plot_var=True):
#     """
#     data (np.ndarray): data matrix of shape (timepoints, voxels) or (voxels, voxels) connectivity matrix
#     variance_threshold (float): variance threshold below which voxels will be set to zero, avoid scaling up a timeseries of almost all zeros
#     Center and normalize the data matrix using Euclidean normalization.
#     """
#     data_var = np.var(data, axis=0, keepdims=True)
    
#     if plot_var==True:
#         plt.plot(data_var.flatten())
#         plt.show()
#         print("Mean Variance of all Voxel: ", np.mean(data_var.flatten()))
#         print("75% Percentil of Variance Distribution: ", np.percentile(data_var.flatten(), q=75))
        
#     if variance_threshold is not None:
#         low_var_mask = data_var < variance_threshold
#         data[:, low_var_mask.flatten()] = 0  
        
#     data_centered = data - np.mean(data, axis=0, keepdims=True)
#     data_norm = np.linalg.norm(data_centered, axis=0, keepdims=True)
    
#     # Normalize only where the norm is non-zero
#     non_zero_mask = data_norm.squeeze() != 0
#     normalized_data = np.zeros_like(data_centered)
#     normalized_data[:, non_zero_mask] = data_centered[:, non_zero_mask] / data_norm[:, non_zero_mask]
    
#     return normalized_data

# def zscore(data, variance_threshold=None, plot_var=True):
#     """
#     data (np.ndarray): data matrix of shape (timepoints, voxels) or (voxels, voxels) connectivity matrix/transformation matrix
#     variance_threshold (float): variance threshold below which voxels will be set to zero, avoid scaling up a timeseries of almost all zeros
#     Center and normalize the data matrix using z-score normalization.
#     """
#     data_var = np.var(data, axis=0, keepdims=True)
    
#     if plot_var==True:
#         plt.plot(data_var.flatten())
#         plt.show()
#         print("Mean Variance of all Voxel: ", np.mean(data_var.flatten()))
#         print("75% Percentil of Variance Distribution: ", np.percentile(data_var.flatten(), q=75))
    
#     # variance thresholding
#     if variance_threshold is not None:
#         low_var_mask = data_var < variance_threshold
#         data[:, low_var_mask.flatten()] = 0
    
#     data_centered = data - np.mean(data, axis=0, keepdims=True)
    
#     # zscore only where the std is non-zero
#     non_zero_mask = data_var.squeeze() != 0

#     normalized_data = np.zeros_like(data_centered)
#     normalized_data[:, non_zero_mask] = data_centered[:, non_zero_mask] / np.sqrt(data_var[:, non_zero_mask])
    
#     return normalized_data

def create_conn_mat(data):
    """
    data (np.ndarray): Data matrix of shape (timepoints, voxels)
    Create a connectivity matrix of shape (voxels, voxels) from a data matrix of shape (timepoints, voxels).
    """
    conn_mat = np.corrcoef(data.T)
    
    # Handle NaN values (including those from zero-variance columns) by setting them to 0
    conn_mat = np.nan_to_num(conn_mat, nan=0.0)
            
    return conn_mat

def procrustes_hyperalign(data_list, hyp_method, iterations=3, normalize_method="euclidean", ref_subject=None):
    """
    Performs Procrustes hyperalignment between multiple fMRI data matrices.
    
    Args:
        data_list (list of np.ndarray or list of Nifti1Image): List of fMRI data matrices of shape (timepoints, voxels)
        hyp_method (str): The method to use for hyperalignment. Either "RHA" for response-based hyperalignment or "CHA" for connectivity-based hyperalignment
        normalize_method (str): The method to use for normalization the input data. Either "euclidean" or "zscore" or "none"
        ref_subject (int): The index of the reference subject, if None, align to common model, index starts from 0
    Returns:
        dict containing:
            aligned_data_list (list of np.ndarray): List of aligned data matrices
            transformation_matrices (list of np.ndarray): List of orthogonal transformation matrices
            common_model (np.ndarray): The mean of all aligned data, equal the reference subject's data if ref_subject is not None
            initial_disparity_mat (np.ndarray): Matrix of initial disparities between all pairs of subjects
            final_disparity_mat (np.ndarray): Matrix of final disparities between all pairs of subjects
            initial_isc_mat (np.ndarray): Matrix of initial ISCs between all pairs of subjects
            final_isc_mat (np.ndarray): Matrix of final ISCs between all pairs of subjects
    """
    # TRANSFORM 4D NIFTI DATA TO 2D NUMPY ARRAY
    if str(type(data_list[0]).__name__) == "Nifti1Image": 
        data_list = [create_data_matrix(data) for data in data_list]
    
    # NORMALIZE THE DATA MATRICES
    """
    Without column-wise /feature-wise normalization, voxels with larger signals 
    (e.g., higher variance) would disproportionately influence the optimization, 
    leading to an Ri that prioritizes aligning those voxels at the expense of others.
    """
    if normalize_method == "euclidean":
        normalized_data_list = [euclidean_normalize(data) for data in data_list]
    elif normalize_method == "zscore":
        normalized_data_list = [zscore(data) for data in data_list]
    elif normalize_method == "none":
        normalized_data_list = data_list
    
    # CREATE CONNECTIVITY MATRICES IF CHA IS USED
    if hyp_method == "CHA":
        normalized_data_list = [create_conn_mat(data) for data in normalized_data_list]
    
    # HYPERALIGNMENT TO COMMON MODEL
    if ref_subject is None:
        
        # FIRST ITERATION: Iteratively align each subject to mean of previously aligned data
        aligned_data_list = [normalized_data_list[0]]  
        for data in normalized_data_list[1:]:
            reference = np.mean(aligned_data_list, axis=0)
            R, _ = orthogonal_procrustes(data, reference)
            aligned_data_list.append(data @ R)
            
        # SUBSEQUENT ITERATIONS: Refine alignment by aligning each subject to the mean of all previously aligned data
        transformation_matrices = []
        for iter in range(iterations):
            reference = np.mean(aligned_data_list, axis=0)
            aligned_data_list = []
            for data in normalized_data_list:
                R, _ = orthogonal_procrustes(data, reference)
                aligned_data_list.append(data @ R)
                
                #Store transformation matrix if last iteration
                if iter == iterations - 2:  
                    transformation_matrices.append(R)
        
        # COMMON MODEL as the last iteration's reference
        common_model = reference
    
    # HYPERALIGNMENT TO A SPECIFIC SUBJECT: no iteration needed
    elif ref_subject is not None:
        reference = normalized_data_list[ref_subject]
        aligned_data_list = []
        transformation_matrices = []
        
        for i, data in enumerate(normalized_data_list):
            R, _ = orthogonal_procrustes(data, reference)
            aligned_data_list.append(data @ R)
            transformation_matrices.append(R)
        
        # COMMON MODEL as the reference subject's data
        common_model = reference 
        
        
    # CALCULATE PERFORMANCE METRICS
    initial_feature_isc = calculate_feature_isc(normalized_data_list)
    final_feature_isc = calculate_feature_isc(aligned_data_list)
    
    initial_tp_isc = calculate_timepoint_isc(normalized_data_list)
    final_tp_isc = calculate_timepoint_isc(aligned_data_list)
    
    initial_disparity_mat = calculate_disparity_matrix(normalized_data_list)   
    final_disparity_mat = calculate_disparity_matrix(aligned_data_list)
    
    return {
        'aligned_data_list': aligned_data_list,
        'transformation_matrices': transformation_matrices,
        'common_model': common_model,
        'initial_disparity_mat': initial_disparity_mat,
        'final_disparity_mat': final_disparity_mat,
        'initial_feature_isc': initial_feature_isc,
        'final_feature_isc': final_feature_isc,
        'initial_tp_isc': initial_tp_isc,
        'final_tp_isc': final_tp_isc,
    }