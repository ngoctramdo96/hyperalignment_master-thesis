import numpy as np
from scipy.linalg import orthogonal_procrustes
from hyperalign_perfmetrics import *

def create_data_matrix(data_4D):
    """
    data_4D: 4D fMRI data #only need to be loaded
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
    Center and scale the data matrix.
    """
    data_centered = data - np.mean(data, axis=0)
    data_norm = np.linalg.norm(data_centered, 'fro')
    
    # avoid division by zero
    data_norm = np.where(data_norm == 0, 1e-16, data_norm)
    
    return data_centered / data_norm

def zscore(data, axis=0):
    """
    data (np.ndarray): data matrix of shape (timepoints, voxels) or (voxels, voxels) connectivity matrix/transformation matrix
    Center and scale the data matrix.
    """
    data_centered = data - np.mean(data, axis=axis)
    data_std = np.std(data_centered, axis=axis)
    # avoid division by zero
    data_std = np.where(data_std == 0, 1e-16, data_std)
    return data_centered / data_std

def create_conn_mat(data):
    """
    Create a connectivity matrix from a data matrix.
    Args:
        data (np.ndarray): Data matrix of shape (timepoints, voxels)
    Returns:
        conn_mat (np.ndarray): Connectivity matrix of shape (voxels, voxels)
    """
    conn_mat = np.corrcoef(data.T)
    
    # Identify columns with zero variance (all zeros or constant)
    variances = np.var(data, axis=0)
    zero_var_cols = np.where(variances == 0)[0]
    
    # Set correlations involving zero-variance columns to 0
    for i in zero_var_cols:
        for j in zero_var_cols:
            conn_mat[i, j] = 0
            
    return conn_mat

def procrustes_hyperalign(data_list, hyp_method, iterations=3, normalize_method="euclidean", ref_subject=None):
    """
    Performs Procrustes hyperalignment between multiple fMRI data matrices.
    
    Args:
        data_list (list of np.ndarray): List of fMRI data matrices of shape (timepoints, voxels) or Nifti1Image
        hyp_method (str): The method to use for hyperalignment. Either "RHA" or "CHA"
        normalize_method (str): The method to use for normalization. Either "euclidean" or "zscore" or "none"
        ref_subject (int): The index of the reference subject, if None, align to common model, index starts from 0
    Returns:
        dict containing:
            transformation_matrices (list of np.ndarray): List of orthogonal transformation matrices
            common_model (np.ndarray): The mean of all aligned data, equal the reference subject's data if ref_subject is not None
            initial_disparity_mat (np.ndarray): Matrix of initial disparities between all pairs of subjects
            final_disparity_mat (np.ndarray): Matrix of final disparities between all pairs of subjects
            initial_isc_mat (np.ndarray): Matrix of initial ISCs between all pairs of subjects
            final_isc_mat (np.ndarray): Matrix of final ISCs between all pairs of subjects
    """
    # transform 4D fMRI data to data matrix
    if str(type(data_list[0]).__name__) == "Nifti1Image": 
        data_list = [create_data_matrix(data) for data in data_list]
    
    # Euclidean normalization: center and scale the data matrices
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
        
    if hyp_method == "CHA":
        normalized_data_list = [create_conn_mat(data) for data in normalized_data_list]
    
    if ref_subject is None:
        print("Performing hyperalignment on all subjects - Iterative alignment")
    # Initialize lists to store aligned data and transformation matrices
        aligned_data_list = [normalized_data_list[0]]  # First subject is initial reference
        
        # Iteratively align each subject to mean of previously aligned data - first iteration
        for data in normalized_data_list[1:]:
            # Calculate mean of previously aligned data
            reference = np.mean(aligned_data_list, axis=0)  # Takes mean across first dimension (subjects)
        
            # Align current subject to the mean of previously aligned data
            R, _ = orthogonal_procrustes(data, reference)
            # result = procrustes_hyperalign(reference, data, method, normalize_method="none")['aligned_data_list'][1]

            # Store results
            aligned_data_list.append(data @ R)
            
        # Subsequent iterations to refine alignment
        transformation_matrices = []
        for _ in range(iterations - 1):
            reference = np.mean(aligned_data_list, axis=0)
            aligned_data_list = []
            for data in normalized_data_list:
                # align all subject to the new mean
                R, _ = orthogonal_procrustes(data, reference)
                
                # Store results
                aligned_data_list.append(data @ R)
                transformation_matrices.append(R)
        
        common_model = reference # last iteration's reference
    
    elif ref_subject is not None:
        print(f"Performing hyperalignment on subject {ref_subject}")
        # Initialize lists to store aligned data and transformation matrices
        reference = normalized_data_list[ref_subject]
        aligned_data_list = []
        transformation_matrices = []
        # aligned_data_list = [0]*len(normalized_data_list)
        # transformation_matrices = [0]*len(normalized_data_list)
        
        for i, data in enumerate(normalized_data_list):
            R, _ = orthogonal_procrustes(data, reference)
            aligned_data_list.append(data @ R)
            transformation_matrices.append(R)
        
        # aligned_data_list[ref_subject] = reference
        common_model = reference # reference subject's data
        
        # num_voxels = data_list[0].shape[1]
        # transformation_matrices[ref_subject] = np.eye((num_voxels, num_voxels))
        
        
    # Calculate performance metrics
    initial_isc_mat = calculate_isc_matrix(normalized_data_list)
    final_isc_mat = calculate_isc_matrix(aligned_data_list)
    initial_disparity_mat = calculate_disparity_matrix(normalized_data_list)   
    final_disparity_mat = calculate_disparity_matrix(aligned_data_list)
    
    return {
        'aligned_data_list': aligned_data_list,
        'transformation_matrices': transformation_matrices,
        'common_model': common_model,
        'initial_disparity_mat': initial_disparity_mat,
        'final_disparity_mat': final_disparity_mat,
        'initial_isc_mat': initial_isc_mat,
        'final_isc_mat': final_isc_mat,
    }


    
    
