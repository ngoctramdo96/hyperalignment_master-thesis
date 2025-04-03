import torch
from scipy.linalg import orthogonal_procrustes
from torch_hyperalign_perfmetrics import *

def create_data_matrix(data_4D, brain_mask=None):
    """
    Load 4D fMRI data and return a data matrix of shape (timepoints, voxels)
    """
    data_matrix = data_4D.reshape(-1, data_4D.shape[3]).T
    
    if brain_mask is not None:
        brain_mask = brain_mask.flatten().bool()  # Ensure brain_mask is boolean
        data_matrix = data_matrix[:, brain_mask]  # Keep columns based on brain_mask
        
    return data_matrix

def euclidean_normalize(data):
    """
    data (torch.Tensor): data matrix of shape (timepoints, voxels) or (voxels, voxels) connectivity matrix
    Center and normalize the data matrix.
    """
    data_centered = data - torch.mean(data, dim=0, keepdim=True)
    data_norm = torch.norm(data_centered, dim=0, keepdim=True)
    # avoid division by zero
    data_norm = torch.where(data_norm == 0, torch.tensor(1e-10, device=data.device), data_norm)
    
    # Normalize
    normalized_data = data_centered / data_norm
    
    return normalized_data

def zscore(data, dim=0):
    """
    data (torch.Tensor): data matrix of shape (timepoints, voxels) or (voxels, voxels) connectivity matrix/transformation matrix
    Center and normalize the data matrix.
    """
    data_centered = data - torch.mean(data, dim=dim)
    data_std = torch.std(data_centered, dim=dim)
    # avoid division by zero
    data_std = torch.where(data_std == 0, torch.tensor(1e-10, device=data.device), data_std)
    return data_centered / data_std

def create_conn_mat(data):
    """
    data (torch.Tensor): Data matrix of shape (timepoints, voxels)
    Create a connectivity matrix of shape (voxels, voxels) from a data matrix of shape (timepoints, voxels).
    """
    if torch.any(torch.isnan(data)):
        raise ValueError("Input data contains NaN values. Please clean the data before proceeding.")
    
    # Calculate correlation matrix using PyTorch
    data_centered = data - torch.mean(data, dim=0, keepdim=True)
    data_std = torch.std(data_centered, dim=0, keepdim=True)
    data_std = torch.where(data_std == 0, torch.tensor(1e-10, device=data.device), data_std)
    data_normalized = data_centered / data_std
    conn_mat = torch.matmul(data_normalized.T, data_normalized) / (data.shape[0] - 1)
    
    # Handle NaN values resulted by divide by 0 
    conn_mat = torch.nan_to_num(conn_mat, nan=0.0)
            
    return conn_mat

def torch_procrustes(X, Y):
    """
    Compute the orthogonal Procrustes transformation directly on GPU
    
    Args:
        X, Y: torch.Tensor of shape (n, m)
    Returns:
        R: torch.Tensor orthogonal matrix of shape (m, m)
    """
    U, _, Vt = torch.linalg.svd(torch.matmul(X.T, Y))

    # Ensure a proper rotation (det(R) = +1)
    det = torch.det(torch.matmul(U, Vt))
    if det < 0:
        U[:, -1] *= -1  # Flip the sign of the last column of U

    R = torch.matmul(U, Vt)
    
    return R

def procrustes_hyperalign(data_list, normalize_method="euclidean", hyp_method="RHA", ref_subject=None, device=None, return_perfmetrics=True):
    """
    Performs Procrustes hyperalignment between multiple fMRI data matrices using GPU acceleration.
    
    Args:
        data_list (list of torch.Tensor): List of fMRI data matrices of shape (timepoints, voxels) or 4D (x,y,z,t)
        normalize_method (str): The method to use for normalization the input data. Either "euclidean" or "zscore" or None
        hyp_method (str): The method to use for hyperalignment. Either "RHA" for response-based hyperalignment or "CHA" for connectivity-based hyperalignment
        ref_subject (int): The index of the reference subject, if None, align to common model, index starts from 0
        device (str): The device to use for computation ('cuda' or 'cpu')
        return_perfmetrics (bool): Whether to calculate and return performance metrics
    Returns:
        dict containing:
            aligned_data_list (list of torch.Tensor): List of aligned data matrices
            transformation_matrices (list of torch.Tensor): List of orthogonal transformation matrices
            common_model (torch.Tensor): The mean of all aligned data, equal the reference subject's data if ref_subject is not None
            initial_disparity_mat (torch.Tensor): Matrix of initial disparities between all pairs of subjects (if return_metrics=True)
            final_disparity_mat (torch.Tensor): Matrix of final disparities between all pairs of subjects (if return_metrics=True)
            initial_feature_isc (torch.Tensor): Matrix of initial feature ISCs between all pairs of subjects (if return_metrics=True)
            final_feature_isc (torch.Tensor): Matrix of final feature ISCs between all pairs of subjects (if return_metrics=True)
            initial_tp_isc (torch.Tensor): Matrix of initial timepoint ISCs between all pairs of subjects (if return_metrics=True)
            final_tp_isc (torch.Tensor): Matrix of final timepoint ISCs between all pairs of subjects (if return_metrics=True)
    """
    
    # SET DEVICE:
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # TRANSFORM 4D TENSOR DATA TO 2D TENSOR ARRAY 
    if len(data_list[0].shape) == 4:
        for i in range(len(data_list)):
            data_list[i] = create_data_matrix(data_list[i])
    
    # Move all tensors to specified device
    data_list = [data.to(device) if isinstance(data, torch.Tensor) else torch.from_numpy(data).to(device) 
                 for data in data_list]
    
    # NORMALIZE THE DATA MATRICES
    if normalize_method == "euclidean":
        normalized_data_list = [euclidean_normalize(data) for data in data_list]
    elif normalize_method == "zscore":
        normalized_data_list = [zscore(data) for data in data_list]
    elif normalize_method == None:
        normalized_data_list = data_list
        
    del data_list 
    
    # CREATE CONNECTIVITY MATRICES IF CHA IS USED
    if hyp_method == "CHA":
        normalized_data_list = [create_conn_mat(data) for data in normalized_data_list]
    
    # HYPERALIGNMENT TO COMMON MODEL
    if ref_subject is None:
        # FIRST ITERATION: Iteratively align each subject to mean of previously aligned data
        aligned_data_list = [normalized_data_list[0]] 
        for data in normalized_data_list[1:]:
            reference = torch.mean(torch.stack(aligned_data_list), dim=0)
            R = torch_procrustes(data, reference)
            aligned_data_list.append(torch.matmul(data, R))
            
        # SUBSEQUENT ITERATIONS: Refine alignment by aligning each subject to the mean of all previously aligned data
        transformation_matrices = []
        for iter in range(2):
            reference = torch.mean(torch.stack(aligned_data_list), dim=0)
            aligned_data_list = []
            for data in normalized_data_list:
                R = torch_procrustes(data, reference)
                aligned_data_list.append(torch.matmul(data, R))
                
                #Store transformation matrix if last iteration
                if iter == 1:  
                    transformation_matrices.append(R)
        
        # COMMON MODEL as the last iteration's reference
        common_model = reference
    
    # HYPERALIGNMENT TO A SPECIFIC SUBJECT: no iteration needed
    elif ref_subject is not None:
        reference = normalized_data_list[ref_subject]
        aligned_data_list = []
        transformation_matrices = []
        
        for i, data in enumerate(normalized_data_list):
            R = torch_procrustes(data, reference)
            aligned_data_list.append(torch.matmul(data, R))
            transformation_matrices.append(R)
        
        # COMMON MODEL as the reference subject's data
        common_model = reference
    
    if return_perfmetrics:
        # Calculate performance metrics on GPU
        initial_feature_isc = cal_isc(normalized_data_list, mode="feature")
        final_feature_isc = cal_isc(aligned_data_list, mode="feature")
        
        initial_tp_isc = cal_isc(normalized_data_list, mode="timepoint")
        final_tp_isc = cal_isc(aligned_data_list, mode = "timepoint")
        
        initial_disparity_mat = cal_disparity_matrix(normalized_data_list)   
        final_disparity_mat = cal_disparity_matrix(aligned_data_list)
        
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
    else:
        return {
            'aligned_data_list': aligned_data_list,
            'transformation_matrices': transformation_matrices,
            'common_model': common_model,
        } 