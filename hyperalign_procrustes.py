import numpy as np
from hyperalign_perfmetrics import *
from pingouin import partial_corr
import pandas as pd
import numpy as np
from sklearn.covariance import GraphicalLasso
from nilearn import datasets
from nilearn.image import load_img

def create_data_matrix(data_4D, brain_mask=None):
    """
    Load 4D fMRI data and return a data matrix of shape (timepoints, voxels)
    """
    data_matrix = data_4D.reshape(-1, data_4D.shape[3]).T.copy()
    
    if brain_mask is not None:
        brain_mask = brain_mask.flatten().astype(bool)  # Ensure brain_mask is boolean
        data_matrix = data_matrix[:, brain_mask]  # Keep columns based on brain_mask
        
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

def create_conn_mat(data):
    """
    data (np.ndarray): Data matrix of shape (timepoints, voxels)
    Create a connectivity matrix of shape (voxels, voxels) from a data matrix of shape (timepoints, voxels).
    """
    if np.any(np.isnan(data)):
        raise ValueError("Input data contains NaN values. Please clean the data before proceeding.")
    
    conn_mat = np.corrcoef(data, rowvar=False) # correlation between columns/voxels/features
    
    # Handle NaN values resulted by divide by 0 
    conn_mat = np.nan_to_num(conn_mat, nan=0.0)
    # Set diagonal elements to 1
    np.fill_diagonal(conn_mat, 1.0)
            
    return conn_mat

# FIX ME: need to resample to 5mm 
cort_atlas = datasets.fetch_atlas_harvard_oxford('cort-maxprob-thr25-2mm')
subcort_atlas = datasets.fetch_atlas_harvard_oxford('sub-maxprob-thr25-2mm')

def define_targets(cort_atlas=cort_atlas, subcort_atlas=subcort_atlas):
    """
    Load and combine Harvard-Oxford cortical and subcortical atlases.
    
    Args:
        cort_atlas: Cortical atlas data
        subcort_atlas: Subcortical atlas data
        
    Returns:
        tuple: Flattened cortical and subcortical atlas data
    """
    # Load and combine both atlases
    cort_img = load_img(cort_atlas.maps)
    subcort_img = load_img(subcort_atlas.maps)

    # Get data from both atlases
    cort_data = cort_img.get_fdata()
    subcort_data = subcort_img.get_fdata()
    
    # Reshape atlases to match data dimensions
    cort_data_flat = cort_data.flatten()
    subcort_data_flat = subcort_data.flatten()

    return cort_data_flat, subcort_data_flat

def create_conn_matt_new(data):  # FIX ME: IN DEVELOPING - CONSIDER - how about brain mask??? brain mask shift everything 
                                # data got from searchlight is different
                                # fix: subtract not from data for serachlight but whole brain data to create target timeseries 
    """
    Create connectivity matrix between Harvard-Oxford atlas regions and voxels.
    
    Args:
        data (np.ndarray): Data matrix of shape (timepoints, voxels)
        
    Returns:
        np.ndarray: Connectivity matrix of shape (n_regions, n_voxels) representing correlations
                   between Harvard-Oxford atlas regions and voxels
    """
    # Get atlas data
    cort_data, subcort_data = define_targets()

    # Get number of regions
    n_cort_regions = int(np.max(cort_data))
    n_subcort_regions = int(np.max(subcort_data))
    n_regions = n_cort_regions + n_subcort_regions
    
    n_voxels = data.shape[1]
    conn_mat = np.zeros((n_regions, n_voxels))

    # For each cortical region
    for region in range(1, n_cort_regions + 1):
        # Get voxels belonging to this region
        region_mask = (cort_data == region)
        
        if np.sum(region_mask) > 0:
            # Calculate mean time series for this region
            region_ts = np.mean(data[:, region_mask], axis=1)
            
            # Calculate correlation with all voxels
            conn_mat[region-1] = np.corrcoef(region_ts, data, rowvar=False)[0, 1:]

    # For each subcortical region
    for region in range(1, n_subcort_regions + 1):
        # Get voxels belonging to this region
        region_mask = (subcort_data == region)
        
        if np.sum(region_mask) > 0:
            # Calculate mean time series for this region
            region_ts = np.mean(data[:, region_mask], axis=1)
            
            # Calculate correlation with all voxels
            conn_mat[n_cort_regions + region-1] = np.corrcoef(region_ts, data, rowvar=False)[0, 1:]
    
    return conn_mat

def create_conn_mat_partial_correlation(data):
    """
    data (np.ndarray): Data matrix of shape (timepoints, voxels)
    """
    n_voxels = data.shape[1]
    connectivity_matrix = np.eye(n_voxels)

    df = pd.DataFrame(data)

    # Compute partial correlations pairwise
    for i in range(n_voxels):
        for j in range(i+1, n_voxels):
            covar = list(df.columns.drop([i, j]))  # Control for all other voxels
            r = partial_corr(data=df, x=i, y=j, covar=covar)['r'].values[0]
            connectivity_matrix[i, j] = r
            connectivity_matrix[j, i] = r  # Symmetry

    return connectivity_matrix


# def create_conn_mat_partial_correlation(data, alpha=0.5):
#     """
#     Compute partial correlation-based connectivity matrix using Graphical Lasso.

#     Parameters:
#     data (np.ndarray): Time series data of shape (timepoints, voxels)
#     alpha (float): Regularization parameter for Graphical Lasso (higher -> sparser)

#     Returns:
#     np.ndarray: Partial correlation matrix of shape (voxels, voxels)
#     """
#     model = GraphicalLasso(alpha=alpha)
#     model.fit(data)

#     precision = model.precision_  # Inverse covariance (precision matrix)

#     # Convert precision matrix to partial correlation matrix
#     D = np.sqrt(np.diag(precision))
#     partial_corr = -precision / np.outer(D, D)
#     np.fill_diagonal(partial_corr, 1.0)

#     return partial_corr


# def cal_procrustes_transmat(data, reference):
#     """
#     Compute the orthogonal Procrustes transformation
#     """
#     U, _, Vt = np.linalg.svd(data.T @ reference)
#     return U @ Vt


def cal_procrustes_transmat_truncated(data, reference, var_thresh=0.8, cond_thresh=1e5):
    """
    Compute the orthogonal Procrustes transformation with SVD truncation
    to retain a target proportion of variance if the matrix is ill-conditioned.

    Parameters:
    - data
    - reference
    - var_thresh: float, desired variance proportion to retain (e.g., 0.8 for 80%)
    - cond_thresh: float, threshold for ill-conditioning

    Returns:
    - R:          np.ndarray, transformation matrix (voxels x voxels)
    """
    product = data.T @ reference
    U, S, Vt = np.linalg.svd(product)
    condition_number = S[0] / (S[-1] + 1e-12)  # Avoid divide by zero

    if condition_number > cond_thresh:
        # print(f"Ill-conditioned matrix detected (cond={condition_number:.2e}), applying variance-based SVD truncation.")
        
        # Calculate cumulative explained variance
        variance_ratios = S**2 / np.sum(S**2)
        cumulative_variance = np.cumsum(variance_ratios)

        # Find minimum number of components to reach desired variance
        k = np.searchsorted(cumulative_variance, var_thresh) + 1
        # print(f"Keeping top {k} components to retain at least {var_thresh*100:.0f}% variance.")

        # Truncate
        U_k = U[:, :k]
        S_k = S[:k]
        Vt_k = Vt[:k, :]
        R = U_k @ np.diag(S_k) @ Vt_k
    else:
        R = U @ Vt  # Classic orthogonal Procrustes

    return R



def cal_procrustes_transmat(data, reference, threshold=1e-2, cond_thresh=1e-5):
    """
    Compute the orthogonal Procrustes transformation with optional 
    regularization if the matrix is ill-conditioned.

    Parameters:
    - data
    - reference
    - threshold:  float, minimum allowed singular value (for clipping)
    - cond_thresh: float, threshold above which we consider the matrix ill-conditioned

    Returns:
    - R:          np.ndarray, transformation matrix (voxels x voxels)
    """

    product = data.T @ reference
    U, S, Vt = np.linalg.svd(product)

    # regularization with clipping seem to make it worst
    # condition_number = S[0] / (S[-1] + 1e-12)  # Avoid divide by zero

    # if condition_number > cond_thresh:
    #     print(f"Ill-conditioned matrix detected (cond={condition_number:.2e}), applying singular value clipping.")
    #     S = np.clip(S, threshold, None)
    #     R = U @ np.diag(S) @ Vt
    # else:
    #     R = U @ Vt  # Classic orthogonal Procrustes

    R = U @ Vt

    return R


def procrustes_hyperalign(data_list,  hyp_method = "RHA", ref_subject=None):
    """
    Performs Procrustes hyperalignment between multiple fMRI data matrices.
    
    Args:
        data_list (list of np.ndarray): List of fMRI data matrices of shape (timepoints, voxels) or 4D (x,y,z,t)
        normalize_method (str): The method to use for normalization the input data. Either "euclidean" or "zscore" or None
        hyp_method (str): The method to use for hyperalignment. Either "RHA" for response-based hyperalignment or "CHA" for connectivity-based hyperalignment
        ref_subject (int): The index of the reference subject, if None, align to common model, index starts from 0
    Returns:
        dict containing:
            aligned_data_list (list of np.ndarray): List of aligned data matrices
            transformation_matrices (list of np.ndarray): List of orthogonal transformation matrices
            common_model (np.ndarray): The mean of all aligned data, equal the reference subject's data if ref_subject is not None
            initial_disparity_mat (np.ndarray): Matrix of initial disparities between all pairs of subjects
            final_disparity_mat (np.ndarray): Matrix of final disparities between all pairs of subjects
            initial_feature_isc (np.ndarray): Matrix of initial feature ISCs between all pairs of subjects
            final_feature_isc (np.ndarray): Matrix of final feature ISCs between all pairs of subjects
            'initial_tp_isc': Matrix of initial timepoint ISCs between all pairs of subjects
            'final_tp_isc': Matrix of initial timepoint ISCs between all pairs of subjects
    """
    
    # TRANSFORM 4D NUMPY DATA TO 2D NUMPY ARRAY 
    if len(data_list[0].shape) == 4:
        for i in range(len(data_list)):
            data_list[i] = create_data_matrix(data_list[i])
    
    # NORMALIZE THE DATA MATRICES
    """
    Without column-wise /feature-wise normalization, voxels with larger signals 
    (e.g., higher variance) would disproportionately influence the optimization, 
    leading to an Ri that prioritizes aligning those voxels at the expense of others.
    """
    normalized_data_list = [zscore(data) for data in data_list]
    del data_list 
    
    # CREATE CONNECTIVITY MATRICES IF CHA IS USED
    if hyp_method == "CHA":
        normalized_data_list = [create_conn_mat(data) for data in normalized_data_list]
        # normalized_data_list = [create_conn_mat_partial_correlation(data) for data in normalized_data_list]
        normalized_data_list = [zscore(data) for data in normalized_data_list]
    
    # HYPERALIGNMENT TO COMMON MODEL
    if ref_subject is None:
        
        # FIRST ITERATION: Iteratively align each subject to mean of previously aligned data
        aligned_data_list = [normalized_data_list[0]] 
        for data in normalized_data_list[1:]:
            reference = np.mean(aligned_data_list, axis=0)
            R = cal_procrustes_transmat(data, reference)
            aligned_data_list.append(data @ R)
            
        # SUBSEQUENT ITERATIONS: Refine alignment by aligning each subject to the mean of all previously aligned data
        transformation_matrices = []
        for iter in range(2):
            reference = np.mean(aligned_data_list, axis=0)
            aligned_data_list = []
            for data in normalized_data_list:
                R = cal_procrustes_transmat(data, reference)
                aligned_data_list.append(data @ R)
                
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
            R = cal_procrustes_transmat(data, reference)
            aligned_data_list.append(data @ R)
            transformation_matrices.append(R)
        
        # COMMON MODEL as the reference subject's data
        common_model = reference 
        
        
    # CALCULATE PERFORMANCE METRICS
    initial_feature_isc = cal_isc(normalized_data_list, isc_type="feature")
    final_feature_isc = cal_isc(aligned_data_list, isc_type="feature")
    
    initial_tp_isc = cal_isc(normalized_data_list, isc_type="timepoint")
    final_tp_isc = cal_isc(aligned_data_list, isc_type="timepoint")
    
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