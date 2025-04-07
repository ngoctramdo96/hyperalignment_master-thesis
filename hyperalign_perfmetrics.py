import numpy as np

def cal_isc(data_list, isc_type="feature"):
    """
    Calculate ISC between all pairs of subjects in the data list.
    
    Parameters:
    data_list : list of np.array
        Each entry is a subject's fMRI data matrix (shape: time points x voxels / voxel x voxel).
    isc_type : str
        "feature" for feature-wise ISC (voxel-wise across timepoints),
        "timepoint" for timepoint-wise ISC (across voxels per timepoint).
    
    Returns:
    isc_mat : np.array
        A matrix (n_subjects x n_subjects) containing ISC values.
    """
    n_subjects = len(data_list)
    isc_mat = np.ones((n_subjects, n_subjects))
    
    # Set rowvar and dimension based on isc_type
    rowvar = False if isc_type == "feature" else True
    dim = 1 if isc_type == "feature" else 0  # 1 for voxels, 0 for timepoints
    
    for i in range(n_subjects):
        for j in range(i + 1, n_subjects):  # Skip i == j
            # Compute correlation matrix
            corr_mat = np.corrcoef(data_list[i], data_list[j], rowvar=rowvar)
            num_elements = data_list[i].shape[dim]  # num_features or num_timepoints
            # Extract upper-right quadrant
            isc = corr_mat[:num_elements, num_elements:]
            # Take diagonal of the quadrant for matching elements
            isc = np.diagonal(isc, offset=0)
            isc_mat[i, j] = np.nanmean(isc)
            isc_mat[j, i] = isc_mat[i, j]
    
    return isc_mat

def cal_disparity_matrix(data_list):
    """
    Calculate the disparity (distance between two matrices - Frobenius) between all pairs of subjects in the data list.
    """
    n_subjects = len(data_list)
    disparity_mat = np.zeros((n_subjects, n_subjects))
    
    for i in range(n_subjects):
        for j in range(n_subjects):
            disparity_mat[i,j] = np.linalg.norm(data_list[i] - data_list[j], 'fro')
    
    return disparity_mat