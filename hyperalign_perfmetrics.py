import numpy as np

def calculate_feature_isc(data_list):
    """
    Calculate the ISC between all pairs of subjects in the data list.
    """
    n_subjects = len(data_list)
    isc_mat = np.zeros((n_subjects, n_subjects))
    
    for i in range(n_subjects):
        for j in range(n_subjects):
            # list of feature-wise correlations between two subjects
            num_features = data_list[i].shape[1]
            isc = np.array([np.corrcoef(data_list[i][:, k], 
                                        data_list[j][:, k])[0, 1] for k in range(num_features)])
            isc_mat[i,j] = np.mean(isc) # Average over all features/voxels 
            
    return isc_mat

def calculate_timepoint_isc(data_list):
    """
    Calculate the time-point ISC between all pairs of subjects in the data list.
    
    Parameters:
    data_list : list of np.array
        Each entry is a subject's fMRI data matrix (shape: time points x voxels).
    
    Returns:
    isc_mat : np.array
        A matrix (n_subjects x n_subjects) containing ISC values.
    """
    n_subjects = len(data_list)
    isc_mat = np.zeros((n_subjects, n_subjects))
    
    for i in range(n_subjects):
        for j in range(n_subjects):
            # Compute correlation of whole-brain activation patterns across time points
            num_timepoints = data_list[i].shape[0]
            isc = np.array([np.corrcoef(data_list[i][t, :], 
                                        data_list[j][t, :])[0, 1] for t in range(num_timepoints)
            ])
            isc_mat[i, j] = np.mean(isc)  # Average over time points
    
    return isc_mat

def calculate_disparity_matrix(data_list):
    """
    Calculate the disparity (distance between two matrices - Frobenius) between all pairs of subjects in the data list.
    """
    n_subjects = len(data_list)
    disparity_mat = np.zeros((n_subjects, n_subjects))
    
    for i in range(n_subjects):
        for j in range(n_subjects):
            disparity_mat[i,j] = np.linalg.norm(data_list[i] - data_list[j], 'fro')
    
    return disparity_mat