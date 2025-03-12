import numpy as np
def calculate_ISC_matrix(data_list):
    """
    Calculate the ISC between all pairs of subjects in the data list.
    """
    n_subjects = len(data_list)
    isc_mat = np.zeros((n_subjects, n_subjects))
    np.fill_diagonal(isc_mat, 1)
    
    for i in range(n_subjects):
        for j in range(i+1, n_subjects):
            # list of feature-wise correlations between two subjects
            num_features = data_list[i].shape[1]
            isc = np.array([np.corrcoef(data_list[i][:, k], 
                                        data_list[j][:, k])[0, 1] for k in range(num_features)])
            isc_mat[i,j] = np.mean(isc)
            isc_mat[j,i] = np.mean(isc)
            
    return isc_mat

def calculate_disparity_matrix(data_list):
    """
    Calculate the disparity between all pairs of subjects in the data list.
    """
    n_subjects = len(data_list)
    disparity_mat = np.zeros((n_subjects, n_subjects))
    np.fill_diagonal(disparity_mat, 0)
    
    for i in range(n_subjects):
        for j in range(i+1, n_subjects):
            disparity_mat[i,j] = np.linalg.norm(data_list[i] - data_list[j], 'fro')
            disparity_mat[j,i] = disparity_mat[i,j]
    
    return disparity_mat