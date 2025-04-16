import numpy as np

def cal_isc(data_list, isc_type="feature"):
    """
    Calculate ISC between all pairs of subjects in the data list.

    Parameters:
    data_list : list of np.array
        Each entry is a subject's fMRI data matrix (shape: time points x voxels).
    isc_type : str
        "feature" for feature-wise ISC (voxel-wise across timepoints),
        "timepoint" for timepoint-wise ISC (across voxels per timepoint).

    Returns:
    isc_mat : np.array
        A matrix (n_subjects x n_subjects) containing ISC values.
    """
    # TEST sl-one array vector:
    if len(data_list[0].shape)==1:
        data_list = [data[np.newaxis, :] for data in data_list]

    n_subjects = len(data_list)
    isc_mat = np.ones((n_subjects, n_subjects))

    for i in range(n_subjects):
        for j in range(i + 1, n_subjects):  # Skip i==j
            subj_i = data_list[i]
            subj_j = data_list[j]

            if isc_type == "feature":
                # correlate over time, per voxel
                isc_vals = [np.corrcoef(subj_i[:, k], subj_j[:, k])[0, 1]
                            for k in range(subj_i.shape[1])]
            elif isc_type == "timepoint":
                # correlate over voxels, per timepoint
                isc_vals = [np.corrcoef(subj_i[k, :], subj_j[k, :])[0, 1]
                            for k in range(subj_i.shape[0])]
            else:
                raise ValueError("isc_type must be 'feature' or 'timepoint'.")

            isc_mat[i, j] = np.nanmean(isc_vals)
            isc_mat[j, i] = isc_mat[i, j]

    return isc_mat


def cal_disparity_matrix(data_list):
    """
    Calculate the disparity (distance between two matrices - Frobenius) between all pairs of subjects in the data list.
    """
    n_subjects = len(data_list)
    disparity_mat = np.zeros((n_subjects, n_subjects))

    if len(data_list[0].shape)==1:
        data_list = [data[np.newaxis, :] for data in data_list]
    
    for i in range(n_subjects):
        for j in range(n_subjects):
            disparity_mat[i,j] = np.linalg.norm(data_list[i] - data_list[j], 'fro')
    
    return disparity_mat