import numpy as np
from scipy.linalg import orthogonal_procrustes
import nibabel as nib

def create_data_matrix(nifti_obj):
    """
    nifti_data: 4D fMRI data #only need to be loaded
    Load 4D fMRI data and return a data matrix of shape (timepoints, voxels)
    """
    #Load 4D fMRI data
    data_matrix = nifti_obj.get_fdata().reshape(-1, nifti_obj.shape[3]).T
    return data_matrix

def euclidean_normalize(data):
    """
    data (np.ndarray): data matrix of shape (timepoints, voxels) or (voxels, voxels) connectivity matrix
    Center and scale the data matrix.
    """
    data_centered = data - np.mean(data, axis=0)
    data_norm = np.linalg.norm(data_centered, 'fro')
    return data_centered / data_norm

def zscore(data, axis=0):
    """
    data (np.ndarray): data matrix of shape (timepoints, voxels) or (voxels, voxels) connectivity matrix/transformation matrix
    Center and scale the data matrix.
    """
    data_centered = data - np.mean(data, axis=axis)
    data_std = np.std(data_centered, axis=axis)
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
    return conn_mat

def calculate_mean_ISC(data1, data2):
    """
    Calculate the mean ISC between two data matrices.
    Args:
        data1 (np.ndarray): Data matrix of shape (timepoints, voxels) or (voxels, voxels) connectivity matrix
        data2 (np.ndarray): Data matrix of shape (timepoints, voxels) or (voxels, voxels) connectivity matrix
    Returns:
        float: ISC between the two data matrices
    """
    isc = np.array([np.corrcoef(data1[:, i], data2[:, i])[0, 1] for i in range(data1.shape[1])])
    return np.mean(isc)

def procrustes_hyperalign(data1, data2, method, normalize_method="euclidean"):
    """
    Performs Procrustes hyperalignment between two fMRI data matrices.
    
    Args:
        data1 (np.ndarray): First fMRI data matrix of shape (timepoints, voxels) for task data or (voxels, voxels) connectivity matrix for resting data
        data2 (np.ndarray): Second fMRI data matrix of shape (timepoints, voxels) for task data or (voxels, voxels) connectivity matrix for resting data
        normalize_method (str): The method to use for normalization. Either "euclidean" or "zscore" or "none"
        method (str): The method to use for hyperalignment. Either "RHA" or "CHA"
        
    Returns:
        dict containing:
            aligned_data_list (list of np.ndarray): List of aligned data
            transformation_matrices (list of np.ndarray): List of orthogonal transformation matrices
            initial_disparity (float): The disparity between matrices before alignment
            final_disparity (float): The disparity between matrices after alignment
            initial_isc (float): Mean intersubject correlation before alignment
            final_isc (float): Mean intersubject correlation after alignment
    """
    
    # transform 4D fMRI data to data matrix
    if str(type(data1).__name__) == "Nifti1Image":
        data1 = create_data_matrix(data1)
    if str(type(data2).__name__) == "Nifti1Image":
        data2 = create_data_matrix(data2)
        
    # Euclidean normalization: center and scale the data matrices
    """
    Without column-wise /feature-wise normalization, voxels with larger signals 
    (e.g., higher variance) would disproportionately influence the optimization, 
    leading to an Ri that prioritizes aligning those voxels at the expense of others.
    """

    # Center the data (subtract mean across timepoints for each feature/column)    
    if normalize_method == "euclidean": 
        data1_normalized = euclidean_normalize(data1)
        data2_normalized = euclidean_normalize(data2)
    elif normalize_method == "zscore":
        data1_normalized = zscore(data1)
        data2_normalized = zscore(data2)
    elif normalize_method == "none":
        data1_normalized = data1
        data2_normalized = data2
    
    if method == "CHA":
        data1_normalized = create_conn_mat(data1_normalized)
        data2_normalized = create_conn_mat(data2_normalized)
        

    # Calculate initial disparity (Frobenius norm of the difference)
    initial_disparity = np.linalg.norm(data1_normalized - data2_normalized, 'fro')
    
    # Calculate initial ISC (mean correlation across voxels)
    initial_isc = calculate_mean_ISC(data1_normalized, data2_normalized)
    
    # Compute optimal rotation matrix using orthogonal Procrustes
    R, final_disparity = orthogonal_procrustes(data2_normalized, data1_normalized)
    
    # Apply transformation
    aligned_data2 = data2_normalized @ R
    
    # Calculate final ISC after alignment
    final_isc = calculate_mean_ISC(data1_normalized, aligned_data2)
    
    return {
        'aligned_data_list': [data1_normalized, aligned_data2],
        'transformation_matrices': [np.eye(data1_normalized.shape[1]), R],
        'initial_disparity': initial_disparity,
        'final_disparity': final_disparity, 
        'initial_isc': initial_isc, #mean ISC before alignment
        'final_isc': final_isc #mean ISC after alignment
    }
    

def procrustes_hyperalign_multiple(data_list, method, iterations=3, normalize_method="euclidean", ref_subject=None):
    """
    Performs Procrustes hyperalignment between multiple fMRI data matrices.
    
    Args:
        data_list (list of np.ndarray): List of fMRI data matrices of shape (timepoints, voxels) or Nifti1Image
        method (str): The method to use for hyperalignment. Either "RHA" or "CHA"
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
    
    if ref_subject is None:
    # Initialize lists to store aligned data and transformation matrices
        aligned_data_list = [normalized_data_list[0]]  # First subject is initial reference
        
        # Iteratively align each subject to mean of previously aligned data - first iteration
        for data in normalized_data_list[1:]:
            # Calculate mean of previously aligned data
            reference = np.mean(aligned_data_list, axis=0)  # Takes mean across first dimension (subjects)
        
            # Align current subject to the mean of previously aligned data
            result = procrustes_hyperalign(reference, data, method, normalize_method="none")['aligned_data_list'][1]

            # Store results
            aligned_data_list.append(result)
            
        # Subsequent iterations to refine alignment
        transformation_matrices = []
        for _ in range(iterations - 1):
            reference = np.mean(aligned_data_list, axis=0)
            aligned_data_list = []
            for data in normalized_data_list: #align all subject to the new mean 
                result = procrustes_hyperalign(reference, data, method, normalize_method="none")
                aligned_data_list.append(result['aligned_data_list'][1])
                transformation_matrices.append(result['transformation_matrices'][1])
        
        common_model = reference # last iteration's reference
    
    elif ref_subject is not None:
        reference = normalized_data_list[ref_subject]
        aligned_data_list = [reference]
        transformation_matrices = [np.eye(reference.shape[1])]
        for data in normalized_data_list:
            result = procrustes_hyperalign(reference, data, method, normalize_method="none")
            aligned_data_list.append(result['aligned_data_list'][1])
            transformation_matrices.append(result['transformation_matrices'][1])
        
        common_model = reference # reference subject's data
    
    # Calculate initial and final disparities between all pairs of subjects
    n_subjects = len(normalized_data_list)
    initial_disparity_mat = np.zeros((n_subjects, n_subjects))
    final_disparity_mat = np.zeros((n_subjects, n_subjects))
    initial_isc_mat = np.zeros((n_subjects, n_subjects))
    final_isc_mat = np.zeros((n_subjects, n_subjects))
    
    # Set diagonal elements to 1 for ISC matrices
    np.fill_diagonal(initial_isc_mat, 1)
    np.fill_diagonal(final_isc_mat, 1)
    
    for i in range(n_subjects):
        for j in range(i+1, n_subjects):
            # Calculate initial disparity between normalized data
            initial_disp = np.linalg.norm(normalized_data_list[i] - normalized_data_list[j], 'fro')
            initial_disparity_mat[i,j] = initial_disp
            initial_disparity_mat[j,i] = initial_disp
            
            # Calculate final disparity between aligned data
            final_disp = np.linalg.norm(aligned_data_list[i] - aligned_data_list[j], 'fro')
            final_disparity_mat[i,j] = final_disp
            final_disparity_mat[j,i] = final_disp
            
            # Calculate ISC before and after alignment
            initial_isc = calculate_mean_ISC(normalized_data_list[i], normalized_data_list[j])
            final_isc = calculate_mean_ISC(aligned_data_list[i], aligned_data_list[j])
            
            # Store ISC values in matrices
            initial_isc_mat[i,j] = initial_isc
            initial_isc_mat[j,i] = initial_isc
            final_isc_mat[i,j] = final_isc 
            final_isc_mat[j,i] = final_isc

    
    return {
        'aligned_data_list': aligned_data_list,
        'transformation_matrices': transformation_matrices,
        'common_model': common_model,
        'initial_disparity_mat': initial_disparity_mat,
        'final_disparity_mat': final_disparity_mat,
        'initial_isc_mat': initial_isc_mat,
        'final_isc_mat': final_isc_mat,
    }

