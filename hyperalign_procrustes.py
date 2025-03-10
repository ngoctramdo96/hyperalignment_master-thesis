import numpy as np
from scipy.linalg import orthogonal_procrustes

def euclidean_normalize(data):
    data_centered = data - np.mean(data, axis=0)
    data_norm = np.linalg.norm(data_centered, 'fro')
    return data_centered / data_norm

def zscore(data):
    data_centered = data - np.mean(data, axis=0)
    data_std = np.std(data_centered, axis=0)
    return data_centered / data_std

def create_conn_mat(data):
    """
    Create a connectivity matrix from a data matrix.
    Args:
        data (np.ndarray): Data matrix of shape (timepoints, voxels)
    Returns:
        np.ndarray: Connectivity matrix of shape (voxels, voxels)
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
            aligned_data1 (np.ndarray): Aligned version of data1
            aligned_data2 (np.ndarray): Aligned version of data2 
            transformation_matrix (np.ndarray): The orthogonal transformation matrix
            initial_disparity (float): The disparity between matrices before alignment
            final_disparity (float): The disparity between matrices after alignment
            initial_isc_mean (float): Mean intersubject correlation before alignment
            final_isc_mean (float): Mean intersubject correlation after alignment
    """
        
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
        'normalized_data_list': [data1_normalized, data2_normalized],
        'aligned_data_list': [data1_normalized, aligned_data2],
        'transformation_matrices': [np.eye(data1_normalized.shape[1]), R],
        'initial_disparity': initial_disparity,
        'final_disparity': final_disparity, 
        'initial_isc': initial_isc, #mean ISC before alignment
        'final_isc': final_isc #mean ISC after alignment
    }
    

def procrustes_hyperalign_multiple(data_list, method, iterations=3, normalize_method="euclidean"):
    """
    Performs Procrustes hyperalignment between multiple fMRI data matrices.
    
    Args:
        data_list (list of np.ndarray): List of fMRI data matrices of shape (timepoints, voxels)
        method (str): The method to use for hyperalignment. Either "RHA" or "CHA"
        normalize_method (str): The method to use for normalization. Either "euclidean" or "zscore" or "none"
        
    Returns:
        dict containing:
            normalized_data_list (list of np.ndarray): List of normalized data
            aligned_data (np.ndarray): Aligned version of data
            transformation_matrix (np.ndarray): The orthogonal transformation matrix
            common_model (np.ndarray): The mean of all aligned data
            initial_disparity (float): The disparity between matrices before alignment
            final_disparity (float): The disparity between matrices after alignment
            initial_isc_mean (float): Mean intersubject correlation before alignment
            final_isc_mean (float): Mean intersubject correlation after alignment
    """
    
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
        'normalized_data_list': normalized_data_list,
        'aligned_data_list': aligned_data_list,
        'transformation_matrices': transformation_matrices,
        'common_model': common_model,
        'initial_disparity_mat': initial_disparity_mat,
        'final_disparity_mat': final_disparity_mat,
        'initial_disparity': np.mean(initial_disparity_mat),
        'final_disparity': np.mean(final_disparity_mat),
        'initial_isc_mat': initial_isc_mat,
        'final_isc_mat': final_isc_mat,
        'initial_isc': np.mean(initial_isc_mat),
        'final_isc': np.mean(final_isc_mat)
    }
    
    

