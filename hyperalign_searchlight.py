import numpy as np
from scipy.spatial.distance import cdist
from hyperalign_procrustes import procrustes_hyperalign_multiple

def get_searchlight_indices(coords, center, radius):
    """
    Get indices of voxels within a spherical searchlight.
    
    Args:
        coords (np.ndarray): Array of voxel coordinates, shape (n_voxels, 3)
        center (np.ndarray): Coordinates of searchlight center
        radius (float): Radius of searchlight sphere in voxel units
        
    Returns:
        np.ndarray: Indices of voxels within the searchlight sphere
    """
    distances = cdist([center], coords)[0]
    return np.where(distances <= radius)[0]

def create_searchlight_centers(coords, radius, stride=1):
    """
    Create centers for searchlight spheres across the brain volume.
    
    Args:
        coords (np.ndarray): Array of voxel coordinates, shape (n_voxels, 3)
        radius (float): Radius of searchlight sphere in voxel units
        stride (int): Step size for moving searchlight centers
        
    Returns:
        list: List of searchlight center coordinates
        list: List of voxel indices for each searchlight
    """
    # Get min and max coordinates to define the volume bounds
    min_coords = np.min(coords, axis=0)
    max_coords = np.max(coords, axis=0)
    
    centers = []
    indices_list = []
    
    # Generate centers across the volume
    for x in range(int(min_coords[0]), int(max_coords[0])+1, stride):
        for y in range(int(min_coords[1]), int(max_coords[1])+1, stride):
            for z in range(int(min_coords[2]), int(max_coords[2])+1, stride):
                center = np.array([x, y, z])
                indices = get_searchlight_indices(coords, center, radius)
                
                # Only keep searchlights with enough voxels
                if len(indices) >= 10:  # Minimum number of voxels threshold
                    centers.append(center)
                    indices_list.append(indices)
                    
    return centers, indices_list

def searchlight_hyperalignment(data_list, coords, radius=3, stride=2, method="RHA", 
                             iterations=3, normalize_method="euclidean"):
    """
    Perform searchlight-based hyperalignment.
    
    Args:
        data_list (list): List of subject data arrays, each of shape (timepoints, voxels)
        coords (np.ndarray): Array of voxel coordinates, shape (n_voxels, 3)
        radius (float): Radius of searchlight sphere in voxel units
        stride (int): Step size for moving searchlight centers
        method (str): Hyperalignment method ("RHA" or "CHA")
        iterations (int): Number of iterations for alignment
        normalize_method (str): Normalization method ("euclidean", "zscore", or "none")
        
    Returns:
        dict: Results containing aligned data, transformation matrices, and performance metrics
    """
    # Get searchlight centers and their corresponding voxel indices
    centers, searchlight_indices = create_searchlight_centers(coords, radius, stride)
    
    n_subjects = len(data_list)
    n_voxels = data_list[0].shape[1]
    
    # Initialize transformation matrices for each subject
    transformation_matrices = [np.eye(n_voxels) for _ in range(n_subjects)]
    
    # Process each searchlight
    for center_idx, indices in enumerate(searchlight_indices):
        # Extract data for current searchlight
        searchlight_data = [subj_data[:, indices] for subj_data in data_list]
        
        # Perform hyperalignment on searchlight data
        results = procrustes_hyperalign_multiple(
            searchlight_data, 
            method=method,
            iterations=iterations,
            normalize_method=normalize_method
        )
        
        # Update transformation matrices for each subject
        for subj in range(n_subjects):
            if subj > 0:  # Skip reference subject
                # Update only the rows and columns corresponding to this searchlight
                for i, idx in enumerate(indices):
                    for j, jdx in enumerate(indices):
                        transformation_matrices[subj][idx, jdx] = \
                            results['transformation_matrices'][subj-1][i, j]
    
    # Apply final transformations to get aligned data
    aligned_data_list = [
        data_list[0]  # Reference subject remains unchanged
    ]
    
    # Apply transformations to other subjects
    for i in range(1, n_subjects):
        aligned_data = data_list[i] @ transformation_matrices[i]
        aligned_data_list.append(aligned_data)
    
    # Calculate final common model
    common_model = np.mean(aligned_data_list, axis=0)
    
    return {
        'aligned_data_list': aligned_data_list,
        'transformation_matrices': transformation_matrices,
        'common_model': common_model,
        'searchlight_centers': centers,
        'searchlight_indices': searchlight_indices
    }
