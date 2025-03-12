#%%
import numpy as np
from hyperalign_procrustes import procrustes_hyperalign, create_data_matrix, zscore
from math import prod

def voxel_tracking(input, image_shape, type):
    x, y, z = np.meshgrid(np.arange(image_shape[0]), 
                         np.arange(image_shape[1]),
                         np.arange(image_shape[2]))
    coords = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    
    coord_dict = {tuple(coord): idx for idx, coord in enumerate(coords)}
    
    if type=="index_to_coord":
        return [key for key, value in coord_dict.items() if value == input]
    elif type=="coord_to_index":
        return coord_dict[input] 
    
def get_searchlight_indices(center, radius=1, min_coords=None, max_coords=None):
    """
    Get indices of points in a 3x3x3 cube centered around the given point,
    only including points that fall within the valid coordinate bounds.
    
    Args:
        center (np.ndarray): Coordinates of searchlight center (x,y,z)
        radius (int): Radius in voxel units (default=1, determines cube size)
        min_coords (np.ndarray, optional): Minimum valid coordinates (x,y,z)
        max_coords (np.ndarray, optional): Maximum valid coordinates (x,y,z)
        
    Returns:
        np.ndarray: Array of coordinates for valid points in the cube
    """
    # Generate ranges for each dimension
    x_range = np.arange(center[0] - radius, center[0] + radius + 1)
    y_range = np.arange(center[1] - radius, center[1] + radius + 1)
    z_range = np.arange(center[2] - radius, center[2] + radius + 1)
    
    # Create meshgrid of all points
    x, y, z = np.meshgrid(x_range, y_range, z_range)
    
    # Stack coordinates into a single array
    all_points = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    
    # If bounds are provided, filter points to only include those within bounds
    if min_coords is not None and max_coords is not None:
        # Create mask for points within bounds
        within_bounds = np.all((all_points >= min_coords) & (all_points <= max_coords), axis=1)
        all_points = all_points[within_bounds]
    
    return all_points.astype(int)

#%%
# Test get_searchlight_indices
# center = np.array([5, 5, 5])
# radius = 1
# min_coords = np.array([0, 0, 0]) 
# max_coords = np.array([10, 10, 10])

# # Get indices for a searchlight centered at (5,5,5)
# indices = get_searchlight_indices(center, radius, min_coords, max_coords)
# print("Searchlight indices shape:", indices.shape)
# print("Sample indices:\n", indices[:5])

# # Test edge case - searchlight at volume boundary
# edge_center = np.array([0, 0, 0])
# edge_indices = get_searchlight_indices(edge_center, radius, min_coords, max_coords)
# print("\nEdge searchlight indices shape:", edge_indices.shape)
# print("Edge indices:\n", edge_indices)

# # Test without boundary constraints
# unbounded_indices = get_searchlight_indices(center, radius)
# print("\nUnbounded searchlight indices shape:", unbounded_indices.shape)
# print("Unbounded indices:\n", unbounded_indices[:5])

#%%
def determine_local_images(image_shape, radius=1, stride=1, min_voxels=0):
    """
    Determine local images for searchlight spheres across the brain volume.
    
    Args:
        image_shape (tuple): Shape of the brain volume (x, y, z)
        radius (int): Radius in voxel units (1 radius = 1 voxel)
        stride (int): Step size for moving searchlight centers
        min_voxels (int): Minimum number of voxels in a searchlight
    Returns:
        list: List of searchlight center coordinates
        list: List of voxel indices for each searchlight
    """
    # Define volume bounds from image shape
    min_coords = np.array([0, 0, 0])
    max_coords = np.array([s-1 for s in image_shape])
    
    # Generate all possible coordinates
    x, y, z = np.meshgrid(np.arange(image_shape[0]), 
                         np.arange(image_shape[1]),
                         np.arange(image_shape[2]))
    coords = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    
    # Create a dictionary for fast coordinate lookup
    local_images_dict = {}
    
    # Generate centers across the volume
    for x in range(0, image_shape[0], stride):
        for y in range(0, image_shape[1], stride):
            for z in range(0, image_shape[2], stride):
                center = np.array([x, y, z])
                local_images_dict[tuple(center)] = {'coords': [], 'indices': []}

                # Get neighbor coordinates, passing bounds to filter invalid points
                local_img_coords = get_searchlight_indices(center, radius, min_coords, max_coords)

                # Only keep searchlights with enough voxels
                if len(local_img_coords) >= min_voxels:
                    for coord in local_img_coords:
                        coord_tuple = tuple(coord)
                        local_images_dict[tuple(center)]['coords'].append(coord_tuple)
                        local_images_dict[tuple(center)]['indices'].append(voxel_tracking(coord_tuple, image_shape, "coord_to_index"))

    # Usage example
    # image_shape = (4, 4, 4)
    # coords_dict, indices_dict = determine_local_images(image_shape=image_shape, radius=1, stride=1)

    return local_images_dict


#%%
def searchlight_hyperalign(data_list, image_shape, radius, stride, method="CHA", iterations=3, 
                               normalize_method="euclidean", ref_subject=None, save_transmat=False):
    """
    Perform searchlight-based hyperalignment.
    
    Args:
        data_list (list): List of subject data arrays, each of shape (timepoints, voxels) or Nifti1Image
        image_shape (tuple): Shape of the brain volume (x, y, z, timepoints)
        radius (float): Radius of searchlight sphere in voxel units
        stride (int): Step size for moving searchlight centers
        method (str): Hyperalignment method ("RHA" or "CHA")
        iterations (int): Number of iterations for alignment
        normalize_method (str): Normalization method ("euclidean", "zscore", or "none")
        ref_subject (int): The index of the reference subject, if None, align to common model, index starts from 0
        save_transmat (bool): Whether to save the transformation matrices
    Returns:
        dict: Results containing transformation matrices and performance metrics for each searchlight
    """
    
    # Get all searchlight centers and their corresponding voxel indices
    # Dict contain the center coordinates as keys, and the coords and indices of the voxels in the searchlight as values
    local_images_dict = determine_local_images(image_shape[:-1], radius, stride)
    
    n_subjects = len(data_list)
    
    # Initialize transformation matrices for each subject (identity matrix)
    if str(type(data_list[0]).__name__) == "Nifti1Image":
        n_voxels = prod(data_list[0].shape[:-1])
        transformation_matrices = [np.eye(n_voxels) for _ in range(n_subjects)]
    elif str(type(data_list[0]).__name__) == "ndarray":
        n_voxels = data_list[0].shape[1]
        transformation_matrices = [np.eye(n_voxels) for _ in range(n_subjects)]
    
    # Process each searchlight
    initial_local_disparity = []
    final_local_disparity = []
    initial_local_isc = []
    final_local_isc = []
    
    # Local hyperalignment for each searchlight
    num_processed_center = 0
    total_centers = len(local_images_dict.keys())
    
    for center, local_image_info in local_images_dict.items():
        # Extract data for current searchlight
        
        if str(type(data_list[0]).__name__) == "Nifti1Image":
            # local images of all subjects
            local_image_data = []
            
            for subj_image in data_list:
                # extract data of all neighboring voxels in the searchlight
                subj_voxel_data = []
                for coord in local_image_info['coords']:
                    subj_voxel_data.append(subj_image.slicer[
                        coord[0]:coord[0]+1,
                        coord[1]:coord[1]+1,
                        coord[2]:coord[2]+1,
                        :
                    ].get_fdata())
                
                # concatenate the data of all neighboring voxels in the searchlight
                subj_local_image = np.concatenate(subj_voxel_data, axis=0)
                
                # flatten the data of all neighboring voxels into shape (timepoints, voxels)
                subj_local_data = create_data_matrix(subj_local_image)
                local_image_data.append(subj_local_data)
        
        elif str(type(data_list[0]).__name__) == "ndarray":
            # local images of all subjects
            local_image_data = []
            for subj_data in data_list:
                local_image_data.append(subj_data[:, local_image_info['indices']])
        

        # Perform hyperalignment on searchlight data
        local_results = procrustes_hyperalign(
            local_image_data,
            method=method,
            iterations=iterations,
            normalize_method=normalize_method,
            ref_subject=ref_subject
        )
        local_trans_mat = local_results['transformation_matrices']
        
        # CHECH AND MAYBE FIX THIS
        # Calculate whole brain transformation matrices for each subject
        for subj in range(n_subjects):
            # Update only the rows and columns corresponding to this searchlight
            for i, idx in enumerate(local_image_info['indices']):
                for j, jdx in enumerate(local_image_info['indices']):
                    transformation_matrices[subj][idx, jdx] += local_trans_mat[subj][i, j]
        
        # z-score each column to prevent scaling effects:
        for subj in range(n_subjects):
            transformation_matrices[subj] = zscore(transformation_matrices[subj], axis=0)
        
        # Set the reference subject's transformation matrix to the identity matrix
        if ref_subject is not None:
            transformation_matrices[ref_subject] = np.eye(n_voxels)
                    
        # Calculate performance metrics # FIX ME
        initial_local_disparity.append(local_results['initial_disparity_mat'].mean())
        final_local_disparity.append(local_results['final_disparity_mat'].mean())
        initial_local_isc.append(local_results['initial_isc_mat'].mean())
        final_local_isc.append(local_results['final_isc_mat'].mean())
                    
        # Update the number of processed searchlights
        num_processed_center += 1
        print(f"Processed {num_processed_center/total_centers*100:.2f}% searchlights")
    
    # Save transformation matrices
    if save_transmat:
        if ref_subject is not None:
            np.save(f'sl_transmat_{method}_{normalize_method}_{ref_subject}.npy', transformation_matrices)
        else:
            np.save(f'sl_transmat_{method}_{normalize_method}_commonmodel.npy', transformation_matrices)

    return {
        'transformation_matrices': transformation_matrices,
        'initial_local_disparity': initial_local_disparity,
        'final_local_disparity': final_local_disparity,
        'initial_local_isc': initial_local_isc,
        'final_local_isc': final_local_isc
    }

#%%
