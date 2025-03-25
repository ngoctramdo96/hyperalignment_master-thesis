#%%
import numpy as np
from hyperalign_procrustes import procrustes_hyperalign, create_data_matrix, zscore
from math import prod
import h5py
import os

# def voxel_tracking(input, image_shape, type):
#     """
#     Convert between voxel indices and coordinate as to keep track of the voxel location in anatomical space.
    
#     Args:
#         input (int or tuple): Voxel index or coordinate
#         image_shape (tuple): Shape of the brain volume (x, y, z, timepoints)
#         type (str): Type of conversion ("index_to_coord" or "coord_to_index")
#     Returns:
#         int or tuple: Converted voxel index or coordinate
#     """
#     x, y, z = np.meshgrid(np.arange(image_shape[0]), 
#                          np.arange(image_shape[1]),
#                          np.arange(image_shape[2]))
#     coords = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    
#     coord_dict = {tuple(coord): idx for idx, coord in enumerate(coords)}
    
#     if type=="index_to_coord":
#         return [key for key, value in coord_dict.items() if value == input]
#     elif type=="coord_to_index":
#         return coord_dict[input]
    
def voxel_tracking(input, image_shape, conversion_type):
    """
    Convert between voxel indices and coordinates to track voxel location in anatomical space.
    
    Args:
        input (int or tuple): Voxel index or coordinate.
        image_shape (tuple): Shape of the brain volume (x, y, z).
        conversion_type (str): Type of conversion ("index_to_coord" or "coord_to_index").
        
    Returns:
        int or tuple: Converted voxel index or coordinate.
    """
    x_dim, y_dim, z_dim = image_shape[:3]
    
    if conversion_type == "index_to_coord":
        z = input % z_dim
        y = (input // z_dim) % y_dim
        x = input // (y_dim * z_dim)
        return (x, y, z)
    
    else:  # coord_to_index
        x, y, z = input
        return x * (y_dim * z_dim) + y * z_dim + z
    
def get_searchlight_indices(center, image_shape, radius=1):
    """
    Get indices of points in a cube centered around the given point
    
    Args:
        center (np.ndarray): Coordinates of searchlight center (x,y,z)
        image_shape (tuple): Shape of the brain volume (x, y, z, timepoints)
        radius (int): Radius in voxel units (radius=1 means 1 step to all directions from the center, results in a 3x3x3 cube)

    Returns:
        np.ndarray: Array of coordinates for valid points in the cube
    """
    # Define volume bounds from image shape as to exclude points outside the brain volume
    min_coords = np.array([0, 0, 0])
    max_coords = np.array([s-1 for s in image_shape])
    
    # Generate ranges for each dimension
    x_range = np.arange(center[0] - radius, center[0] + radius + 1)
    y_range = np.arange(center[1] - radius, center[1] + radius + 1)
    z_range = np.arange(center[2] - radius, center[2] + radius + 1)
    
    # Create meshgrid of all points
    x, y, z = np.meshgrid(x_range, y_range, z_range)
    
    # Stack coordinates into a single array
    all_points = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    
    # Create mask for points within bounds
    within_bounds = np.all((all_points >= min_coords) & (all_points <= max_coords), axis=1)
    all_points = all_points[within_bounds]
    
    return all_points.astype(int)


def searchlight_hyperalign(data_list, image_shape, radius, stride, hyp_method, iterations=3, 
                         normalize_method="euclidean", ref_subject=None,
                         correct_transmat="z-score", output_dir=None, save_mem=False):
    """
    Perform searchlight-based hyperalignment with improved memory management.
    
    Args:
        data_list (list of np.ndarray or list of Nifti1Image): List of fMRI data matrices of shape (timepoints, voxels)
        image_shape (tuple): Shape of the brain volume (x, y, z, timepoints)
        radius (float): Radius of searchlight sphere in voxel units
        stride (int): Stride of searchlight sphere in voxel units
        hyp_method (str): Hyperalignment method ("RHA" or "CHA")
        iterations (int): Number of iterations for alignment
        normalize_method (str): Normalization method ("euclidean", "zscore", or "none")
        ref_subject (int): The index of the reference subject, if None, align to common model, index starts from 0
        correct_transmat (str): How to normalize the transformation matrices 
                              ("z-score", "count", or "none")
        output_dir (str): Directory to save results when using save_mem=True
        save_mem (bool): Whether to save matrices to disk to save memory
    Returns:
        dict: Results containing performance metrics for each searchlight
    """
    
    ### CALCULATE NUMBER OF VOXELS AND SUBJECTS ###
    n_subjects = len(data_list)
    if str(type(data_list[0]).__name__) == "Nifti1Image":
        n_voxels = prod(data_list[0].shape[:-1])
    else:
        n_voxels = data_list[0].shape[1]
    
    ### SET UP TRANSFORMATION MATRICES STORAGE ###
    transformation_matrices = None
    h5_files = []
    
    try:
        if save_mem:
            # create separate files for each subject
            for subj in range(n_subjects):
                trans_mat_file = os.path.join(output_dir, f'transmat_subj{subj+1}_{hyp_method}_{normalize_method}_{ref_subject if ref_subject is not None else "commonmodel"}_{correct_transmat}correction.h5')
                h5_file = h5py.File(trans_mat_file, 'w')
                h5_file.create_dataset('matrix', (n_voxels, n_voxels), dtype='float32')
                h5_file['matrix'][:] = np.zeros((n_voxels, n_voxels))
                h5_file.create_dataset('count', (n_voxels, n_voxels), dtype='float32')
                h5_file['count'][:] = np.zeros((n_voxels, n_voxels))
                h5_files.append(h5_file)
        else:
            transformation_matrices = [np.zeros((n_voxels, n_voxels)) for _ in range(n_subjects)]
            count_matrices = [np.zeros((n_voxels, n_voxels)) for _ in range(n_subjects)]
        
        ### SET UP PERFORMANCE METRICS STORAGE ###
        initial_local_disparity = []
        final_local_disparity = []
        initial_local_feature_isc = []
        final_local_feature_isc = []
        initial_local_tp_isc = []
        final_local_tp_isc = []
        
        ### SEARCHLIGHT ALIGNMENT ###
        
        # generate all searchlight centers
        x, y, z = np.meshgrid(np.arange(image_shape[0]), 
                             np.arange(image_shape[1]),
                             np.arange(image_shape[2]), indexing="ij")
        all_coords = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
        centers = all_coords[::stride]
        total_centers = len(centers)
                
        # hyperalign each searchlight
        for center_idx, center in enumerate(centers):
            
            # get neighboring voxels
            local_image_coords = get_searchlight_indices(center, image_shape[:-1], radius)
            local_image_indices = [voxel_tracking(tuple(coord), image_shape, "coord_to_index") 
                                 for coord in local_image_coords]
            
            # extract local data
            local_image_data = []
            if str(type(data_list[0]).__name__) == "Nifti1Image":
                for subj_image in data_list:
                    subj_voxel_data = []
                    for coord in local_image_coords:
                        subj_voxel_data.append(subj_image.slicer[
                            coord[0]:coord[0]+1,
                            coord[1]:coord[1]+1,
                            coord[2]:coord[2]+1,
                            :
                        ].get_fdata())
                    subj_local_image = np.concatenate(subj_voxel_data, axis=0)
                    local_image_data.append(create_data_matrix(subj_local_image))
            else:
                for subj_data in data_list:
                    local_image_data.append(subj_data[:, local_image_indices])
            
            # perform local hyperalignment
            local_results = procrustes_hyperalign(
                local_image_data,
                hyp_method=hyp_method,
                iterations=iterations,
                normalize_method=normalize_method,
                ref_subject=ref_subject
            )
            
            for mat in local_results['transformation_matrices']:
                if (mat!=1) & (mat!=-1):
                    print(center)
            
            # update the whole brain transformation matrices by adding the local transformation matrices at the corresponding voxel locations
            for subj in range(n_subjects):
                if save_mem:
                    current_matrix = h5_files[subj]['matrix'][:]
                    current_count = h5_files[subj]['count'][:]
                    
                    for i, idx in enumerate(local_image_indices):
                        for j, jdx in enumerate(local_image_indices):
                            current_matrix[idx, jdx] += local_results['transformation_matrices'][subj][i, j]
                            current_count[idx, jdx] += 1
                    
                    h5_files[subj]['matrix'][:] = current_matrix
                    h5_files[subj]['count'][:] = current_count
                else:
                    for i, idx in enumerate(local_image_indices):
                        for j, jdx in enumerate(local_image_indices):
                            transformation_matrices[subj][idx, jdx] += local_results['transformation_matrices'][subj][i, j]
                            count_matrices[subj][idx, jdx] += 1
            
            # store performance metrics
            initial_local_disparity.append(local_results['initial_disparity_mat'].mean())
            final_local_disparity.append(local_results['final_disparity_mat'].mean())
            initial_local_feature_isc.append(local_results['initial_feature_isc'].mean())
            final_local_feature_isc.append(local_results['final_feature_isc'].mean())
            initial_local_tp_isc.append(local_results['initial_tp_isc'].mean())
            final_local_tp_isc.append(local_results['final_tp_isc'].mean())
            
            # print progress
            print(f"Processed {(center_idx + 1)/total_centers*100:.2f}% searchlights")
        
        ### NORMALIZE TRANSFORMATION MATRICES ###
        if save_mem:
            for subj in range(n_subjects):
                matrix = h5_files[subj]['matrix'][:]
                if correct_transmat == "count":
                    count = h5_files[subj]['count'][:]
                    # avoid division by zero
                    count[count == 0] = 1
                    matrix /= count
                elif correct_transmat == "zscore":
                    matrix = zscore(matrix, axis=0)
                h5_files[subj]['matrix'][:] = matrix
        else:
            for subj in range(n_subjects):
                if correct_transmat == "count":
                    # avoid division by zero
                    count_matrices[subj][count_matrices[subj] == 0] = 1
                    transformation_matrices[subj] /= count_matrices[subj]
                elif correct_transmat == "zscore":
                    transformation_matrices[subj] = zscore(transformation_matrices[subj], axis=0)
        
        return {
            'transformation_matrices': transformation_matrices if not save_mem else None,
            'initial_local_disparity': initial_local_disparity,
            'final_local_disparity': final_local_disparity,
            'initial_local_feature_isc': initial_local_feature_isc,
            'final_local_feature_isc': final_local_feature_isc,
            'initial_local_tp_isc': initial_local_tp_isc,
            'final_local_tp_isc': final_local_tp_isc
        }
        
    finally:
        # ensure all files are closed even if an error occurs
        for h5_file in h5_files:
            h5_file.close()

#%%
