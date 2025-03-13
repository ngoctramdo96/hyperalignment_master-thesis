#%%
import numpy as np
from hyperalign_procrustes import procrustes_hyperalign, create_data_matrix, zscore
from math import prod
import h5py
import os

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
    
    
def get_searchlight_indices(center, image_shape, radius=1):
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
    # Define volume bounds from image shape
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
    
    # If bounds are provided, filter points to only include those within bounds
    if min_coords is not None and max_coords is not None:
        # Create mask for points within bounds
        within_bounds = np.all((all_points >= min_coords) & (all_points <= max_coords), axis=1)
        all_points = all_points[within_bounds]
    
    return all_points.astype(int)


def searchlight_hyperalign(data_list, image_shape, radius, stride, hyp_method, iterations=3, 
                               normalize_method="euclidean", ref_subject=None,
                               correct_transmat="z-score", output_dir=None, save_mem=False):
    """
    Perform searchlight-based hyperalignment.
    
    Args:
        data_list (list): List of subject data arrays, each of shape (timepoints, voxels) or Nifti1Image
        image_shape (tuple): Shape of the brain volume (x, y, z, timepoints)
        radius (float): Radius of searchlight sphere in voxel units
        hyp_method (str): Hyperalignment method ("RHA" or "CHA")
        iterations (int): Number of iterations for alignment
        normalize_method (str): Normalization method ("euclidean", "zscore", or "none")
        ref_subject (int): The index of the reference subject, if None, align to common model, index starts from 0
        correct_transmat (str): Whether to correct the transformation matrices ("z-score" or "none" or 'average_overlap_weights - not implemented yet) 
    Returns:
        dict: Results containing performance metrics for each searchlight
    """
    
    # Get all searchlight centers and their corresponding voxel indices
    n_subjects = len(data_list)
    
    if save_mem==False:
        # Initialize transformation matrices for each subject (identity matrix)
        if str(type(data_list[0]).__name__) == "Nifti1Image":
            n_voxels = prod(data_list[0].shape[:-1])
            transformation_matrices = [np.eye(n_voxels) for _ in range(n_subjects)]
        elif str(type(data_list[0]).__name__) == "ndarray":
            n_voxels = data_list[0].shape[1]
            transformation_matrices = [np.eye(n_voxels) for _ in range(n_subjects)]
    else:
        trans_mat_file = os.path.join(output_dir, f'trans_matrices_{hyp_method}_{normalize_method}_{ref_subject if ref_subject is not None else "commonmodel"}.h5')
        if str(type(data_list[0]).__name__) == "Nifti1Image":
            n_voxels = prod(data_list[0].shape[:-1])
            with h5py.File(trans_mat_file, 'w') as f:
                for subj in range(n_subjects):
                    f.create_dataset(f'{subj}/matrix', (n_voxels, n_voxels), dtype='float32')
                    
        elif str(type(data_list[0]).__name__) == "ndarray":
            n_voxels = data_list[0].shape[1]
            with h5py.File(trans_mat_file, 'w') as f:
                for subj in range(n_subjects):
                    f.create_dataset(f'{subj}/matrix', (n_voxels, n_voxels), dtype='float32')
    
    
    # Process each searchlight
    initial_local_disparity = []
    final_local_disparity = []
    initial_local_isc = []
    final_local_isc = []
    
    # Generate all centers
    x, y, z = np.meshgrid(np.arange(image_shape[0]), 
                         np.arange(image_shape[1]),
                         np.arange(image_shape[2]))
    all_coords = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    
    # Local hyperalignment for each searchlight
    centers = all_coords[::stride]
    total_centers = len(centers)
    num_processed_center = 0

    print(f"Total number of searchlights: {total_centers}")
    
    for center in centers:
        print(f"Processing center: {center}")
        # Find neighboring voxels in the searchlight
        local_image_coords = get_searchlight_indices(center, image_shape[:-1], radius)
        local_image_indices = []
        for coord in local_image_coords:
            coord_tuple = tuple(coord)
            local_image_indices.append(voxel_tracking(coord_tuple, image_shape, "coord_to_index"))
            
        print(f"Number of voxels in the searchlight: {len(local_image_indices)}")
        
        # Extract data for current searchlight
        if str(type(data_list[0]).__name__) == "Nifti1Image":
            # local images of all subjects
            local_image_data = []
            
            for subj_image in data_list:
                # extract data of all neighboring voxels in the searchlight
                subj_voxel_data = []
                for coord in local_image_coords:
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
                local_image_data.append(subj_data[:, local_image_indices])
        
        print(f'Performing hyperalignment on searchlight data for center: {center}')
        # Perform hyperalignment on searchlight data
        local_results = procrustes_hyperalign(
            local_image_data,
            hyp_method=hyp_method,
            iterations=iterations,
            normalize_method=normalize_method,
            ref_subject=ref_subject
        )
        local_trans_mat = local_results['transformation_matrices']
        
        # Calculate whole brain transformation matrices for each subject
        for subj in range(n_subjects):
            # Update only the rows and columns corresponding to this searchlight
            for i, idx in enumerate(local_image_indices):
                for j, jdx in enumerate(local_image_indices):
                    if save_mem==False:
                        transformation_matrices[subj][idx, jdx] += local_trans_mat[subj][i, j]
                    else:
                        with h5py.File(trans_mat_file, 'r+') as f:
                            f[f'{subj}/matrix'][idx, jdx] += local_trans_mat[subj][i, j]
        
        # # z-score each column to prevent scaling effects:
        if save_mem==False:
            if correct_transmat == "z-score":
                for subj in range(n_subjects):
                    transformation_matrices[subj] = zscore(transformation_matrices[subj], axis=0)
            # elif correct_transmat == "average_overlap_weights":
            #     for subj in range(n_subjects):
            #         transformation_matrices[subj] = average_overlap_weights(transformation_matrices[subj])
                
        else:
            if correct_transmat == "z-score":
                with h5py.File(trans_mat_file, 'r+') as f:
                    for subj in range(n_subjects):
                        subj_data = f[f'{subj}/matrix']
                        subj_data[...] = zscore(subj_data, axis=0)
           
                    
        # Calculate performance metrics        
        initial_local_disparity.append(local_results['initial_disparity_mat'].mean())
        final_local_disparity.append(local_results['final_disparity_mat'].mean())
        initial_local_isc.append(local_results['initial_isc_mat'].mean())
        final_local_isc.append(local_results['final_isc_mat'].mean())
                    
        # Update the number of processed searchlights
        num_processed_center += 1
        print(f"Processed {num_processed_center/total_centers*100:.2f}% searchlights")

    if save_mem==False:
        return {
            'transformation_matrices':transformation_matrices,
            'initial_local_disparity': initial_local_disparity,
            'final_local_disparity': final_local_disparity,
            'initial_local_isc': initial_local_isc,
            'final_local_isc': final_local_isc
        }
    else:
        return {
            'initial_local_disparity': initial_local_disparity,
            'final_local_disparity': final_local_disparity,
            'initial_local_isc': initial_local_isc,
            'final_local_isc': final_local_isc
        }

#%%
