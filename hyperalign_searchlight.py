#%%
import numpy as np
from hyperalign_procrustes import *
from hyperalign_image_reconstruction import voxel_tracking
from math import prod
import h5py
import os
import multiprocessing as mp
from functools import partial
    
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
    max_coords = np.array([s-1 for s in image_shape[:-1]])
    
    # Generate ranges for each dimension
    x_range = np.arange(center[0] - radius, center[0] + radius + 1)
    y_range = np.arange(center[1] - radius, center[1] + radius + 1)
    z_range = np.arange(center[2] - radius, center[2] + radius + 1)
    
    # Create meshgrid of all points
    x, y, z = np.meshgrid(x_range, y_range, z_range, indexing="ij")
    
    # Stack coordinates into a single array
    all_points = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    
    # Create mask for points within bounds
    within_bounds = np.all((all_points >= min_coords) & (all_points <= max_coords), axis=1)
    all_points = all_points[within_bounds]
    
    return all_points.astype(int)

def create_index_mapping(mask):
    """Precomputes a mapping of old indices to new indices based on the mask."""
    if len(mask.shape) != 1:
        mask = mask.flatten()
        
    index_mapping = {}
    new_index = 0  # Tracks new index positions
    
    for old_index, flag in enumerate(mask):
        if flag == 1:  # If the element is kept
            index_mapping[old_index] = new_index
            new_index += 1
        else:
            index_mapping[old_index] = None 
    return index_mapping

def map_indices(old_indices, index_mapping):
    """Returns the new index for a given old index, or None if removed."""
    return [index_mapping[old_idx] for old_idx in old_indices]


# # Example usage:
# mask = [0, 1, 1, 0, 0, 1, 0, 1]  # 0 = Keep, 1 = Remove

# # Precompute the index mapping
# index_mapping = create_index_mapping(mask)

# # List of old indices to map
# old_indices = [0, 1, 3, 5, 6, 7]

# # Get only valid new indices
# new_indices = map_indices(old_indices, index_mapping)

# print("Old Indices:", old_indices)
# print("Mapped New Indices:", new_indices)

def process_searchlight_center(center, data_list, image_shape, radius, brain_mask, hyp_method, ref_subject):
    """Process a single searchlight center and return results."""
    # get neighboring voxels
    local_image_coords = get_searchlight_indices(center, image_shape, radius)
    # keep only brain coordinates
    local_image_coords = [coord for coord in local_image_coords if brain_mask[tuple(coord)] == 1]  
    if not local_image_coords or len(local_image_coords) < 50:  # skip if not enough voxels
        return None
            
    # extract local data
    local_image_data = []
    coords = np.array(local_image_coords).T  # Convert to array and transpose
    for subj_data in data_list:
        subj_local_image = subj_data[coords[0], coords[1], coords[2], :].T
        local_image_data.append(subj_local_image)

    # perform local hyperalignment
    local_results = procrustes_hyperalign(
        local_image_data,
        hyp_method=hyp_method,
        ref_subject=ref_subject
    )
    
    # get indices for transformation matrices
    transmat_indices = [voxel_tracking(tuple(coord), image_shape, "coord_to_index") 
                                for coord in local_image_coords] #before masking 
    index_mapping = create_index_mapping(brain_mask)  # Map before and after masking
    transmat_indices = map_indices(transmat_indices, index_mapping)  # Apply mapping
    
    # Prepare results
    result = {
        'transmat_indices': transmat_indices,
        'local_results': local_results,
        'center': center
    }
    
    return result

def searchlight_hyperalign(data_list, radius, stride, hyp_method, brain_mask, 
                           ref_subject=None, correct_transmat="zscore", output_dir=None):
    """
    Perform searchlight-based hyperalignment with improved memory management.
    
    Args:
        data_list (list of np.ndarray): List of fMRI data matrices of 4D (x,y,z,t)
        radius (float): Radius of searchlight sphere in voxel units
        stride (int): Stride of searchlight sphere in voxel units
        hyp_method (str): Hyperalignment method ("RHA" or "CHA")
        ref_subject (int): The index of the reference subject, if None, align to common model, index starts from 0
        correct_transmat (str): How to normalize the transformation matrices 
                              ("zscore", "count", or "none")
        output_dir (str): Directory to save results when using save_mem=True
        save_mem (bool): Whether to save matrices to disk to save memory
    Returns:
        dict: Results containing performance metrics for each searchlight
    """
    
    data_list = [data.astype(np.float32) for data in data_list]
    
    ### CALCULATE NUMBER OF VOXELS, SUBJECTS AND IMAGE SHAPE ###
    n_subjects = len(data_list)
    image_shape = data_list[0].shape
    n_voxels = int(np.sum(brain_mask))
        
    ### SET UP TRANSFORMATION MATRICES STORAGE ###
    transformation_matrices = [np.eye(n_voxels) for _ in range(n_subjects)]
    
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
    centers = np.column_stack((x.ravel(), y.ravel(), z.ravel()))[::stride]
    total_centers = len(centers)
    print("Number of centers: ", total_centers)
    
    # Create a partial function with fixed arguments
    process_func = partial(process_searchlight_center,
                         data_list=data_list,
                         image_shape=image_shape,
                         radius=radius,
                         brain_mask=brain_mask,
                         hyp_method=hyp_method,
                         ref_subject=ref_subject)
    
    # Get number of available CPU cores
    num_cores = mp.cpu_count() - 2
    print(f"Using {num_cores} CPU cores for parallel processing")
    
    # Create a pool of workers
    with mp.Pool(processes=num_cores) as pool:
        # Process centers in parallel
        results = list(pool.imap(process_func, centers))
    
    # Process results
    for result in results:
        if result is None:
            continue
            
        transmat_indices = result['transmat_indices']
        local_results = result['local_results']
        
        # Update transformation matrices
        for subj in range(n_subjects):
            for i, idx in enumerate(transmat_indices):
                for j, jdx in enumerate(transmat_indices):
                    transformation_matrices[subj][idx, jdx] += local_results['transformation_matrices'][subj][i, j]

        # Store performance metrics
        mask = ~np.eye(local_results['initial_disparity_mat'].shape[0], dtype=bool)
        initial_local_disparity.append(local_results['initial_disparity_mat'].mean())
        final_local_disparity.append(local_results['final_disparity_mat'].mean())

        mask = ~np.eye(local_results['initial_feature_isc'].shape[0], dtype=bool)
        initial_local_feature_isc.append(local_results['initial_feature_isc'][mask].mean())
        final_local_feature_isc.append(local_results['final_feature_isc'][mask].mean())

        mask = ~np.eye(local_results['initial_tp_isc'].shape[0], dtype=bool)
        initial_local_tp_isc.append(local_results['initial_tp_isc'][mask].mean())
        final_local_tp_isc.append(local_results['final_tp_isc'][mask].mean())
    
    ### NORMALIZE TRANSFORMATION MATRICES ###
    if correct_transmat == "zscore":
        for subj in range(n_subjects):
            transformation_matrices[subj] = zscore(transformation_matrices[subj], axis=0)

    ### SAVE PERFORMANCE METRICS ###
    metrics_file_path = os.path.join(output_dir, f'performance_metrics_{hyp_method}.h5')
    with h5py.File(metrics_file_path, 'w') as f:
        f.create_dataset('initial_local_disparity', data=initial_local_disparity)
        f.create_dataset('final_local_disparity', data=final_local_disparity)
        f.create_dataset('initial_local_feature_isc', data=initial_local_feature_isc)
        f.create_dataset('final_local_feature_isc', data=final_local_feature_isc)
        f.create_dataset('initial_local_tp_isc', data=initial_local_tp_isc)
        f.create_dataset('final_local_tp_isc', data=final_local_tp_isc)
    
    ### SAVE TRANSFORMATION MATRICES ###
    for subj in range(n_subjects):
        subj_str = subj+1
        refsubj_str = ref_subject+1
        subj_file_path = os.path.join(output_dir, f'transmat_subj{subj_str:02d}_{hyp_method}_refsubj{refsubj_str:02d}.h5')
        with h5py.File(subj_file_path, 'w') as f:
            f.create_dataset(f'transmat', data=transformation_matrices[subj])

#%%
def hyperalign_whole_brain(data_list, transmat_list, brain_mask, hyp_method="RHA", searchlight=True):
    
    normalized_data = []
    aligned_data = []
    
    for i, img in enumerate(data_list):
        data_mat = create_data_matrix(img, brain_mask)
        normalized = zscore(data_mat, axis=0)
        
        if hyp_method == "CHA":
            normalized = create_conn_mat(normalized)
            normalized = zscore(normalized)
            
        normalized_data.append(normalized)
        
        aligned = normalized @ transmat_list[i]
        aligned = zscore(aligned, axis=0)
        aligned_data.append(aligned)
    
    if searchlight:  
        common_model = np.mean(aligned_data, axis=0)
    else:
        common_model = "Please turn to the result of hyperalignment proscrustes for the common model."
    
    return normalized_data, aligned_data, common_model