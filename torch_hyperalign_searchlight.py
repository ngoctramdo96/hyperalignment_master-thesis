import numpy as np
import torch
from torch_hyperalign_procrustes import *
from torch_hyperalign_image_reconstruction import voxel_tracking
from math import prod
import h5py
import os

def get_searchlight_indices(center, image_shape, radius=1):
    """
    Get indices of points in a cube centered around the given point
    
    Args:
        center (torch.Tensor): Coordinates of searchlight center (x,y,z)
        image_shape (tuple): Shape of the brain volume (x, y, z, timepoints)
        radius (int): Radius in voxel units (radius=1 means 1 step to all directions from the center, results in a 3x3x3 cube)

    Returns:
        torch.Tensor: Array of coordinates for valid points in the cube
    """
    # Define volume bounds from image shape as to exclude points outside the brain volume
    min_coords = torch.tensor([0, 0, 0], device=center.device)
    max_coords = torch.tensor([s-1 for s in image_shape[:-1]], device=center.device)
    
    # Generate ranges for each dimension
    x_range = torch.arange(center[0] - radius, center[0] + radius + 1, device=center.device)
    y_range = torch.arange(center[1] - radius, center[1] + radius + 1, device=center.device)
    z_range = torch.arange(center[2] - radius, center[2] + radius + 1, device=center.device)
    
    # Create meshgrid of all points using PyTorch
    x, y, z = torch.meshgrid(x_range, y_range, z_range, indexing="ij")
    
    # Stack coordinates into a single array
    all_points = torch.stack([x.ravel(), y.ravel(), z.ravel()], dim=1)
    
    # Create mask for points within bounds
    within_bounds = torch.all((all_points >= min_coords) & (all_points <= max_coords), dim=1)
    all_points = all_points[within_bounds]
    
    return all_points

def create_index_mapping(mask):
    """Precomputes a mapping of old indices to new indices based on the mask.
    
    Args:
        mask (torch.Tensor): Binary mask tensor (1 for kept elements, 0 for removed)
        
    Returns:
        torch.Tensor: Mapping tensor where mapping[old_idx] = new_idx,
                     with -1 representing masked-out indices
    """
    if len(mask.shape) != 1:
        mask = mask.flatten()
    
    # Initialize all indices to -1
    mapping = torch.full((len(mask),), -1, device=mask.device, dtype=torch.long)
    
    # Find indices where mask is 1
    kept_indices = torch.nonzero(mask).squeeze()
    
    # Assign new indices (0 to n-1) to kept positions
    mapping[kept_indices] = torch.arange(len(kept_indices), device=mask.device)
    
    return mapping

def searchlight_hyperalign(data_list, radius, stride, hyp_method, 
                         rem_nonbrain=False, brain_mask=None,
                         normalize_method="euclidean", ref_subject=None,
                         correct_transmat="zscore", output_dir=None):
    """
    Perform searchlight-based hyperalignment with PyTorch implementation.
    
    Args:
        data_list (list of torch.Tensor): List of fMRI data tensors of 4D (x,y,z,t)
        radius (float): Radius of searchlight sphere in voxel units
        stride (int): Stride of searchlight sphere in voxel units
        hyp_method (str): Hyperalignment method ("RHA" or "CHA")
        normalize_method (str): Normalization method ("euclidean", "zscore", or "none")
        ref_subject (int): The index of the reference subject, if None, align to common model
        correct_transmat (str): How to normalize the transformation matrices 
                              ("zscore", "count", or "none")
        output_dir (str): Directory to save results
        device (str): PyTorch device to use ('cuda' or 'cpu')
    """
    
    # Ensure all data is on the correct device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    data_list = [data.to(device) if isinstance(data, torch.Tensor) else torch.from_numpy(data).to(device) 
                 for data in data_list]
    
    if rem_nonbrain and brain_mask is not None:
        brain_mask = brain_mask.to(device) if isinstance(brain_mask, torch.Tensor) else torch.from_numpy(brain_mask).to(device)
        
    ### CALCULATE NUMBER OF VOXELS, SUBJECTS AND IMAGE SHAPE ###
    n_subjects = len(data_list)
    image_shape = data_list[0].shape
    
    if rem_nonbrain:
        n_voxels = int(torch.sum(brain_mask))
    else:
        n_voxels = prod(data_list[0].shape[:-1])
        
    ### SET UP TRANSFORMATION MATRICES STORAGE ###
    h5_files = []
    
    # Create separate files for each subject
    for subj in range(n_subjects):
        subj_str = f"{subj+1:02d}"
        ref_str = f"{ref_subject+1:02d}" if ref_subject is not None else "commonmodel"
        trans_mat_file = os.path.join(output_dir, f'transmat_subj{subj_str}_{hyp_method}_refsubj{ref_str}.h5')
        
        h5_file = h5py.File(trans_mat_file, 'w')
        h5_file.create_dataset('matrix', (n_voxels, n_voxels), dtype='float32')
        h5_file['matrix'][:] = np.zeros((n_voxels, n_voxels))
        h5_files.append(h5_file)
    
    ### SET UP PERFORMANCE METRICS STORAGE ###
    initial_local_disparity = []
    final_local_disparity = []
    initial_local_feature_isc = []
    final_local_feature_isc = []
    initial_local_tp_isc = []
    final_local_tp_isc = []
    
    ### SEARCHLIGHT ALIGNMENT ###
    x = torch.arange(image_shape[0], device=device)
    y = torch.arange(image_shape[1], device=device)
    z = torch.arange(image_shape[2], device=device)
    
    # Create meshgrid using PyTorch
    X, Y, Z = torch.meshgrid(x, y, z, indexing="ij")
    centers = torch.stack([X.ravel(), Y.ravel(), Z.ravel()], dim=1)[::stride]
    total_centers = len(centers)
    print("Number of centers: ", total_centers)
            
    for center_idx, center in enumerate(centers):
        # Get neighboring voxels
        local_image_coords = get_searchlight_indices(center, image_shape, radius)
        print(local_image_coords)
        
        if rem_nonbrain:
            valid_coords = brain_mask[local_image_coords[:, 0], local_image_coords[:, 1], local_image_coords[:, 2]] == 1
            print(valid_coords)
            local_image_coords = local_image_coords[valid_coords]
            if len(local_image_coords) <= 1:
                continue
            
        # Extract local data
        print(local_image_coords)
        coords = local_image_coords.T
        print(coords)
        local_image_data = []
        
        for subj_data in data_list:
            subj_local_image = subj_data[coords[0], coords[1], coords[2], :].T
            local_image_data.append(subj_local_image)
        
        # Perform local hyperalignment
        local_results = procrustes_hyperalign(
            local_image_data,
            hyp_method=hyp_method,
            normalize_method=normalize_method,
            ref_subject=ref_subject,
            device=device,
            return_perfmetrics=True
        )
        
        # Get indices for transformation matrices
        transmat_indices = [voxel_tracking(tuple(coord), image_shape, "coord_to_index") 
                                       for coord in local_image_coords]
        
        if rem_nonbrain:
            index_mapping = create_index_mapping(brain_mask)
            transmat_indices = index_mapping[transmat_indices]
            
        # Update transformation matrices
        for subj in range(n_subjects):
            # Load current matrix from HDF5 to GPU
            current_matrix = torch.from_numpy(h5_files[subj]['matrix'][:]).to(device)
            
            for i, idx in enumerate(transmat_indices):
                for j, jdx in enumerate(transmat_indices):
                    current_matrix[idx, jdx] += local_results['transformation_matrices'][subj][i, j]
            
            # Save back to HDF5 file
            h5_files[subj]['matrix'][:] = current_matrix.cpu().numpy()

        # Store performance metrics (already tensors from procrustes_hyperalign)
        initial_local_disparity.append(local_results['initial_disparity_mat'].mean().item())
        final_local_disparity.append(local_results['final_disparity_mat'].mean().item())
        initial_local_feature_isc.append(local_results['initial_feature_isc'].mean().item())
        final_local_feature_isc.append(local_results['final_feature_isc'].mean().item())
        initial_local_tp_isc.append(local_results['initial_tp_isc'].mean().item())
        final_local_tp_isc.append(local_results['final_tp_isc'].mean().item())
        
        print(f"Processed {(center_idx + 1)/total_centers*100:.2f}% searchlights")
    
    ### NORMALIZE TRANSFORMATION MATRICES ###
    if correct_transmat == "zscore":
        for subj in range(n_subjects):
        # Load matrix to GPU for normalization
         matrix = torch.from_numpy(h5_files[subj]['matrix'][:]).to(device)
         matrix_norm = zscore(matrix, dim=0)
         h5_files[subj]['matrix'][:] = matrix_norm.cpu().numpy()


    ### SAVE PERFORMANCE METRICS ###
    metrics_file_path = os.path.join(output_dir, f'performance_metrics_{hyp_method}.h5')
    with h5py.File(metrics_file_path, 'w') as f:
        f.create_dataset('initial_local_disparity', data=initial_local_disparity)
        f.create_dataset('final_local_disparity', data=final_local_disparity)
        f.create_dataset('initial_local_feature_isc', data=initial_local_feature_isc)
        f.create_dataset('final_local_feature_isc', data=final_local_feature_isc)
        f.create_dataset('initial_local_tp_isc', data=initial_local_tp_isc)
        f.create_dataset('final_local_tp_isc', data=final_local_tp_isc)

def hyperalign_whole_brain(data_list, transmat_list, brain_mask=None, hyp_method="RHA", searchlight=True):
    """
    Apply hyperalignment to whole brain data using PyTorch.
    
    Args:
        data_list (list of torch.Tensor): List of fMRI data tensors
        transmat_list (list of torch.Tensor): List of transformation matrices
        brain_mask (torch.Tensor, optional): Brain mask tensor
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Ensure all inputs are on the correct device
    data_list = [data.to(device) if isinstance(data, torch.Tensor) else torch.from_numpy(data).to(device) 
                 for data in data_list]
    transmat_list = [transmat.to(device) if isinstance(transmat, torch.Tensor) else torch.from_numpy(transmat).to(device) 
                    for transmat in transmat_list]
    if brain_mask is not None:
        brain_mask = brain_mask.to(device) if isinstance(brain_mask, torch.Tensor) else torch.from_numpy(brain_mask).to(device)
    
    normalized_data = []
    aligned_data = []
    
    for i, img in enumerate(data_list):
        data_mat = create_data_matrix(img, brain_mask)
        
        if hyp_method == "CHA":
            data_mat = create_conn_mat(data_mat)
        elif hyp_method == "RHA":
            data_mat = data_mat
    
        normalized = euclidean_normalize(data_mat)
        normalized_data.append(normalized)
        
        aligned = torch.mulmat(normalized, transmat_list[i])
        aligned_data.append(aligned)
    
    # Calculate common model on GPU
    if searchlight:
        common_model = torch.stack(aligned_data).mean(dim=0)
    else:
        common_model = "Please turn to the result of hyperalignment proscrustes for the common model."
    
    return normalized_data, aligned_data, common_model