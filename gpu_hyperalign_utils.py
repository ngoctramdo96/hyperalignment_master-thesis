#%%
import cupy as cp
import numpy as np
import matplotlib.pyplot as plt

#%%
def reshape_data(data_batch):
    batch_size, x, y, z, t = data_batch.shape
    
    # Collapse spatial dims into voxels
    data_reshaped = data_batch.reshape(batch_size, -1, t)
    
    # Transpose last two dims (timepoints, voxels)
    data_reshaped = data_reshaped.transpose(0, 2, 1)
    
    return data_reshaped

# ##### TEST #####
# data1_cpu_4D = np.random.rand(41, 48, 39, 300)
# data2_cpu_4D = np.random.rand(41, 48, 39, 300)
# data3_cpu_4D = np.random.rand(41, 48, 39, 300)


# data1_gpu_4D = cp.array(data1_cpu_4D)
# data2_gpu_4D = cp.array(data2_cpu_4D)
# data3_gpu_4D = cp.array(data3_cpu_4D)

# all_data_gpu_4D = cp.stack([data1_gpu_4D, data2_gpu_4D])

# reshaped_data_gpu = reshape_data(all_data_gpu_4D)

# from hyperalign_utils import reshape_data
# reshaped_data_cpu = reshape_data([data1_cpu_4D, data2_cpu_4D])

# for i in range(len(reshaped_data_cpu)):
#     assert np.allclose(reshaped_data_cpu[i], cp.asnumpy(reshaped_data_gpu[i])), "GPU and CPU reshaped data have different results"

# for i in range(len(reshaped_data_cpu)):
#     print(reshaped_data_cpu[i].shape)
#     print(reshaped_data_gpu[i].shape)

# print(reshaped_data_cpu[0])
# print(reshaped_data_gpu[0])

#%%
def calculate_matrix_correlation(data1, data2, mode):
    axis = 0 if mode == "column" else 1
    
    data1_mean = cp.mean(data1, axis=axis, keepdims=True)
    data2_mean = cp.mean(data2, axis=axis, keepdims=True)

    data1_demeaned = data1 - data1_mean
    data2_demeaned = data2 - data2_mean

    numerator = cp.sum(data1_demeaned * data2_demeaned, axis=axis)
    denominator = cp.sqrt(cp.sum(data1_demeaned ** 2, axis=axis) * cp.sum(data2_demeaned ** 2, axis=axis))

    correlations = numerator / denominator
    correlations = cp.nan_to_num(correlations, nan=0.0)

    return correlations

# ##### TEST #####
# corr_col_gpu = calculate_matrix_correlation(reshaped_data_gpu[0], reshaped_data_gpu[1], mode="column")
# print("Column correlation:", corr_col_gpu)
# corr_row_gpu = calculate_matrix_correlation(reshaped_data_gpu[0], reshaped_data_gpu[1], mode="row")
# print("Row correlation:", corr_row_gpu)

# from hyperalign_utils import calculate_matrix_correlation

# corr_col_cpu = calculate_matrix_correlation(reshaped_data_cpu[0], reshaped_data_cpu[1], mode="column")
# print("Column correlation:", corr_col_cpu)
# corr_row_cpu = calculate_matrix_correlation(reshaped_data_cpu[0], reshaped_data_cpu[1], mode="row")
# print("Row correlation:", corr_row_cpu)

# assert np.allclose(corr_row_cpu, cp.asnumpy(corr_row_gpu)), "GPU and CPU reshaped data have different results"
# assert np.allclose(corr_col_cpu, cp.asnumpy(corr_col_gpu)), "GPU and CPU reshaped data have different results"


#%%
def brain_masking(data_batch, brain_mask):
    """
    Apply a brain mask to 2D fMRI data to exclude non-brain voxels.

    Parameters
    ----------
    data_list : list of cparray
    brain_mask : cparray
        A 3D or 1D array where non-zero values indicate brain voxels.
        If 3D, it is flattened to 1D.
    """

    # Convert brain_mask to 1D boolean array
    brain_mask = cp.asarray(brain_mask)
    if brain_mask.ndim == 3:
        brain_mask = brain_mask.flatten().astype(bool)
    elif brain_mask.ndim != 1:
        raise ValueError("brain_mask must be a 3D or 1D array")
    
    masked_data = data_batch[:, :, brain_mask]

    return masked_data


# ##### TEST #####
# from nilearn import datasets
# resolution = 5 
# mni_brain_mask = cp.array(datasets.load_mni152_brain_mask(resolution=5).get_fdata())
# masked_gpu_data = brain_masking(reshaped_data_gpu, brain_mask=mni_brain_mask)

# from hyperalign_utils import brain_masking
# masked_cpu_data = brain_masking(reshaped_data_cpu, brain_mask=cp.asnumpy(mni_brain_mask))

# assert np.allclose(masked_cpu_data, cp.asnumpy(masked_gpu_data)), "GPU and CPU have different results"

# for i in range(len(masked_cpu_data)):
#     assert np.all(masked_gpu_data[i].get() == masked_cpu_data[i]) , "GPU and CPU have different results"
#     diff = masked_gpu_data[i].get() - masked_cpu_data[i]
#     print(np.unique(diff))

#%%
def normalize(data_batch, method='zscore', within='columns'):
    """
    Normalize each 2D data matrix in data_batch using the specified method.

    Parameters
    ----------
    data_batch : cp.ndarray
        3D array of shape (batch_size, dim1, dim2)
    method : str, optional
        Normalization method:
        - 'zscore': divide by std after centering (default).
        - 'euclidean': divide by Euclidean norm after centering.
        - 'fisher_z': Fisher z-transform for correlation coefficients.
    along : str, optional
        Direction of normalization: 'rows' or 'columns' (default: 'columns')

    Returns
    -------
    normalized_data_batch : cp.ndarray
        Normalized data with the same shape as input.
    """
    valid_methods = {"euclidean", "zscore", "fisher_z"}
    if method not in valid_methods:
        raise ValueError(f"method must be one of {valid_methods}")

    if within == 'columns':
        axis = 1
    elif within == 'rows':
        axis = 2
    else:
        raise ValueError("along must be 'rows' or 'columns'")

    # For fisher_z, no centering or scaling needed
    if method == "fisher_z":
        if not cp.all((data_batch > -1) & (data_batch < 1)):
            raise ValueError("fisher_z method requires data values strictly between -1 and +1")
        normalized_data_batch = cp.arctanh(data_batch)
        return normalized_data_batch

    # Center the data along the specified axis
    data_centered = data_batch - cp.mean(data_batch, axis=axis, keepdims=True)
    print(data_batch.shape)
    print(data_centered.shape)
    print(cp.mean(data_batch, axis=axis, keepdims=True).shape)


    # Compute normalization factor
    if method == 'euclidean':
        data_norm = cp.linalg.norm(data_centered, axis=axis, keepdims=True)
        data_norm = cp.where(data_norm == 0, 1e-10, data_norm)  # avoid division by zero
        normalized_data_batch = data_centered / data_norm

    elif method == "zscore":
        data_std = cp.std(data_centered, axis=axis, keepdims=True)
        data_std = cp.where(data_std == 0, 1e-10, data_std)
        normalized_data_batch = data_centered / data_std

    return normalized_data_batch

##### TEST ####

# data_gpu = cp.array([[[5000,3,4,1],
#                       [2,3,1,7]],
#                       [[2,3,4,1],
#                       [2,3,1,7]]])

# data_cpu = data_gpu.get()

# test_mode = "euclidean"
# within = "columns"
# normalized_data_gpu = normalize(data_gpu, method=test_mode, within=within)


# from hyperalign_utils import normalize
# if within == "columns":
#     axis = 0
# else:
#     axis = 1

# normalized_data_cpu = normalize(data_cpu, method=test_mode, axis=axis)
# normalized_data_cpu = np.stack(normalized_data_cpu)

# assert np.allclose(normalized_data_cpu, cp.asnumpy(normalized_data_gpu)), "GPU and CPU have different results"

# for i in range(len(normalized_data_cpu)):
#     diff = normalized_data_gpu[i].get() - normalized_data_cpu[i]
#     print(diff.mean(), diff.max())

#%%
def calculate_connectivity_matrix(data_batch, target_batch=None):
    """
    Calculate correlation matrices for each dataset in data_batch.

    Parameters
    ----------
    data_batch : cp.ndarray
        3D CuPy array of shape (batch_size, timepoints, voxels).
    target_batch : cp.ndarray, optional
        3D CuPy array of shape (batch_size, timepoints, num_targets).
        If None, computes voxel-to-voxel correlations.

    Returns
    -------
    conn_mats : cp.ndarray
        3D CuPy array of connectivity matrices per batch.
        Shape:
        - (batch_size, voxels, voxels) if target_batch is None
        - (batch_size, num_targets, voxels) otherwise
    """
    batch_size = data_batch.shape[0]

    if target_batch is None:
        num_voxels = data_batch.shape[2]
        conn_mats = cp.empty((batch_size, num_voxels, num_voxels), dtype=cp.float32)

        for i in range(batch_size):
            data = data_batch[i]
            corr = cp.corrcoef(data, rowvar=False)
            corr = cp.nan_to_num(corr, nan=0.0)
            cp.fill_diagonal(corr, 1.0)
            conn_mats[i] = corr

    else:
        num_targets = target_batch.shape[2]
        num_voxels = data_batch.shape[2]
        conn_mats = cp.empty((batch_size, num_targets, num_voxels), dtype=cp.float32)

        for i in range(batch_size):
            data = data_batch[i]
            targets = target_batch[i]
            # combined = cp.concatenate([targets, data], axis=1)
            corr = cp.corrcoef(targets, data, rowvar=False)[:num_targets, num_targets:]
            corr = cp.nan_to_num(corr, nan=0.0)
            conn_mats[i] = corr

    return conn_mats

##### TEST #####
# target1 = cp.random.rand(300, 69)
# target2 = cp.random.rand(300, 69)

# # target_batch = None
# target_batch = cp.stack([target1, target2])

# # target_list = None
# connmat_gpu = calculate_connectivity_matrix(normalized_data_gpu, target_batch)

# from hyperalign_utils import calculate_connectivity_matrix
# # target_list = None
# target_list = [target1, target2]
# connmat_cpu = calculate_connectivity_matrix(normalized_data_cpu, target_list=target_list)

# for i in range(len(connmat_cpu)):
#     assert np.allclose(connmat_cpu[i], cp.asnumpy(connmat_gpu[i])), "GPU and CPU have different results"
#     diff = cp.asarray(connmat_gpu[i]) - connmat_cpu[i]
#     print(diff.mean(), diff.max())

#%%
import tensorly as tl
tl.set_backend('cupy')

def calculate_transmat(data, reference, svd_mode, n_components=20, 
                       variance_threshold=None, max_components=100):
    """
    Compute the orthogonal Procrustes transformation matrix with optional variance-based component selection.

    Parameters
    ----------
    data : cp.ndarray
        2D CuPy array of shape (timepoints, voxels) to be transformed.
    reference : cp.ndarray
        2D CuPy array of shape (timepoints, voxels) as the reference matrix.
    svd_mode : str
        'truncated' or 'full'
    n_components : int
        Number of components to use.
    variance_threshold : float or None
        Desired explained variance ratio (0 < threshold <= 1). If set, overrides n_components.
    max_components : int
        Maximum components to compute for variance-based selection.
    """
    X = data.T @ reference

    if svd_mode == "full":
        # Full SVD with CuPy
        U, S, Vt = cp.linalg.svd(X, full_matrices=False)
    
    elif svd_mode == "truncated":
        # Use TruncatedSVD from cuML
        if variance_threshold is not None:
            # First fit with max_components to estimate explained variance
            _, S_temp, _ = tl.tenalg.svd_interface(X, method="truncated_svd", 
                                                   n_eigenvecs=max_components,
                                                   n_iter_mask_imputation=5)
            explained_variance_ratio = (S_temp ** 2) / cp.sum(S_temp ** 2)
            cumulative_variance = cp.cumsum(explained_variance_ratio)
            n_components = cp.searchsorted(cumulative_variance, variance_threshold) + 1
                        
            if n_components > len(cumulative_variance):
                n_components = len(cumulative_variance)
                variance_captured = cumulative_variance[-1].item()
            else:
                variance_captured = cumulative_variance[n_components-1].item()
            
            print('Final number of components used for SVD:', n_components,
                  'explains {:.4f} of variance.'.format(variance_captured))
        
        # Refit with final n_components
        U, _, Vt = tl.tenalg.svd_interface(X, method="truncated_svd", 
                                    n_eigenvecs=n_components,
                                    n_iter_mask_imputation=5)

    return U @ Vt

##### TEST #####
# svd_mode = "full"
# n_components = 4
# variance_threshold = 0.9
# select_vox = 100

# transmat_gpu = calculate_transmat(
#     normalized_data_gpu[0][:, :select_vox],
#     normalized_data_gpu[1][:, :select_vox],
#     svd_mode=svd_mode,
#     n_components=n_components,
#     variance_threshold=cp.array(variance_threshold)
# )

# from hyperalign_utils import calculate_transmat
# transmat_cpu = calculate_transmat(
#     cp.asnumpy(normalized_data_gpu[0][:, :select_vox]),
#     cp.asnumpy(normalized_data_gpu[1][:, :select_vox]),
#     svd_mode=svd_mode,
#     n_components=n_components,
#     variance_threshold=variance_threshold
# )

# diff = transmat_gpu.flatten().get() - transmat_cpu.flatten()
# print(diff.min())
# print(diff.max())
# assert np.allclose(transmat_cpu, cp.asnumpy(transmat_gpu)), "GPU and CPU have different results"

# import matplotlib.pyplot as plt 
# plt.imshow(transmat_gpu.get()-transmat_cpu)
# plt.colorbar()
# plt.show()

# gpu_aligned = normalized_data_gpu[0][:, :select_vox] @ transmat_gpu
# cpu_aligned = normalized_data_gpu[0][:, :select_vox].get() @ transmat_cpu
# diff = gpu_aligned.get() - cpu_aligned 
# plt.imshow(gpu_aligned.get() - cpu_aligned)
# plt.colorbar()
# plt.show()

# plt.plot(diff.flatten())
# plt.show()

#%%
def calculate_isc(data_batch, isc_type="row", ref_subject="common", fisher_z=False):
    """
    Compute ISC on GPU using CuPy.

    Parameters:
    - data_batch: CuPy array of shape (n_subjects, n_timepoints, n_voxels)
    - isc_type: 'row' or 'column'
    - ref_subject: 'common' for leave-one-out mean or integer index for fixed reference
    - fisher_z: whether to apply Fisher z-transform

    Returns:
    - isc: CuPy array of ISC values
    """
    valid_types = {"column", "row"}
    if isc_type not in valid_types:
        raise ValueError(f"isc_type must be one of {valid_types}")

    n_subjects = data_batch.shape[0]

    if isinstance(ref_subject, str) and ref_subject == "common":
        isc = cp.empty(n_subjects, dtype=cp.float32)
        for i in range(n_subjects):
            others_idx = cp.arange(n_subjects) != i
            others = data_batch[others_idx]  # shape (n_subjects-1, n_timepoints, n_voxels)

            if others.shape[0] == 1:
                ref_data = others[0]
            else:
                ref_data = cp.mean(others, axis=0)  # mean over subjects; shape (n_timepoints, n_voxels)

            subject_data = data_batch[i]  # shape (n_timepoints, n_voxels)
            isc_vals = calculate_matrix_correlation(subject_data, ref_data, mode=isc_type)
            isc[i] = cp.nanmean(isc_vals)
    else:
        # Fixed reference subject (integer index)
        ref_data = data_batch[ref_subject]
        isc = cp.empty(n_subjects - 1, dtype=cp.float32)
        idx = 0
        for i in range(n_subjects):
            if i == ref_subject:
                continue
            subject_data = data_batch[i]
            isc_vals = calculate_matrix_correlation(subject_data, ref_data, mode=isc_type)
            isc[idx] = cp.nanmean(isc_vals)
            idx += 1

    if fisher_z:
        isc = cp.arctanh(isc)

    return isc

#### TEST ####
# isc_type = "column"
# ref_subject = 2
# ref_subject = cp.array(0)
# fisher_z=True


# def calculate_matrix_correlation(data1, data2, mode):
#     axis = 0 if mode == "column" else 1
    
#     data1_mean = cp.mean(data1, axis=axis, keepdims=True)
#     data2_mean = cp.mean(data2, axis=axis, keepdims=True)

#     data1_demeaned = data1 - data1_mean
#     data2_demeaned = data2 - data2_mean

#     numerator = cp.sum(data1_demeaned * data2_demeaned, axis=axis)
#     denominator = cp.sqrt(cp.sum(data1_demeaned ** 2, axis=axis) * cp.sum(data2_demeaned ** 2, axis=axis))

#     correlations = numerator / denominator
#     correlations = cp.nan_to_num(correlations, nan=0.0)

#     return correlations

# isc_gpu = calculate_isc(normalized_data_gpu, isc_type, ref_subject, fisher_z)

# from hyperalign_utils import calculate_isc
# isc_cpu = calculate_isc(normalized_data_cpu, isc_type, ref_subject.get(), fisher_z)

# isc_cpu_array = cp.asarray(isc_cpu)
# assert cp.allclose(isc_gpu, isc_cpu_array, atol=1e-6), "GPU and CPU results differ"

# print(isc_cpu)
# print(isc_gpu)

#%%
def calculate_isc_rep_geometry(data_batch, ref_subject="common", fisher_z=True):
    """
    Calculate representational geometry ISC entirely on GPU.

    Parameters:
    - data_batch: CuPy array of shape (n_subjects, n_voxels, n_timepoints)
    - ref_subject: 'common' for leave-one-out mean or integer index
    - fisher_z: whether to apply Fisher z-transform

    Returns:
    - isc: CuPy array of ISC values per subject
    """

    n_subjects, n_voxels, n_timepoints = data_batch.shape

    # Create empty correlation matrices for each subject
    targets = cp.empty((n_subjects, n_voxels, n_voxels), dtype=cp.float32)

    for i in range(n_subjects):
        corr = cp.corrcoef(data_batch[i])  # shape (n_vox, n_vox)
        targets[i] = corr
    
    # Create empty isc array: 
    isc = cp.empty(n_subjects)

    # Determine upper triangle indices (excluding diagonal)
    triu_indices = cp.triu_indices(n_voxels, k=1)


    for i in range(n_subjects):
        target = targets[i]

        if isinstance(ref_subject, str) and ref_subject == "common":
            # Leave-one-out mean reference
            others = cp.stack([targets[j] for j in range(n_subjects) if j != i], axis=0)
            ref = cp.mean(others, axis=0)
        else:
            # Fixed reference
            ref = targets[ref_subject]

        # Vectorize upper triangles
        ref_vectorized = ref[triu_indices]
        target_vectorized = target[triu_indices]

        # Compute ISC as correlation between vectorized upper triangles
        isc[i] = cp.corrcoef(ref_vectorized, target_vectorized)[0, 1]

    if fisher_z:
        isc = cp.arctanh(isc)

    return isc

### TEST ###
# ref_subject = "common"
# fisher_z=False
# isc_gpu = calculate_isc_rep_geometry(normalized_data_gpu, ref_subject, fisher_z)

# from hyperalign_utils import calculate_isc_rep_geometry
# isc_cpu = calculate_isc_rep_geometry(normalized_data_cpu, ref_subject, fisher_z)
# isc_cpu_array = cp.asarray(isc_cpu)

# assert cp.allclose(isc_gpu, isc_cpu_array, atol=1e-6), "GPU and CPU results differ"
# print(isc_cpu)
# print(isc_gpu)

#%%
def calculate_disparity_matrix(data_batch):
    """
    Calculate Frobenius norm disparities between all pairs of subjects.

    Parameters
    ----------
    data_list : list of cupy.ndarray
        Each array has shape (timepoints, voxels) or (voxels, timepoints).

    Returns
    -------
    cupy.ndarray
        (n_subjects, n_subjects) matrix of Frobenius norm disparities.
    """
    n_subjects = data_batch.shape[0]
    
    # Compute pairwise differences with broadcasting
    diffs = data_batch[:, None, :, :] - data_batch[None, :, :, :]  # shape: (n_subjects, n_subjects, T, V)
    
    # Compute Frobenius norms along last two dims
    disparity_mat = cp.linalg.norm(diffs.reshape(n_subjects, n_subjects, -1), axis=2)
    
    return disparity_mat

##### TEST #####
# disparity_gpu = calculate_disparity_matrix(normalized_data_gpu)

# from hyperalign_utils import calculate_disparity_matrix
# disparity_cpu = calculate_disparity_matrix(normalized_data_cpu)
# disparity_cpu_array = cp.asarray(disparity_cpu)

# assert cp.allclose(disparity_gpu, disparity_cpu_array, atol=1e-6), "GPU and CPU results differ"

# print(disparity_cpu)
# print(disparity_gpu)

#%%
def define_targets(data_batch, atlas, brain_mask):
    """
    Compute target time series by averaging over voxels within regions defined in an atlas,
    using a brain mask to restrict the analysis.

    Parameters
    ----------
    data_batch : cp.ndarray
        3D CuPy array of shape (n_subjects, n_timepoints, n_voxels)
    atlas : cp.ndarray
        Atlas array (1D or 3D) with integer region labels. If 3D, will be flattened.
    brain_mask : cp.ndarray
        Binary mask array (1D or 3D). If 3D, will be flattened.

    Returns
    -------
    cp.ndarray
        Array of shape (n_subjects, n_timepoints, n_regions), mean time series per region per subject.
    """
    if atlas.ndim == 3:
        atlas = atlas.flatten()
    if brain_mask.ndim == 3:
        brain_mask = brain_mask.flatten()

    if atlas.shape != brain_mask.shape:
        raise ValueError(f"atlas and brain_mask must have the same shape, got {atlas.shape} and {brain_mask.shape}")

    # Apply mask to atlas to get masked region labels
    atlas_masked = atlas[brain_mask == 1]

    # Get unique regions excluding background (0)
    regions = cp.unique(atlas_masked)
    regions = regions[regions != 0]
    n_regions = len(regions)
    if n_regions == 0:
        raise ValueError("No valid regions found in the atlas after masking.")

    n_subjects, n_timepoints, _ = data_batch.shape

    # Preallocate output: subjects x timepoints x regions
    target_timeseries = cp.empty((n_subjects, n_timepoints, n_regions), dtype=cp.float32)

    for i, region_label in enumerate(regions):
        region_voxel_indices = (atlas_masked == region_label)  # shape: (n_masked_voxels,)
        if not cp.any(region_voxel_indices):
            target_timeseries[:, :, i] = cp.nan  # or zeros if preferred
            continue

        # Extract data for region: (n_subjects, n_timepoints, n_region_voxels)
        region_data = data_batch[:, :, region_voxel_indices]

        # Average across voxels (last axis)
        region_mean = cp.mean(region_data, axis=2)

        # Store
        target_timeseries[:, :, i] = region_mean

    return target_timeseries


##### TEST #####
# import os 
# base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset"
# # base_path =r"C:\Users\Tram\Desktop\data"
# input_path = os.path.join(base_path, "nsddata_preproc")
# template_dir = os.path.join(base_path, "nsddata", "templates" )

# atlas = cp.array(np.load(os.path.join(template_dir,"harvard_oxford_atlas_5mm.npy")))
# targets_gpu = define_targets(masked_gpu_data, atlas, mni_brain_mask)

# from hyperalign_utils import define_targets
# targets_cpu = define_targets(masked_cpu_data, atlas.get(), mni_brain_mask.get())
# targets_cpu_array = cp.asarray(targets_cpu)

# assert cp.allclose(targets_gpu, targets_cpu, atol=1e-6), "GPU and CPU results differ"

# diff = targets_gpu - targets_cpu_array
# print(diff.max())
# print(diff.min())
# plt.plot(diff.get().flatten())

#%%
def get_searchlight_indices(center, image_shape, radius):
    """
    Get indices of points in a cube centered around the given point.
    
    Args:
        center (array-like): Coordinates of searchlight center (x,y,z)
        image_shape (tuple): Shape of the brain volume (x, y, z, timepoints)
        radius (int): Radius in voxel units (radius=1 -> 3x3x3 cube)

    Returns:
        cp.ndarray: Array of coordinates for valid points in the cube
    """
    if center.shape != (3,) or not cp.all(cp.isfinite(center)):
        raise ValueError("center must be a 3-element array of finite values")
    
    # Convert radius to scalar if CuPy array
    if isinstance(radius, cp.ndarray):
        radius = radius.item()

    # Define volume bounds from image shape
    min_coords = cp.array([0, 0, 0])
    max_coords = cp.array([s - 1 for s in image_shape[:-1]])

    # Generate ranges for each dimension
    x_range = cp.arange(center[0].item() - radius, center[0].item() + radius + 1)
    y_range = cp.arange(center[1].item() - radius, center[1].item() + radius + 1)
    z_range = cp.arange(center[2].item() - radius, center[2].item() + radius + 1)
    
    # Create meshgrid of all points
    x, y, z = cp.meshgrid(x_range, y_range, z_range, indexing="ij")
    
    # Stack coordinates into a single array
    all_points = cp.column_stack((x.ravel(), y.ravel(), z.ravel()))
    
    # Create mask for points within volume bounds
    within_bounds = cp.all((all_points >= min_coords) & (all_points <= max_coords), axis=1)
    valid_points = all_points[within_bounds]

    return valid_points.astype(cp.int32)


##### TEST #####
# center = cp.array([2,10,20])
# image_shape = all_data_gpu_4D[0].shape
# radius = cp.array(5)

# all_points_gpu = get_searchlight_indices(center, image_shape, radius)

# from hyperalign_utils import get_searchlight_indices
# all_points_cpu = get_searchlight_indices(center.get(), image_shape, int(radius.get()))

# assert np.all(all_points_gpu.get() == all_points_cpu), "GPU and CPU results differ"
# print(all_points_cpu)
# print(all_points_gpu)

#%%
def voxel_tracking(input, image_shape, conversion_type):
    """
    Convert between flattened voxel indices and 3D voxel coordinates in anatomical space.

    Args:
        input (int, tuple, or cp.ndarray):
            - For "index_to_coord": an integer or 0-D CuPy array representing the flattened voxel index.
            - For "coord_to_index": a tuple or 1-D CuPy array of (x, y, z) voxel coordinates.
        image_shape (tuple):
            Shape of the brain volume (x_dim, y_dim, z_dim).
        conversion_type (str):
            Type of conversion:
            - "index_to_coord": convert index to 3D coordinate.
            - "coord_to_index": convert 3D coordinate to index.

    Returns:
        cp.ndarray or int:
            - If "index_to_coord", returns a CuPy array of shape (3,) with (x, y, z) coordinates.
            - If "coord_to_index", returns an integer voxel index.
    """
    x_dim, y_dim, z_dim = image_shape[:3]
    
    if conversion_type == "index_to_coord":
        # Ensure input is integer scalar (cupy scalar or int)
        idx = int(input) if isinstance(input, (int, cp.integer)) else int(input.item())
        z = idx % z_dim
        y = (idx // z_dim) % y_dim
        x = idx // (y_dim * z_dim)
        return cp.array([x, y, z])
    
    else:  # coord_to_index
        x, y, z = input
        return int(x) * (y_dim * z_dim) + int(y) * z_dim + int(z)

##### TEST #####
# input = cp.array(6)
# conversion_type = "index_to_coord"
# # input = cp.array ([2,3,4])
# # conversion_type = "coord_to_index"

# results_gpu = voxel_tracking(input, image_shape=all_data_gpu_4D[0].shape, conversion_type=conversion_type)

# from hyperalign_utils import voxel_tracking
# input = int(input)
# # input = input.get()
# results_cpu = voxel_tracking(input, image_shape=all_data_gpu_4D[0].shape, conversion_type=conversion_type)

# print(results_gpu)
# print(results_cpu)

#%%
def create_index_mapping(mask):
    """
    Precompute mapping of old indices to new indices based on the mask,
    returned as a CuPy array where excluded indices are set to -1.
    """
    if len(mask.shape) != 1:
        mask = mask.flatten()

    index_mapping = cp.full(mask.shape, -1, dtype=cp.int32)

    new_index = 0
    for old_index in range(mask.size):
        if mask[old_index] == 1:
            index_mapping[old_index] = new_index
            new_index += 1

    return index_mapping

##### TEST #####
# index_mapping_gpu = create_index_mapping(mni_brain_mask)

# from hyperalign_utils import create_index_mapping
# index_mapping_cpu = create_index_mapping(mni_brain_mask)

# index_mapping_cpu = np.array([-1 if v is None else v for v in index_mapping_cpu.values()])
# print(index_mapping_cpu)
# print(index_mapping_gpu)
# assert np.all(index_mapping_cpu == index_mapping_gpu.get()), "GPU and CPU have diff results"


#%%
def map_indices(old_indices, index_array):
    """
    Map old_indices to new indices using index_array on GPU.
    
    Args:
        old_indices: cp.ndarray of old indices (ints)
        index_array: cp.ndarray, mapping old_index -> new_index or -1
    
    Returns:
        cp.ndarray of mapped indices (or -1 if missing)
    """
    return index_array[old_indices]

##### TEST #####
# old_indices = cp.array([56842,5000,72000])
# new_indices = map_indices(old_indices, index_mapping_gpu)
# print(new_indices)

# from hyperalign_utils import map_indices
# new_indices = map_indices(old_indices.get(), index_mapping_cpu)
# print(new_indices)
