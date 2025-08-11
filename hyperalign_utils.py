import numpy as np

def calculate_matrix_correlation(data1, data2, mode):
    if mode == "column":
        # Correlate each column (voxel) across timepoints
        correlations = []
        for k in range(data1.shape[1]):
            corr = np.corrcoef(data1[:, k], data2[:, k])[0, 1]
            correlations.append(corr)

    elif mode == "row":
        # Correlate each row (timepoint) across voxels
        correlations = []
        for k in range(data1.shape[0]):
            corr = np.corrcoef(data1[k, :], data2[k, :])[0, 1]
            correlations.append(corr)

    # Replace NaNs with zero
    # correlations = np.nan_to_num(correlations, nan=0.0)

    return np.array(correlations)

def reshape_data(data_list):
    data_reshaped_list = []
    for data in data_list:
        # Reshape to (voxels, timepoints)
        reshaped = data.reshape(-1, data.shape[3])  # Shape (x*y*z, t)
        data_reshaped_list.append(reshaped.T.copy())  # Copy to ensure no view issues
    return data_reshaped_list

def brain_masking(data_list, brain_mask):
    """
    Apply a brain mask to 2D fMRI data to exclude non-brain voxels.

    Parameters
    ----------
    data_list : list or object
    brain_mask : ndarray
        A 3D or 1D NumPy array where non-zero values indicate brain voxels.
        If 3D, it is flattened to 1D.

    """

    # Convert brain_mask to 1D boolean array
    brain_mask = np.asarray(brain_mask)
    if brain_mask.ndim == 3:
        brain_mask = brain_mask.flatten().astype(bool)
    elif brain_mask.ndim != 1:
        raise ValueError("brain_mask must be a 3D or 1D array")

    masked_data_list = []
    for data in data_list:
        if data.shape[1] != brain_mask.size:
            raise ValueError("brain_mask size does not match data voxel dimension")
        masked_data = data[:, brain_mask]
        
        masked_data_list.append(masked_data)

    return masked_data_list

def normalize(data_list, method='zscore', axis=0):
    """
    Normalize each 2D data matrix in the input using the specified method.

    Parameters
    ----------
    data_list : list or object
        A list of 2D NumPy arrays or an object with a `data_list` attribute containing
        such arrays.
    method : str, optional
        Normalization method:
        - 'zscore': Divide by standard deviation after centering (default).
        - 'euclidean': Divide by Euclidean norm after centering.
        - 'fisher_z': only for correlation coefficients. 
    """

    valid_methods = {"euclidean", "zscore", "fisher_z"}
    if method not in valid_methods:
        raise ValueError(f"method must be one of {valid_methods}")

    if axis not in (0, 1):
        raise ValueError("axis must be 0 or 1")

    normalized_data_list = []

    for data in data_list:
        # Center the data
        data_centered = data - np.mean(data, axis=axis, keepdims=True)

        # Compute normalization factor
        if method == 'euclidean':
            data_norm = np.linalg.norm(data_centered, axis=axis, keepdims=True)
            # Avoid division by zero
            data_norm = np.where(data_norm == 0, 1e-10, data_norm)
            normalized_data = data_centered / data_norm

        elif method == "zscore":
            data_norm = np.std(data_centered, axis=axis, keepdims=True)
            data_norm = np.where(data_norm == 0, 1e-10, data_norm)
            normalized_data = data_centered / data_norm

        elif method == "fisher_z":
            data[data == 1] = 0.99
            data[data == -1] = -0.99
            normalized_data = np.arctanh(data)

        # Normalize
        normalized_data_list.append(normalized_data)

    return normalized_data_list

def calculate_connectivity_matrix(data_list, target_list=None):
    """
    Calculate correlation matrices for each dataset in data_list.

    Parameters
    ----------
    data_list : list or object
        A list of 2D NumPy arrays or an object with a `data_list` attribute containing
        such arrays. Each array has shape (timepoints, voxels).
    targets : ndarray, optional
        Target matrix of shape (timepoints, num_targets). If None, computes
        voxel-to-voxel correlations. Default is None.
    """

    conn_mats = []
    for subj in range(len(data_list)):
        if target_list is None:
            # Voxel-to-Voxel Correlation
            conn_mat = np.corrcoef(data_list[subj], rowvar=False)
            conn_mat = np.nan_to_num(conn_mat, nan=0.0)
            np.fill_diagonal(conn_mat, 1.0)
        else:
            num_targets = target_list[0].shape[1]
            # Target-to-Voxel Correlation
            conn_mat = np.corrcoef(target_list[subj], data_list[subj], rowvar=False)[:num_targets, num_targets:]
            conn_mat = np.nan_to_num(conn_mat, nan=0.0)

        conn_mats.append(conn_mat)

    return conn_mats

import numpy as np
from sklearn.utils.extmath import randomized_svd
from sklearn.decomposition import TruncatedSVD


def calculate_transmat(data, reference, svd_mode="truncated", n_components=20, variance_threshold=None, max_components=100):
    """
    Compute the orthogonal Procrustes transformation matrix with optional variance-based component selection.

    Parameters
    ----------
    data : ndarray
        2D NumPy array of shape (timepoints, voxels) to be transformed.
    reference : ndarray
        2D NumPy array of shape (timepoints, voxels) as the reference matrix.
    svd_mode : str
        'truncated' or 'full'
    n_components : int
        Number of components to use (default 30, ignored if variance_threshold is set).
    variance_threshold : float or None
        Desired explained variance ratio (0 < threshold <= 1). If set, overrides n_components.
    max_components : int
        Maximum components to compute in randomized SVD to approximate variance-based selection.
    """
    X = data.T @ reference

    if svd_mode == "full":
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
    elif svd_mode == "truncated":
        # If variance_threshold is set, compute a larger number of components to estimate explained variance
        if variance_threshold is not None:
            # _, S_temp, _ = randomized_svd(X, n_components=max_components, n_iter=5, random_state=42)
            svd = TruncatedSVD(n_components=max_components, n_iter=5, random_state=42)
            svd.fit(X)

            S_temp = svd.singular_values_

            # Check total variance explained
            total_variance = np.sum(S_temp ** 2)
            if total_variance == 0 or np.isnan(total_variance):
                print("No variance explained (singular values sum to zero); returning identity matrix.")
                return np.eye(X.shape[0], X.shape[1])

            # Find number of components 
            cumulative_variance = np.cumsum(svd.explained_variance_ratio_)
            # explained_variance_ratio = (S_temp ** 2) / np.sum(S_temp ** 2)
            # cumulative_variance = np.cumsum(explained_variance_ratio)
            n_components = np.searchsorted(cumulative_variance, variance_threshold) + 1
            n_components = n_components[0]
            
            # Handle case where threshold not met
            if n_components > len(cumulative_variance):
                n_components = len(cumulative_variance)[0]
                variance_captured = cumulative_variance[-1]
            else:
                variance_captured = cumulative_variance[n_components-1]

            print('Final number of components used for SVD:', n_components,
                'explains {:.4f} of variance.'.format(variance_captured))
            
            # Re-run randomized_svd with final n_components
            U, S, Vt = randomized_svd(X, n_components=n_components, n_iter=5, random_state=42)
        else:
            U, S, Vt = randomized_svd(X, n_components=n_components, n_iter=5, random_state=42)


    return U @ Vt


def calculate_isc(data_list, isc_type="row", ref_subject = "common", fisher_z=True):

    valid_types = {"column", "row"}
    if isc_type not in valid_types:
        raise ValueError(f"isc_type must be one of {valid_types}")

    for data in data_list:
        if not isinstance(data, np.ndarray) or data.ndim != 2:
            raise ValueError("Each data item must be a 2D NumPy array")

    isc = []
    n_subjects = len(data_list)

    for i, subject_data in enumerate(data_list):
        if ref_subject == "common":
            # Compute mean of all *other* subjects (leave-one-out)
            others = [data_list[j] for j in range(n_subjects) if j != i]
            if len(others) == 1:
                ref_data = others[0]
            else: 
                ref_data = np.mean(others, axis=0) # axis = 0 mean elementwise between matrices
        else:
            ref_data = data_list[ref_subject]

        isc_vals = calculate_matrix_correlation(subject_data, ref_data, mode=isc_type)
        isc.append(np.nanmean(isc_vals))

    if fisher_z:
        isc = np.arctanh(isc)
        
    return isc


def calculate_isc_rep_geometry(data_list, ref_subject="common", fisher_z=True):
    """
    Calculate the isc representational geometry of the data.
    """

    # representational geometry of each subject
    targets = []
    for data in data_list:
        targets.append(np.corrcoef(data, rowvar=False))

    isc = []
    n_subjects = len(targets)

    triu_indices = np.triu_indices_from(targets[0], k=1)

    for i, target in enumerate(targets):
        if ref_subject == "common":
            # Leave-one-out mean reference
            others = [targets[j] for j in range(n_subjects) if j != i]
            ref = np.mean(others, axis=0)
        else:
            ref = targets[ref_subject]

        # Vectorize upper triangle for reference and subject i
        ref_vectorized = ref[triu_indices]
        target_vectorized = target[triu_indices]

        # Compute ISC as correlation of vectorized upper triangles
        isc.append(np.corrcoef(ref_vectorized, target_vectorized)[0,1])
    
    if fisher_z:
        isc[isc==1]=0.99
        isc = np.arctanh(isc)
    
    return isc


def calculate_disparity_matrix(data_list):
    """
    Calculate the Frobenius norm disparity between all pairs of subjects.

    Parameters
    ----------
    data_list : list
        A list of 2D NumPy arrays, each with shape (timepoints, voxels) or (voxels, timepoints).

    Returns
    -------
    ndarray
        A matrix of shape (n_subjects, n_subjects) containing Frobenius norm disparities.
    """
    n_subjects = len(data_list)
    for data in data_list:
        if not isinstance(data, np.ndarray) or data.ndim != 2:
            raise ValueError("Each data item must be a 2D NumPy array")

    # Validate shape consistency
    shapes = [data.shape for data in data_list]
    if len(set(shapes)) > 1:
        raise ValueError("All data matrices must have the same shape")

    disparity_mat = np.zeros((n_subjects, n_subjects))
    
    for i in range(n_subjects):
        for j in range(n_subjects):
            disparity_mat[i,j] = np.linalg.norm(data_list[i] - data_list[j], 'fro')
    
    return disparity_mat


def define_targets(data_list, atlas, brain_mask):
    """
    Compute target time series by averaging over voxels within regions defined in an atlas,
    using a brain mask to restrict the analysis.

    Parameters
    ----------
    data_list : list or object
        A list of 2D NumPy arrays (shape: timepoints x voxels), or an object with a
        `data_list` attribute containing such arrays.
    atlas : ndarray
        Atlas array (1D or 3D) with integer region labels. If 3D, it will be flattened.
    brain_mask : ndarray
        Binary mask array (1D or 3D) indicating valid brain voxels. If 3D, it will be flattened.

    Returns
    -------
    list of ndarray
        A list of 2D arrays of shape (timepoints, n_regions), with mean time series
        per region for each dataset.
    """
    # Flatten atlas and brain_mask if 3D
    atlas = np.asarray(atlas)
    brain_mask = np.asarray(brain_mask)

    if atlas.ndim == 3:
        atlas = atlas.flatten()
    if brain_mask.ndim == 3:
        brain_mask = brain_mask.flatten()

    if atlas.shape != brain_mask.shape:
        raise ValueError(f"atlas and brain_mask must have the same shape, got {atlas.shape} and {brain_mask.shape}")

    # Apply mask to atlas
    atlas_masked = atlas[brain_mask == 1]

    # Get list of regions (excluding background/zero)
    regions = np.unique(atlas_masked)
    regions = regions[regions != 0]
    if len(regions) == 0:
        raise ValueError("No valid regions found in the atlas after masking.")

    target_ts_list = []
    for data in data_list:
        if not isinstance(data, np.ndarray) or data.ndim != 2:
            raise ValueError("Each data item must be a 2D NumPy array (timepoints x voxels)")

        timepoints, n_voxels = data.shape

        n_regions = len(regions)
        target_ts = np.zeros((timepoints, n_regions))

        for i, region_label in enumerate(regions):
            region_voxel_indices = (atlas_masked == region_label)
            if not np.any(region_voxel_indices):
                continue  # Skip empty regions
            region_data = data[:, region_voxel_indices]
            if region_data.ndim == 1:
                region_data = region_data[:, np.newaxis]
            target_ts[:, i] = np.mean(region_data, axis=1)

        target_ts_list.append(target_ts)

    return target_ts_list

def get_searchlight_indices(center, image_shape, radius):
    """
    Get indices of points in a cube centered around the given point
    
    Args:
        center (np.ndarray): Coordinates of searchlight center (x,y,z)
        image_shape (tuple): Shape of the brain volume (x, y, z, timepoints)
        radius (int): Radius in voxel units (radius=1 means 1 step to all directions from the center, results in a 3x3x3 cube)
        brain_mask (ndarray, optional): 3D binary mask to restrict indices to brain voxels.

    Returns:
        np.ndarray: Array of coordinates for valid points in the cube
    """
    # Validate center and radius
    center = np.asarray(center)
    if center.shape != (3,) or not np.all(np.isfinite(center)):
        raise ValueError("center must be a 3-element array of finite values")
    if not isinstance(radius, int) or radius < 0:
        raise ValueError("radius must be a non-negative integer")
    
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
        return [x, y, z]
    
    else:  # coord_to_index
        x, y, z = input
        return x * (y_dim * z_dim) + y * z_dim + z
    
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

import h5py

def load_h5py_data(file_path):
    data = {}
    with h5py.File(file_path, 'r') as f:
        def recursive_load(name, obj):
            if isinstance(obj, h5py.Dataset):
                data[name] = obj[:]
        
        f.visititems(recursive_load)

    if len(data) == 1:
        return next(iter(data.values()))
    else:
        return data

