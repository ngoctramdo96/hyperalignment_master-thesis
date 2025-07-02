import numpy as np

def reshape_data(data_list):
    data_reshaped_list = []
    for data in data_list:
        # Reshape to (voxels, timepoints)
        reshaped = data.reshape(-1, data.shape[3])  # Shape (x*y*z, t)
        data_reshaped_list.append(reshaped.copy())  # Copy to ensure no view issues
    return data_reshaped_list

def brain_masking(data_list, brain_mask):
    """
    Apply a brain mask to 2D fMRI data to exclude non-brain voxels.

    Parameters
    ----------
    data_list : list or object
        A list of 2D NumPy arrays or an object with a `data_list` attribute containing
        such arrays. Arrays must match `input_shape`.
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
        if not isinstance(data, np.ndarray) or data.ndim != 2:
            raise ValueError("Each data item must be a 2D NumPy array")
        
        if data.shape[0] != brain_mask.size:
            raise ValueError("brain_mask size does not match data voxel dimension")
        masked_data = data[brain_mask, :]
        
        masked_data_list.append(masked_data)

    return masked_data_list

def normalize(data_list, method='zscore', axis=1):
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
            print("Please note that fisher_z is meant for correlation coefficients only")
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
    # VALIDATE INPUTS
    if hasattr(data_list, 'data_list'):
        data_iter = data_list.data_list
    else:
        data_iter = data_list

    if not isinstance(data_iter, (list, tuple)):
        raise TypeError("data_list must be a list or have a data_list attribute")
    if not data_iter:
        raise ValueError("data_list cannot be empty")

    if target_list is not None:
        for target in target_list:
            target = np.asarray(target)
            if target.ndim == 1:
                target = target.reshape(-1, 1)
            if target.ndim != 2:
                raise ValueError("targets must be a 1D or 2D array")

        num_timepoints_targets, num_targets = target_list[0].shape

    conn_mats = []
    for subj in range(len(data_iter)):
        if not isinstance(data_iter[subj], np.ndarray) or data_iter[subj].ndim != 2:
            raise ValueError("Each data item must be a 2D NumPy array")
        if np.any(np.isnan(data_iter[subj])):
            raise ValueError("Input data contains NaN values")

        num_timepoints_data, num_voxels = data_iter[subj].shape

        if target_list is None:
            # Voxel-to-Voxel Correlation
            conn_mat = np.corrcoef(data_iter[subj], rowvar=False)
            conn_mat = np.nan_to_num(conn_mat, nan=0.0)
            np.fill_diagonal(conn_mat, 1.0)
        else:
            # Target-to-Voxel Correlation
            if num_timepoints_data != num_timepoints_targets:
                raise ValueError(
                    f"Data ({num_timepoints_data} timepoints) and targets "
                    f"({num_timepoints_targets} timepoints) must have the same number of timepoints"
                )
            conn_mat = np.corrcoef(target_list[subj], data_iter[subj], rowvar=False)[:num_targets, num_targets:]
            conn_mat = np.nan_to_num(conn_mat, nan=0.0)

        conn_mats.append(conn_mat)

    return conn_mats

def calculate_transmat(data, reference, method='Procrustes'):
    """
    Compute the orthogonal Procrustes transformation matrix.

    Parameters
    ----------
    data : ndarray
        2D NumPy array of shape (timepoints, voxels) to be transformed.
    reference : ndarray
        2D NumPy array of shape (timepoints, voxels) as the reference matrix.

    Returns
    -------
    ndarray
        The orthogonal transformation matrix of shape (voxels, voxels).

    Raises
    ------
    ValueError
        If `data` or `reference` is not a 2D array, contains NaNs, or has incompatible shapes.
    """
    from sklearn.utils.extmath import randomized_svd

    if not isinstance(data, np.ndarray) or data.ndim != 2:
        raise ValueError("data must be a 2D NumPy array")
    if not isinstance(reference, np.ndarray) or reference.ndim != 2:
        raise ValueError("reference must be a 2D NumPy array")
    if np.any(np.isnan(data)) or np.any(np.isnan(reference)):
        raise ValueError("data or reference contains NaN values")
    if data.shape != reference.shape:
        raise ValueError("data and reference must have the same shape")

    # U, _, Vt = np.linalg.svd(data.T @ reference, full_matrices=False)

    U, _, Vt = randomized_svd(data.T @reference , n_components=30, n_iter=5, random_state=42)
    
    return U @ Vt

def calculate_isc(data_list, isc_type="row", ref_subject = "common", fisher_z=True):

    valid_types = {"column", "row"}
    if isc_type not in valid_types:
        raise ValueError(f"isc_type must be one of {valid_types}")

    for data in data_list:
        if not isinstance(data, np.ndarray) or data.ndim != 2:
            raise ValueError("Each data item must be a 2D NumPy array")

    if ref_subject == "common":
        ref_data = np.mean(data_list, axis=0)
    else:
        ref_data = data_list[ref_subject]

    isc = []
    for subject_data in data_list:
        if isc_type == "column":
            isc_vals = [np.corrcoef(subject_data[:, k], ref_data[:, k])[0, 1]
                        for k in range(subject_data.shape[1])]
        elif isc_type == "row":
            isc_vals = [np.corrcoef(subject_data[k, :], ref_data[k, :])[0, 1]
                        for k in range(subject_data.shape[0])]
        
        isc.append(np.nanmean(isc_vals))

    if fisher_z:
        isc = np.arctanh(isc)
        
    return isc


def calculate_isc_rep_geometry(data_list, ref_subject="common", fisher_z=True):
    """
    Calculate the representational geometry of the data.
    """

    targets = []
    for data in data_list:
        targets.append(np.corrcoef(data))

    if ref_subject == "common":
        ref = np.mean(targets, axis=0)
    else:
        ref = targets[ref_subject]

    isc = []
    for target in targets:
        # Get upper triangle indices once
        triu_indices = np.triu_indices_from(ref, k=1)
        
        # Vectorize upper triangle for reference and subject i
        ref_vectorized = ref[triu_indices]
        target_vectorized = target[triu_indices]
        
        # Compute ISC as correlation of vectorized upper triangles
        isc.append(np.corrcoef(ref_vectorized, target_vectorized)[0,1])
    
    if fisher_z:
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

    Raises
    ------
    TypeError
        If `data_list` is not a list.
    ValueError
        If `data_list` is empty, data is not 2D, or matrices have different shapes.
    """
    if not isinstance(data_list, (list, tuple)):
        raise TypeError("data_list must be a list")
    if not data_list:
        raise ValueError("data_list cannot be empty")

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

    Raises
    ------
    TypeError
        If `data_list` is not a list or doesn't have a `data_list` attribute.
    ValueError
        If any data item is not 2D, if shapes mismatch, or no valid regions exist.
    """
    # Handle input: get list of 2D arrays
    if hasattr(data_list, 'data_list'):
        data_iter = data_list.data_list
    else:
        data_iter = data_list

    if not isinstance(data_iter, (list, tuple)):
        raise TypeError("data_list must be a list or have a data_list attribute")
    if not data_iter:
        raise ValueError("data_list cannot be empty")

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
    for data in data_iter:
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