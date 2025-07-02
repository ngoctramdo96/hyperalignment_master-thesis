import numpy as np

def reshape_data(data_list, output_shape="tpxvoxel"):
    """
    Reshape 4D fMRI data into a 2D matrix for each dataset in the input.

    Parameters
    ----------
    data_list : list or object
        A list of 4D NumPy arrays or an object with a `data_list` attribute containing
        such arrays. Each array has shape (x, y, z, t), where t is the number of time points.
    output_shape : str, optional
        The desired output shape of the reshaped data:
        - 'tpxvoxel': Shape (t, x*y*z), rows are time points, columns are voxels.
        - 'voxelxtp': Shape (x*y*z, t), rows are voxels, columns are time points.
        Default is 'tpxvoxel'.

    Returns
    -------
    list
        A list of 2D NumPy arrays, each reshaped according to `output_shape`.

    Raises
    ------
    TypeError
        If `data_list` is neither a list nor an object with a `data_list` attribute.
    ValueError
        If `output_shape` is invalid, any data item is not a 4D NumPy array, or contains NaNs.
    """
    if hasattr(data_list, 'data_list'):
        data_iter = data_list.data_list
    else:
        data_iter = data_list

    if not isinstance(data_iter, (list, tuple)):
        raise TypeError("data_list must be a list or have a data_list attribute")
    if not data_iter:
        raise ValueError("data_list cannot be empty")

    valid_shapes = {"tpxvoxel", "voxelxtp"}
    if output_shape not in valid_shapes:
        raise ValueError(f"output_shape must be one of {valid_shapes}")

    data_reshaped_list = []
    for data in data_iter:
        if not isinstance(data, np.ndarray) or data.ndim != 4:
            raise ValueError("Each data item must be a 4D NumPy array")
        if np.any(np.isnan(data)):
            raise ValueError("Input data contains NaN values")
        
        # Reshape to (voxels, timepoints) or (timepoints, voxels)
        reshaped = data.reshape(-1, data.shape[3])  # Shape (x*y*z, t)
        if output_shape == "tpxvoxel":
            reshaped = reshaped.T  # Shape (t, x*y*z)
        data_reshaped_list.append(reshaped.copy())  # Copy to ensure no view issues

    return data_reshaped_list

def brain_masking(data_list, brain_mask, input_shape="tpxvoxel"):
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
    input_shape : str, optional
        The shape of the input data:
        - 'tpxvoxel': Shape (t, x*y*z), columns are voxels.
        - 'voxelxtp': Shape (x*y*z, t), rows are voxels.
        Default is 'tpxvoxel'.

    Returns
    -------
    list
        A list of 2D NumPy arrays with non-brain voxels excluded.

    Raises
    ------
    TypeError
        If `data_list` is neither a list nor an object with a `data_list` attribute.
    ValueError
        If `input_shape` is invalid, `brain_mask` is not 3D or 1D, dimensions are incompatible,
        or brain mask has no non-zero values.
    """
    if hasattr(data_list, 'data_list'):
        data_iter = data_list.data_list
    else:
        data_iter = data_list

    if not isinstance(data_iter, (list, tuple)):
        raise TypeError("data_list must be a list or have a data_list attribute")
    if not data_iter:
        raise ValueError("data_list cannot be empty")

    valid_shapes = {"tpxvoxel", "voxelxtp"}
    if input_shape not in valid_shapes:
        raise ValueError(f"input_shape must be one of {valid_shapes}")

    # Convert brain_mask to 1D boolean array
    brain_mask = np.asarray(brain_mask)
    if brain_mask.ndim == 3:
        brain_mask = brain_mask.flatten().astype(bool)
    elif brain_mask.ndim != 1:
        raise ValueError("brain_mask must be a 3D or 1D array")

    masked_data_list = []
    for data in data_iter:
        if not isinstance(data, np.ndarray) or data.ndim != 2:
            raise ValueError("Each data item must be a 2D NumPy array")
        
        # Apply mask based on input shape
        if input_shape == "tpxvoxel":
            if data.shape[1] != brain_mask.size:
                raise ValueError("brain_mask size does not match data voxel dimension")
            masked_data = data[:, brain_mask]
        else:  # voxelxtp
            if data.shape[0] != brain_mask.size:
                raise ValueError("brain_mask size does not match data voxel dimension")
            masked_data = data[brain_mask, :]
        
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
        Default is 'zscore'.
    axis : int, optional
        Axis for normalization (0 or 1). For 'tpxvoxel', axis=0 normalizes across
        time points; for 'voxelxtp', axis=1 normalizes across time points. Default is 0.

    Returns
    -------
    list
        A list of normalized 2D NumPy arrays.

    Raises
    ------
    TypeError
        If `data_list` is neither a list nor an object with a `data_list` attribute.
    ValueError
        If `method` is invalid, `axis` is not 0 or 1, or data is not 2D.
    """
    if hasattr(data_list, 'data_list'):
        data_iter = data_list.data_list
    else:
        data_iter = data_list

    if not isinstance(data_iter, (list, tuple)):
        raise TypeError("data_list must be a list or have a data_list attribute")
    if not data_iter:
        raise ValueError("data_list cannot be empty")

    valid_methods = {"euclidean", "zscore"}
    if method not in valid_methods:
        raise ValueError(f"method must be one of {valid_methods}")

    if axis not in (0, 1):
        raise ValueError("axis must be 0 or 1")

    normalized_data_list = []
    for data in data_iter:
        if not isinstance(data, np.ndarray) or data.ndim != 2:
            raise ValueError("Each data item must be a 2D NumPy array")

        # Center the data
        data_centered = data - np.mean(data, axis=axis, keepdims=True)

        # Compute normalization factor
        if method == 'euclidean':
            data_norm = np.linalg.norm(data_centered, axis=axis, keepdims=True)
        else:  # zscore
            data_norm = np.std(data_centered, axis=axis, keepdims=True)

        # Avoid division by zero with a small epsilon
        data_norm = np.where(data_norm == 0, 1e-10, data_norm)

        # Normalize
        normalized_data = data_centered / data_norm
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

    Returns
    -------
    list
        A list of correlation matrices:
        - If targets is None: Each matrix has shape (voxels, voxels).
        - If targets is provided: Each matrix has shape (num_targets, voxels).

    Raises
    ------
    TypeError
        If `data_list` is neither a list nor an object with a `data_list` attribute.
    ValueError
        If data is not 2D, contains NaNs, targets is not 1D or 2D, or timepoints mismatch.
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

def calculate_isc(data_list, isc_type="row", level="subject", fisher_z=True):
    """
    Calculate inter-subject correlation (ISC) between all pairs of subjects.

    Parameters
    ----------
    data_list : list
        A list of 2D NumPy arrays, each with shape (timepoints, voxels) or (voxels, timepoints) or (voxels, voxels) or (rois, voxels).
    isc_type : str, optional
        Correlation type:
        - 'column': correlation between corresponding column vectors of the two matrices
        - 'row': correlation between corresponding row vectors of the two matrices
    level : str, optional
        - 'subject': calculate ISC between all pairs of subjects
        - 'group': calculate ISC between each subject and the group average
    fisher_z : bool, optional
        If True, apply Fisher's z-transformation to the ISC values. Default is True.
    """

    if not isinstance(data_list, (list, tuple)):
        raise TypeError("data_list must be a list")
    if not data_list:
        raise ValueError("data_list cannot be empty")

    valid_types = {"column", "row"}
    valid_levels = {"subject", "group"}
    if isc_type not in valid_types:
        raise ValueError(f"isc_type must be one of {valid_types}")
    if level not in valid_levels:
        raise ValueError(f"level must be one of {valid_levels}")

    n_subjects = len(data_list)
    for data in data_list:
        if not isinstance(data, np.ndarray) or data.ndim != 2:
            raise ValueError("Each data item must be a 2D NumPy array")

    if level == "subject":
        isc_mat = np.eye(n_subjects)
        for i in range(n_subjects):
            for j in range(i + 1, n_subjects):  # Skip i==j
                subj_i = data_list[i]
                subj_j = data_list[j]

                if isc_type == "column":
                    # correlate over time, per voxel
                    isc_vals = [np.corrcoef(subj_i[:, k], subj_j[:, k])[0, 1]
                                for k in range(subj_i.shape[1])]
                elif isc_type == "row":
                    # correlate over voxels, per row
                    isc_vals = [np.corrcoef(subj_i[k, :], subj_j[k, :])[0, 1]
                                for k in range(subj_i.shape[0])]

                isc_mat[i, j] = np.nanmean(isc_vals)
                isc_mat[j, i] = isc_mat[i, j]

    elif level == "group":
        group_avg = np.mean(data_list, axis=0)
        isc_mat = np.zeros((1, n_subjects))
        for i in range(n_subjects):
            subj_i = data_list[i]
            subj_j = data_list[j]

            if isc_type == "column":
                isc_vals = [np.corrcoef(subj_i[:, k], group_avg[:, k])[0, 1]
                            for k in range(subj_i.shape[1])]
            elif isc_type == "row":
                isc_vals = [np.corrcoef(subj_i[k, :], group_avg[k, :])[0, 1]
                            for k in range(subj_i.shape[0])]
            isc_mat[0, i] = np.nanmean(isc_vals)

    if fisher_z:
        isc_mat = np.arctanh(isc_mat)
        
    return isc_mat


def calculate_isc_rep_geometry(data_list, fisher_z=True):
    """
    Calculate the representational geometry of the data.
    """
    n_subjects = len(data_list)
    print("This is meant for task-based data with shape (timepoints, voxels) only.")
    rep_geom_mats = []
    for i in range(n_subjects):
        rep_geom_mats.append(np.corrcoef(data_list[i]))

    rep_geom_mat_mean = np.mean(rep_geom_mats, axis=0)

    isc_mat = np.zeros((1, n_subjects))

    for i in range(n_subjects):
        # Get upper triangle indices once
        triu_indices = np.triu_indices_from(rep_geom_mat_mean, k=1)
        
        # Vectorize upper triangle for mean and subject i
        rep_geom_mat_mean_vectorized = rep_geom_mat_mean[triu_indices]
        rep_geom_mat_subj_vectorized = rep_geom_mats[i][triu_indices]
        
        # Compute ISC as correlation of vectorized upper triangles
        isc_mat[0, i] = np.corrcoef(rep_geom_mat_mean_vectorized, rep_geom_mat_subj_vectorized)[0,1]
    
    if fisher_z:
        isc_mat = np.arctanh(isc_mat)
    
    return isc_mat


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