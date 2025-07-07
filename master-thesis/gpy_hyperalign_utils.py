#%%
import cupy as cp
import numpy as np

# compare gpu and cpu version 
data1_gpu = cp.array([[1, 2, 4, 5],
                  [-1, 4, 100, 2]])

data2_gpu = cp.array([[-4, 6, 4, 1],
                  [-2, -3, 2, 7]])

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


corr_col_gpu = calculate_matrix_correlation(data1_gpu, data2_gpu, mode="column")
print("Column correlation:", corr_col_gpu)
corr_row_gpu = calculate_matrix_correlation(data1_gpu, data2_gpu, mode="row")
print("Row correlation:", corr_row_gpu)

from hyperalign_utils import calculate_matrix_correlation

data1_cpu = cp.asnumpy(data1_gpu)
data2_cpu = cp.asnumpy(data2_gpu)

corr_col_cpu = calculate_matrix_correlation(data1_cpu, data2_cpu, mode="column")
print("Column correlation:", corr_col_cpu)
corr_row_cpu = calculate_matrix_correlation(data1_cpu, data2_cpu, mode="row")
print("Row correlation:", corr_row_cpu)

assert np.allclose(corr_row_cpu, cp.asnumpy(corr_row_gpu)), "GPU and CPU reshaped data have different results"
assert np.allclose(corr_col_cpu, cp.asnumpy(corr_col_gpu)), "GPU and CPU reshaped data have different results"

#%%
data1_cpu_4D = np.random.rand(2, 2, 2, 5)
data2_cpu_4D = np.random.rand(2, 2, 2, 5)

data1_gpu_4D = cp.array(data1_cpu_4D)
data2_gpu_4D = cp.array(data2_cpu_4D)

def reshape_data(data_list):
    data_reshaped_list = []
    for data in data_list:
        # Reshape to (voxels, timepoints)
        reshaped = data.reshape(-1, data.shape[3])  # Shape (x*y*z, t)
        data_reshaped_list.append(reshaped.T.copy())  # Copy to ensure no view issues
    return data_reshaped_list

reshaped_data_gpu = reshape_data([data1_gpu_4D, data2_gpu_4D])

from hyperalign_utils import reshape_data
reshaped_data_cpu = reshape_data([data1_cpu_4D, data2_cpu_4D])

expected_shape_gpu = reshaped_data_gpu[0].shape
expected_shape_cpu = reshaped_data_cpu[0].shape

assert np.allclose(reshaped_data_cpu, cp.asnumpy(reshaped_data_cpu)), "GPU and CPU reshaped data have different results"

#%%
def brain_masking(data_list, brain_mask):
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

    masked_data_list = []
    for data in data_list:
        if data.shape[1] != brain_mask.size:
            raise ValueError("brain_mask size does not match data voxel dimension")
        masked_data = data[:, brain_mask]
        
        masked_data_list.append(masked_data)

    return masked_data_list


from nilearn import datasets
resolution = 5 
mni_brain_mask = cp.asarray(datasets.load_mni152_brain_mask(resolution=resolution).get_fdata())
masked_gpu_data = brain_masking(reshaped_data_gpu, mni_brain_mask)

from hyperalign_utils import brain_masking
masked_cpu_data = brain_masking(reshaped_data_cpu, cp.asnumpy(mni_brain_mask))

assert masked_cpu_data == masked_gpu_data, "GPU and CPU reshaped data have different results"

#%%
def normalize(data_list, method='zscore', axis=1):
    """
    Normalize each 2D data matrix in the input using the specified method.

    Parameters
    ----------
    data_list : list or object
        A list of 2D arrays or an object with a `data_list` attribute containing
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
        data_centered = data - cp.mean(data, axis=axis, keepdims=True)

        # Compute normalization factor
        if method == 'euclidean':
            data_norm = cp.linalg.norm(data_centered, axis=axis, keepdims=True)
            # Avoid division by zero
            data_norm = cp.where(data_norm == 0, 1e-10, data_norm)
            normalized_data = data_centered / data_norm

        elif method == "zscore":
            data_norm = cp.std(data_centered, axis=axis, keepdims=True)
            data_norm = cp.where(data_norm == 0, 1e-10, data_norm)
            normalized_data = data_centered / data_norm

        elif method == "fisher_z":
            if not cp.all((data > -1) & (data < 1)):
                raise ValueError("fisher_z method requires data values strictly between -1 and +1")
            normalized_data = cp.arctanh(data)

        # Normalize
        normalized_data_list.append(normalized_data)

    return normalized_data_list

test_mode = "zscore"
axis=1
normalized_data_gpu = normalize([data1_gpu, data2_gpu], method=test_mode, axis=axis)
from hyperalign_utils import normalize
normalized_data_cpu = normalize([data1_cpu, data2_cpu], method=test_mode, axis=axis)

assert normalized_data_gpu == normalized_data_cpu, "GPU and CPU reshaped data have different results"

#%%
def calculate_connectivity_matrix(data_list, target_list=None):
    """
    Calculate correlation matrices for each dataset in data_list.

    Parameters
    ----------
    data_list : list or object
        A list of 2D NumPy arrays or an object with a `data_list` attribute containing
        such arrays. Each array has shape (timepoints, voxels).
    targets : cparray, optional
        Target matrix of shape (timepoints, num_targets). If None, computes
        voxel-to-voxel correlations. Default is None.
    """
    num_targets = target_list[0].shape[1]
    conn_mats = []
    for subj in range(len(data_list)):
        if target_list is None:
            # Voxel-to-Voxel Correlation
            conn_mat = cp.corrcoef(data_list[subj], rowvar=False)
            conn_mat = cp.nan_to_num(conn_mat, nan=0.0)
            cp.fill_diagonal(conn_mat, 1.0)
        else:
            # Target-to-Voxel Correlation
            conn_mat = cp.corrcoef(target_list[subj], data_list[subj], rowvar=False)[:num_targets, num_targets:]
            conn_mat = cp.nan_to_num(conn_mat, nan=0.0)

        conn_mats.append(conn_mat)

    return conn_mats

target1 = cp.array([[1, 4, 5],
                  [3, 4, 7]])

target2 = cp.array([[6, 4, 1],
                  [7, 8, 7]])

target_list = None
# target_list = [target1, target2]
connmat_gpu = calculate_connectivity_matrix([data1_gpu, data2_gpu], target_list=target_list)

from hyperalign_utils import calculate_connectivity_matrix
connmat_cpu = calculate_connectivity_matrix([data1_cpu, data2_cpu], target_list=target_list)

assert connmat_gpu == connmat_cpu, "GPU and CPU reshaped data have different results"


#%%
from cuml.decomposition import TruncatedSVD

def calculate_transmat(data, reference, svd_mode="truncated", n_components=20, variance_threshold=None, max_components=100):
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
            svd_temp = TruncatedSVD(n_components=max_components, algorithm='randomized')
            svd_temp.fit(X)
            
            explained_variance_ratio = svd_temp.explained_variance_ratio_
            cumulative_variance = cp.cumsum(cp.asarray(explained_variance_ratio))
            
            n_components = int(cp.searchsorted(cumulative_variance, variance_threshold)) + 1
            if n_components > len(cumulative_variance):
                n_components = len(cumulative_variance)
                variance_captured = cumulative_variance[-1].item()
            else:
                variance_captured = cumulative_variance[n_components-1].item()
            
            print('Final number of components used for SVD:', n_components,
                  'explains {:.4f} of variance.'.format(variance_captured))
        
        # Refit with final n_components
        svd = TruncatedSVD(n_components=n_components, algorithm='randomized')
        U = svd.fit_transform(X)  # shape: (voxels, n_components)
        Vt = svd.components_      # shape: (n_components, voxels)
    
    else:
        raise ValueError("svd_mode must be 'truncated' or 'full'.")

    return U @ Vt

# Define small fake data (timepoints=10, voxels=5)
timepoints = 10
voxels = 5

# Random data and reference matrices on GPU
cp.random.seed(42)
data_gpu = cp.random.rand(timepoints, voxels)
reference_gpu = cp.random.rand(timepoints, voxels)

transmat_gpu = calculate_transmat(
    data_gpu,
    reference_gpu,
    svd_mode="truncated",
    n_components=3,        # using 3 components
    variance_threshold=None
)

from hyperalign_utils import calculate_transmat
transmat_cpu = calculate_transmat(
    [cp.asnumy(data) for data in data_gpu],
    [cp.asnumy(data) for data in reference_gpu],
    svd_mode="truncated",
    n_components=3,        # using 3 components
    variance_threshold=None
)

assert transmat_gpu == transmat_cpu, "GPU and CPU reshaped data have different results"

#%%
def calculate_isc(data_list, isc_type="row", ref_subject = "common", fisher_z=True):

    valid_types = {"column", "row"}
    if isc_type not in valid_types:
        raise ValueError(f"isc_type must be one of {valid_types}")

    isc = []
    n_subjects = len(data_list)

    for i, subject_data in enumerate(data_list):
        if ref_subject != "common" and i == ref_subject:
                continue
        if ref_subject == "common":
            # Compute mean of all *other* subjects (leave-one-out)
            others = [data_list[j] for j in range(n_subjects) if j != i]
            ref_data = cp.mean(others, axis=0)
        else:
            ref_data = data_list[ref_subject]

        isc_vals = calculate_matrix_correlation(subject_data, ref_data, mode=isc_type)
        isc.append(cp.nanmean(isc_vals))

    if fisher_z:
        isc = cp.arctanh(isc)
        
    return isc

isc_type = "row"
ref_subject = "common"
fisher_z=True
isc_gpu = calculate_isc([data1_gpu, data2_gpu], isc_type, ref_subject, fisher_z)

from hyperalign_utils import calculate_isc
isc_cpu = calculate_isc([data1_cpu, data2_cpu], isc_type, ref_subject, fisher_z)
assert isc_gpu == isc_cpu, "GPU and CPU reshaped data have different results"

#%%
def calculate_isc_rep_geometry(data_list, ref_subject="common", fisher_z=True):
    """
    Calculate the representational geometry of the data.
    """

    targets = []
    for data in data_list:
        targets.append(cp.corrcoef(data))

    isc = []
    n_subjects = len(targets)

    triu_indices = cp.triu_indices_from(targets[0], k=1)

    for i, target in enumerate(targets):
        if ref_subject != "common" and i == ref_subject:
                continue
        if ref_subject == "common":
            # Leave-one-out mean reference
            others = [targets[j] for j in range(n_subjects) if j != i]
            ref = cp.mean(others, axis=0)
        else:
            ref = targets[ref_subject]

        # Vectorize upper triangle for reference and subject i
        ref_vectorized = ref[triu_indices]
        target_vectorized = target[triu_indices]

        # Compute ISC as correlation of vectorized upper triangles
        isc.append(cp.corrcoef(ref_vectorized, target_vectorized)[0,1])
        
    if fisher_z:
        isc = cp.arctanh(isc)
    
    return isc

ref_subject = "common"
fisher_z=True
isc_gpu = calculate_isc_rep_geometry([data1_gpu, data2_gpu], ref_subject, fisher_z)

from hyperalign_utils import calculate_isc_rep_geometry
isc_cpu = calculate_isc_rep_geometry([data1_cpu, data2_cpu], ref_subject, fisher_z)
assert isc_gpu == isc_cpu, "GPU and CPU reshaped data have different results"

#%%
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
    
    # Validate shape consistency
    shapes = [data.shape for data in data_list]
    if len(set(shapes)) > 1:
        raise ValueError("All data matrices must have the same shape")

    disparity_mat = cp.zeros((n_subjects, n_subjects))
    
    for i in range(n_subjects):
        for j in range(n_subjects):
            disparity_mat[i,j] = cp.linalg.norm(data_list[i] - data_list[j], 'fro')
    
    return disparity_mat

disparity_gpu = calculate_disparity_matrix([data1_gpu, data2_gpu])

from hyperalign_utils import calculate_disparity_matrix
disparity_cpu = calculate_disparity_matrix([data1_cpu, data2_cpu])
assert disparity_gpu == disparity_cpu, "GPU and CPU reshaped data have different results"

#%%
def define_targets(data_list, atlas, brain_mask):
    """
    Compute target time series by averaging over voxels within regions defined in an atlas,
    using a brain mask to restrict the analysis.

    Parameters
    ----------
    data_list : list or object
        A list of 2D CuPy arrays (shape: timepoints x voxels), or an object with a
        `data_list` attribute containing such arrays.
    atlas : CuPy array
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
    if atlas.ndim == 3:
        atlas = atlas.flatten()
    if brain_mask.ndim == 3:
        brain_mask = brain_mask.flatten()

    if atlas.shape != brain_mask.shape:
        raise ValueError(f"atlas and brain_mask must have the same shape, got {atlas.shape} and {brain_mask.shape}")

    # Apply mask to atlas
    atlas_masked = atlas[brain_mask == 1]

    # Get list of regions (excluding background/zero)
    regions = cp.unique(atlas_masked)
    regions = regions[regions != 0]
    if len(regions) == 0:
        raise ValueError("No valid regions found in the atlas after masking.")

    target_ts_list = []
    for data in data_list:

        timepoints, n_voxels = data.shape

        n_regions = len(regions)
        target_ts = cp.zeros((timepoints, n_regions))

        for i, region_label in enumerate(regions):
            region_voxel_indices = (atlas_masked == region_label)
            if not cp.any(region_voxel_indices):
                continue  # Skip empty regions
            region_data = data[:, region_voxel_indices]
            if region_data.ndim == 1:
                region_data = region_data[:, cp.newaxis]
            target_ts[:, i] = cp.mean(region_data, axis=1)

        target_ts_list.append(target_ts)

    return target_ts_list