#%%
def create_index_mapping(mask):
    """Precomputes a mapping of old indices to new indices based on the mask."""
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

# Example usage:
mask = [0, 1, 1, 0, 0, 1, 0, 1]  # 0 = Keep, 1 = Remove

# Precompute the index mapping
index_mapping = create_index_mapping(mask)

# List of old indices to map
old_indices = [0, 1, 3, 5, 6, 7]

# Get only valid new indices

new_indices = map_indices(old_indices, index_mapping)

print("Old Indices:", old_indices)
print("Mapped New Indices:", new_indices)

#%%%
numbers = [1, 2, 3, 4, 5]

for num in numbers:
    # Step 1: Print the current number
    print(f"Processing number: {num}")
    
    # Step 2: Check if number is even
    if num % 2 != 0:  # If number is odd
        print(f"{num} is odd, skipping remaining steps")
        continue  # Skip to next number in the loop
        
    # These steps only run for even numbers
    # Step 3: Square the number
    squared = num * num
    print(f"Step 3: {num} squared is {squared}")
    
    # Step 4: Double it
    doubled = num * 2
    print(f"Step 4: {num} doubled is {doubled}")
    
    # Step 5: Add 1
    result = num + 1
    print(f"Step 5: {num} plus 1 is {result}")
    
#%%
import numpy as np
test = np.random.rand(301, 2)
np.corrcoef(test)

#%%
from scipy.sparse import csr_matrix

# Create a dense matrix
dense_matrix = [[1, 0, 0], [0, 0, 3], [4, 0, 5]]

# Convert to CSR sparse matrix
sparse_matrix_csr = csr_matrix(dense_matrix)
print(sparse_matrix_csr)

from scipy.sparse import coo_matrix

# Define the data, row indices, and column indices
data = [4, 5, 7]
row = [0, 1, 2]
col = [0, 2, 1]

# Create a sparse COO matrix
sparse_matrix_coo = coo_matrix((data, (row, col)), shape=(3, 3))
print(sparse_matrix_coo)

from scipy.sparse import csc_matrix

# Create a dense matrix
dense_matrix = [[1, 0, 0], [0, 0, 3], [4, 0, 5]]

# Convert to CSC sparse matrix
sparse_matrix_csc = csc_matrix(dense_matrix)
print(sparse_matrix_csc)

#%%
import torch
print(torch.__version__)
print(torch.cuda.is_available())  # Should return True if GPU is detected

#%%
import torch
import numpy as np
from scipy.linalg import orthogonal_procrustes
from torch_hyperalign_procrustes import torch_procrustes

# Example data
X = np.array([[1, 0], [0, 1]], dtype=np.float32)
Y = np.array([[0, 1], [-1, 0]], dtype=np.float32)  # 90° rotation + possible reflection

# SciPy
R_scipy = orthogonal_procrustes(X, Y)
print("SciPy R:\n", R_scipy)
print("SciPy det(R):", np.linalg.det(R_scipy[0]))

# PyTorch
X_torch = torch.from_numpy(X)
Y_torch = torch.from_numpy(Y)
R_torch = torch_procrustes(X_torch, Y_torch).numpy()
print("Torch R:\n", R_torch)
print("Torch det(R):", np.linalg.det(R_torch))

#%%
import numpy as np
arr = np.array([[1, 4],
                [2, 5],
                [3, 6]])
mean_axis0 = np.mean(arr, axis=0)  # [2., 5.]

import torch
tensor = torch.tensor([[1, 4],
                       [2, 5],
                       [3, 6]], dtype=torch.float)
mean_dim0 = torch.mean(tensor, dim=0)  # tensor([2., 5.])

#%%

import torch
aligned_data_list = [torch.ones(2, 3), torch.ones(2, 3) * 2, torch.ones(2, 3) * 3]
reference = torch.mean(torch.stack(aligned_data_list), dim=0)  # Shape: (2, 3), values: 2.0


import numpy as np
aligned_data_list = [np.ones((2, 3)), np.ones((2, 3)) * 2, np.ones((2, 3)) * 3]
reference = np.mean(aligned_data_list, axis=0)  # Shape: (2, 3), values: 2.0



#%%
import torch 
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

def map_indices(old_indices, index_mapping):
    """Returns the new indices for given old indices.
    
    Args:
        old_indices (torch.Tensor): Original indices
        index_mapping (torch.Tensor): Mapping tensor from create_index_mapping
        
    Returns:
        torch.Tensor: Mapped indices
    """
    return index_mapping[old_indices]

mask = torch.tensor([1, 0, 1, 1, 0, 1], dtype=torch.long)
index_mapping = create_index_mapping(mask)
print("Index Mapping:", index_mapping)


old_indices = torch.tensor([3, 5, 1])
new_indices = index_mapping[old_indices]


print(old_indices)
print(new_indices)


#%%
import numpy as np
import pandas as pd
from pingouin import partial_corr

def create_conn_mat_partial_correlation(data_4D, brain_mask=None):
    """
    Calculate partial correlation matrix between every pair of voxels,
    controlling for all other voxels.

    Args:
        data_4D (np.ndarray): 4D fMRI data (timepoints, x, y, z).
        brain_mask (np.ndarray, optional): 3D brain mask. Defaults to None.

    Returns:
        np.ndarray: Partial correlation matrix (n_voxels, n_voxels).
    """

    # Reshape data: (timepoints x voxels)
    data_matrix = data_4D.reshape(-1, data_4D.shape[3]).T.copy()
    print(data_matrix.shape)

    # Apply brain mask
    if brain_mask is not None:
        brain_mask = brain_mask.flatten().astype(bool)
        data_matrix = data_matrix[:, brain_mask]

    n_voxels = data_matrix.shape[1]
    connectivity_matrix = np.eye(n_voxels)

    df = pd.DataFrame(data_matrix)
    print(df)

    # Compute partial correlations pairwise
    for i in range(n_voxels):
        for j in range(i+1, n_voxels):
            covar = list(df.columns.drop([i, j]))  # Control for all other voxels
            r = partial_corr(data=df, x=i, y=j, covar=covar)['r'].values[0]
            connectivity_matrix[i, j] = r
            connectivity_matrix[j, i] = r  # Symmetry

    return connectivity_matrix


#%% Test Example
n_timepoints = 10
data_shape = (2, 2, 2)
np.random.seed(42)
synthetic_data_4D = np.random.rand(*data_shape, n_timepoints)

brain_mask_3D = np.zeros(data_shape, dtype=bool)
brain_mask_3D[0, 0, 0] = True
brain_mask_3D[1, 1, 1] = True
brain_mask_3D[0, 1, 0] = True

print("--- Partial Correlation Matrix ---")
conn_mat = create_conn_mat_partial_correlation(synthetic_data_4D, brain_mask=None)
print("Shape:", conn_mat.shape)
print(conn_mat)


#%%
import numpy as np

# Example matrix
X = np.random.rand(5, 3)

# SVD of X
U, S, Vt = np.linalg.svd(X)

# Let's print the original singular values
print("Original singular values:", S)

# Clipping the singular values (only those < 1e-5 will be clipped)
S_clipped = np.clip(S, 1e-5, None)

# Print the clipped singular values
print("Clipped singular values:", S_clipped)

# Reconstructing the diagonal matrix with clipped singular values
Sigma_clipped = np.diag(S_clipped)

# The clipped Sigma matrix now has diagonal elements clipped if they were too small
print("Clipped Sigma (diagonal only):\n", Sigma_clipped)


#%%
import numpy as np

# Example matrix A (20x10)
A = np.random.rand(5, 3)

# Perform SVD on A
U, S, Vt = np.linalg.svd(A)

# Choose the number of components to keep (e.g., k=1)
k = 2

# Truncate the SVD components
U_k = U[:, :k]        # First k columns of U (20x1)
S_k = np.diag(S[:k])   # First k singular values (1x1)
Vt_k = Vt[:k, :]      # First k rows of Vt (1x10)

# Reconstruct the matrix A_k (rank-k approximation)
A_k_reconstructed = np.dot(U_k, np.dot(S_k, Vt_k))

print("Original matrix shape:", A.shape)
print("Reconstructed matrix shape:", A_k_reconstructed.shape)

#%%
import numpy as np

# Let's say we have 2 subjects, each with 5 timepoints and 4 voxels
# normalized_data_list is a list of arrays: [timepoints × voxels]
normalized_data_list = [
    np.array([
        [1, 2, 3, 4],
        [2, 3, 4, 5],
        [3, 4, 5, 6],
        [4, 5, 6, 7],
        [5, 6, 7, 8],
    ]),
    np.array([
        [8, 7, 6, 5],
        [7, 6, 5, 4],
        [6, 5, 4, 3],
        [5, 4, 3, 2],
        [4, 3, 2, 1],
    ])
]

sl_center = 0  # Let's pick voxel 0 as the center

# Apply your loop
# for subj_idx, data in enumerate(normalized_data_list):
subj_idx = 0
data = normalized_data_list[0]
print(subj_idx)
center_ts = data[:, sl_center]  # time series of center voxel
print(center_ts.shape)
print(center_ts)
corr_vector = [np.corrcoef(center_ts, data[:, i])[0, 1] for i in range(data.shape[1])] # correlations with all other voxels
print(corr_vector)
normalized_data_list[subj_idx] = corr_vector

# Print the results
# for i, corr in enumerate(normalized_data_list):
#     print(f"Subject {i} correlation vector with center voxel:")
#     print(corr)


#%%
# Generate synthetic data with correlated voxels
import numpy as np
n_timepoints = 20
n_voxels = 10

# Generate base random data for first voxel
base_timeseries = np.random.randn(n_timepoints)

# Initialize array to store all voxel timeseries
synthetic_data = np.zeros((n_timepoints, n_voxels))
synthetic_data[:, 0] = base_timeseries

# Generate correlated timeseries for other voxels
for i in range(1, n_voxels):
    # Generate random correlation between 0.1 and 0.3
    target_corr = np.random.uniform(0.1, 0.3)
    
    # Generate new random data
    new_ts = np.random.randn(n_timepoints)
    
    # Calculate the required mixing to achieve target correlation
    current_corr = np.corrcoef(base_timeseries, new_ts)[0,1]
    # Ensure we don't get NaN from sqrt of negative number
    corr_diff = max(target_corr - current_corr, 0)
    required_alpha = np.sqrt(corr_diff/(1 - current_corr + 1e-10))
    
    # Mix the signals to achieve desired correlation
    correlated_ts = (required_alpha * base_timeseries + 
                    np.sqrt(1 - required_alpha**2) * new_ts)
    
    synthetic_data[:, i] = correlated_ts

# Verify correlations
corr_matrix = np.corrcoef(synthetic_data, rowvar=False)
print("Correlation matrix of synthetic data:")
print(corr_matrix)

# Create target data by applying a single random rotation to the entire matrix
theta = np.random.uniform(0, 2*np.pi)  # Random rotation angle between 0 and 2π
rotation_matrix = np.array([[np.cos(theta), -np.sin(theta)],
                          [np.sin(theta), np.cos(theta)]])

# Extend rotation matrix to handle all dimensions
full_rotation = np.eye(n_voxels)
for i in range(0, n_voxels-1, 2):
    full_rotation[i:i+2, i:i+2] = rotation_matrix

# Apply rotation to create target data
target_data = np.dot(synthetic_data, full_rotation)

# Add small noise to make it more realistic
noise_level = 100
noise = np.random.normal(0, noise_level, target_data.shape)
target_data += noise

# Verify correlations
target_corr_matrix = np.corrcoef(target_data, rowvar=False)
print("\nCorrelation matrix of target data (rotated version of synthetic):")
print(target_corr_matrix)

# Calculate columnwise correlations between synthetic and target data
columnwise_corr = [np.corrcoef(synthetic_data[:,i], target_data[:,i])[0,1] 
                  for i in range(n_voxels)]
print("\nColumnwise correlations between synthetic and target data:")
print(columnwise_corr)
print("\nMean columnwise correlation:", np.mean(columnwise_corr))

columnwise_corr = [np.corrcoef(corr_matrix[:,i], target_corr_matrix[:,i])[0,1] 
                  for i in range(n_voxels)]
print("\nColumnwise correlations between synthetic and target con mat:")
print(columnwise_corr)
print("\nMean columnwise correlation:", np.mean(columnwise_corr))


#%%
from hyperalign_procrustes import zscore, cal_procrustes_transmat, cal_isc, cal_disparity_matrix, create_conn_mat
# from hyperalign_searchlight import *

def procrustes_hyperalign(data_list,  hyp_method = "RHA", ref_subject=None):
    """
    Performs Procrustes hyperalignment between multiple fMRI data matrices.
    
    Args:
        data_list (list of np.ndarray): List of fMRI data matrices of shape (timepoints, voxels) or 4D (x,y,z,t)
        normalize_method (str): The method to use for normalization the input data. Either "euclidean" or "zscore" or None
        hyp_method (str): The method to use for hyperalignment. Either "RHA" for response-based hyperalignment or "CHA" for connectivity-based hyperalignment
        ref_subject (int): The index of the reference subject, if None, align to common model, index starts from 0
    Returns:
        dict containing:
            aligned_data_list (list of np.ndarray): List of aligned data matrices
            transformation_matrices (list of np.ndarray): List of orthogonal transformation matrices
            common_model (np.ndarray): The mean of all aligned data, equal the reference subject's data if ref_subject is not None
            initial_disparity_mat (np.ndarray): Matrix of initial disparities between all pairs of subjects
            final_disparity_mat (np.ndarray): Matrix of final disparities between all pairs of subjects
            initial_feature_isc (np.ndarray): Matrix of initial feature ISCs between all pairs of subjects
            final_feature_isc (np.ndarray): Matrix of final feature ISCs between all pairs of subjects
            'initial_tp_isc': Matrix of initial timepoint ISCs between all pairs of subjects
            'final_tp_isc': Matrix of initial timepoint ISCs between all pairs of subjects
    """
    
    # TRANSFORM 4D NUMPY DATA TO 2D NUMPY ARRAY 
    if len(data_list[0].shape) == 4:
        for i in range(len(data_list)):
            data_list[i] = create_data_matrix(data_list[i])
    
    # NORMALIZE THE DATA MATRICES
    """
    Without column-wise /feature-wise normalization, voxels with larger signals 
    (e.g., higher variance) would disproportionately influence the optimization, 
    leading to an Ri that prioritizes aligning those voxels at the expense of others.
    """
    normalized_data_list = [zscore(data) for data in data_list]
    del data_list 
    
    # CREATE CONNECTIVITY MATRICES IF CHA IS USED
    if hyp_method == "CHA":
        normalized_data_list = [create_conn_mat(data) for data in normalized_data_list]
        # normalized_data_list = [create_conn_mat_partial_correlation(data) for data in normalized_data_list]
    
    # HYPERALIGNMENT TO COMMON MODEL
    if ref_subject is None:
        
        # FIRST ITERATION: Iteratively align each subject to mean of previously aligned data
        aligned_data_list = [normalized_data_list[0]] 
        for data in normalized_data_list[1:]:
            reference = np.mean(aligned_data_list, axis=0)
            R, _ = cal_procrustes_transmat(data, reference)
            aligned_data_list.append(data @ R)
            
        # SUBSEQUENT ITERATIONS: Refine alignment by aligning each subject to the mean of all previously aligned data
        transformation_matrices = []
        for iter in range(2):
            reference = np.mean(aligned_data_list, axis=0)
            aligned_data_list = []
            for data in normalized_data_list:
                R, _ = cal_procrustes_transmat(data, reference)
                aligned_data_list.append(data @ R)
                
                #Store transformation matrix if last iteration
                if iter == 1:  
                    transformation_matrices.append(R)
        
        # COMMON MODEL as the last iteration's reference
        common_model = reference
    
    # HYPERALIGNMENT TO A SPECIFIC SUBJECT: no iteration needed
    elif ref_subject is not None:
        reference = normalized_data_list[ref_subject]
        aligned_data_list = []
        transformation_matrices = []

        
        for i, data in enumerate(normalized_data_list):
            R = cal_procrustes_transmat(data, reference)
            aligned_data_list.append(data @ R)
            transformation_matrices.append(R)

        # aligned_data_list[ref_subject]  = normalized_data_list[ref_subject]
        
        # COMMON MODEL as the reference subject's data
        common_model = reference 
        
        
    # CALCULATE PERFORMANCE METRICS
    initial_feature_isc = cal_isc(normalized_data_list, isc_type="feature")
    final_feature_isc = cal_isc(aligned_data_list, isc_type="feature")
    
    initial_tp_isc = cal_isc(normalized_data_list, isc_type="timepoint")
    final_tp_isc = cal_isc(aligned_data_list, isc_type="timepoint")
    
    initial_disparity_mat = cal_disparity_matrix(normalized_data_list)   
    final_disparity_mat = cal_disparity_matrix(aligned_data_list)
    
    return {
        'aligned_data_list': aligned_data_list,
        'transformation_matrices': transformation_matrices,
        'common_model': common_model,
        'initial_disparity_mat': initial_disparity_mat,
        'final_disparity_mat': final_disparity_mat,
        'initial_feature_isc': initial_feature_isc,
        'final_feature_isc': final_feature_isc,
        'initial_tp_isc': initial_tp_isc,
        'final_tp_isc': final_tp_isc,
    }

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
    n_voxels = data_list[0].shape[1]
        
    ### SET UP TRANSFORMATION MATRICES STORAGE ###
    transformation_matrices = [np.eye(n_voxels) for _ in range(n_subjects)]
    # count_matrices = [np.zeros((n_voxels, n_voxels)) for _ in range(n_subjects)]
    
    ### SET UP PERFORMANCE METRICS STORAGE ###
    initial_local_disparity = []
    final_local_disparity = []
    initial_local_feature_isc = []
    final_local_feature_isc = []
    initial_local_tp_isc = []
    final_local_tp_isc = []
    
    ### SEARCHLIGHT ALIGNMENT ###
            
    # hyperalign each searchlight
    for center in np.arange(0, n_voxels, stride):
        print(center)
        fr = center - radius
        to = center + radius
        if fr <0:
            fr =0
        if to > n_voxels:
            to = n_voxels -1 

        local_image_data = [data_list[0][:, fr:to], data_list[1][:, fr:to]]

        if local_image_data[0].shape[1] == 1:
            continue

        # perform local hyperalignment
        local_results = procrustes_hyperalign(
            local_image_data,
            hyp_method=hyp_method,
            ref_subject=ref_subject        
        )
        
        # update the whole brain transformation matrices by adding the local transformation matrices at the corresponding voxel locations
        for subj in range(n_subjects):
            for i, idx in enumerate(range(fr, to)):
                for j, jdx in enumerate(range(fr, to)):
                    transformation_matrices[subj][idx, jdx] += local_results['transformation_matrices'][subj][i, j]
                    # count_matrices[subj][idx, jdx] += 1

        # store performance metrics
        mask = ~np.eye(local_results['initial_disparity_mat'].shape[0], dtype=bool)
        initial_local_disparity.append(local_results['initial_disparity_mat'][mask].mean())
        final_local_disparity.append(local_results['final_disparity_mat'][mask].mean())

        mask = ~np.eye(local_results['initial_feature_isc'].shape[0], dtype=bool)  # False on diagonal, True elsewhere
        initial_local_feature_isc.append(local_results['initial_feature_isc'][mask].mean())
        final_local_feature_isc.append(local_results['final_feature_isc'][mask].mean())

        mask = ~np.eye(local_results['initial_tp_isc'].shape[0], dtype=bool)
        initial_local_tp_isc.append(local_results['initial_tp_isc'][mask].mean())
        final_local_tp_isc.append(local_results['final_tp_isc'][mask].mean())
        
    
    ### NORMALIZE TRANSFORMATION MATRICES ###
    # if correct_transmat == "zscore":
    #     for subj in range(n_subjects):
    #         transformation_matrices[subj] = zscore(transformation_matrices[subj], axis=0)

    return transformation_matrices

results = procrustes_hyperalign([synthetic_data, target_data], hyp_method="CHA", ref_subject=0)
results_sl = searchlight_hyperalign([synthetic_data, target_data], hyp_method="CHA", ref_subject=0,
                                    radius=1, stride=15, brain_mask=None, correct_transmat="zscore",
                                    output_dir=None)
                                    
#%%
results.keys()

# Calculate columnwise correlations between aligned data
aligned_data = results['aligned_data_list']
aligned_columnwise_corr = [np.corrcoef(aligned_data[0][:,i], aligned_data[1][:,i])[0,1] 
                         for i in range(aligned_data[0].shape[1])]

print("\nColumnwise correlations between aligned data:")
print(aligned_columnwise_corr)
print("\nMean columnwise correlation after alignment:", np.nanmean(aligned_columnwise_corr))

#%%

# Create connectivity matrices
synthetic_conn = np.corrcoef(synthetic_data, rowvar=False)
target_conn = np.corrcoef(target_data, rowvar=False)

# Apply transformation matrix from searchlight results to connectivity matrix
aligned = target_conn @ results_sl[1]

# Calculate columnwise correlations between synthetic and aligned connectivity matrices
conn_columnwise_corr = [np.corrcoef(synthetic_conn[:,i], aligned[:,i])[0,1] 
                       for i in range(synthetic_conn.shape[1])]

print("\nColumnwise correlations between connectivity matrices:")
print(conn_columnwise_corr)
print("\nMean columnwise correlation:", np.mean(conn_columnwise_corr))

#%%
import numpy as np 
for i in range(4,4):
    print(i)

#%%

def define_targets(data, atlas):
    """
    Create target time series by averaging voxels within each region defined in atlas.
    
    Args:
        data (np.ndarray): Data matrix of shape (timepoints, voxels)
        atlas (np.ndarray): Atlas array of shape (x, y, z) containing integer region labels
        
    Returns:
        np.ndarray: Matrix of shape (timepoints, n_regions) containing averaged time series for each region
    """
    # Reshape 3D atlas to 1D array
    atlas_flat = atlas.reshape(-1)
    
    # Get number of unique regions (excluding 0/background)
    regions = np.unique(atlas_flat)
    regions = regions[regions != 0]  # Remove 0/background
    n_regions = len(regions)
    
    # Initialize output matrix
    target_ts = np.zeros((data.shape[0], n_regions))
    
    # For each region, calculate mean time series
    for i, region in enumerate(regions):
        region_mask = (atlas_flat == region)
        if np.sum(region_mask) > 0:  # Check if region has any voxels
            target_ts[:, i] = np.mean(data[:, region_mask], axis=1)
            
    return target_ts

#%%
import numpy as np
# Create fake data for testing define_targets function
n_timepoints = 100
n_voxels = 1000  # Total voxels (10x10x10 cube)
fake_data = np.random.randn(n_timepoints, n_voxels)  # Random time series data

# Create a simple 3D atlas with 4 regions (10x10x10 cube)
atlas_shape = (10, 10, 10)
fake_atlas = np.zeros(atlas_shape)

# Create 4 distinct regions in different corners of the cube
fake_atlas[0:3, 0:3, 0:3] = 1  # Region 1 in one corner
fake_atlas[5:10, 0:5, 0:5] = 2  # Region 2 in another corner
fake_atlas[0:5, 5:10, 5:10] = 3  # Region 3 in another corner
fake_atlas[5:10, 5:10, 5:10] = 4  # Region 4 in another corner

# Test the function
target_timeseries = define_targets(fake_data, fake_atlas)

print("Shape of target timeseries:", target_timeseries.shape)
print("Expected shape: ({} timepoints, {} regions)".format(n_timepoints, 4))

# Verify that each region has distinct time series
print("\nCorrelation between region time series:")
corr_matrix = np.corrcoef(target_timeseries.T)
print(corr_matrix)


#%%
import numpy as np

def create_conn_mat(data, targets=None):
    """
    Calculates a correlation matrix.

    If targets is None, calculates the voxel-to-voxel correlation matrix.
    If targets is provided, calculates the target-to-voxel correlation matrix.

    Args:
        data (np.ndarray): Data matrix of shape (timepoints, voxels).
                           Represents the timeseries for each voxel.
        targets (np.ndarray, optional): Target matrix of shape (timepoints, num_targets).
                                        Represents the timeseries for each target.
                                        Defaults to None.

    Returns:
        np.ndarray:
            - If targets is None: A correlation matrix of shape (voxels, voxels).
            - If targets is provided: A correlation matrix of shape (num_targets, voxels),
              where conn_mat[i, j] is the correlation between the i-th target
              and the j-th voxel.
    """
    # Input validation for data
    if np.any(np.isnan(data)):
        raise ValueError("Input 'data' contains NaN values. Please clean the data before proceeding.")

    num_timepoints_data, num_voxels = data.shape

    if targets is None:
        # --- Voxel-to-Voxel Correlation ---
        conn_mat = np.corrcoef(data, rowvar=False)
        # Handle potential NaN values resulting from columns with zero variance
        conn_mat = np.nan_to_num(conn_mat, nan=0.0)
        np.fill_diagonal(conn_mat, 1.0)

    else:
        # --- Target-to-Voxel Correlation ---
        if targets.ndim == 1:
            targets = targets.reshape(-1, 1)

        num_timepoints_targets, num_targets = targets.shape

        # Check for matching timepoints dimension
        if num_timepoints_data != num_timepoints_targets:
            raise ValueError(f"Data ({num_timepoints_data} timepoints) and targets ({num_timepoints_targets} timepoints) must have the same number of timepoints.")

        # Calculate the full correlation matrix between targets and data columns
        # Structure of the full correlation matrix:
        # [[ Target-Target Corr,  Target-Voxel Corr ],
        #  [ Voxel-Target Corr,   Voxel-Voxel Corr  ]]
        conn_mat = np.corrcoef(targets, data, rowvar=False)[:num_targets, num_targets:]
        conn_mat = np.nan_to_num(conn_mat, nan=0.0)

    return conn_mat

# --- Example Usage ---
# Sample data
timepoints = 100
num_voxels = 50
num_targets = 5

# Generate random data and targets
np.random.seed(42) # for reproducibility
data_matrix = np.random.randn(timepoints, num_voxels)
target_matrix = np.random.randn(timepoints, num_targets)

# Add some correlation structure for demonstration (optional)
data_matrix[:, 0] = target_matrix[:, 0] * 0.8 + np.random.randn(timepoints) * 0.2
data_matrix[:, 10] = target_matrix[:, 1] * -0.6 + np.random.randn(timepoints) * 0.4

# --- Case 1: Voxel-to-Voxel correlation ---
try:
    voxel_corr_matrix = create_conn_mat(data_matrix, targets=None)
    print("--- Voxel-to-Voxel Correlation ---")
    print(f"Data shape: {data_matrix.shape}")
    print(f"Output correlation matrix shape: {voxel_corr_matrix.shape}") # Should be (voxels, voxels) -> (50, 50)
    # print("Sample correlations (first 5x5):\n", voxel_corr_matrix[:5, :5])
    print("-" * 30)
except ValueError as e:
    print(f"Error calculating voxel-voxel correlation: {e}")


# --- Case 2: Target-to-Voxel correlation ---
try:
    target_voxel_corr_matrix = create_conn_mat(data_matrix, targets=target_matrix)
    print("--- Target-to-Voxel Correlation ---")
    print(f"Data shape: {data_matrix.shape}")
    print(f"Targets shape: {target_matrix.shape}")
    print(f"Output correlation matrix shape: {target_voxel_corr_matrix.shape}") # Should be (num_targets, voxels) -> (5, 50)
    # print("Sample correlations (first 2 targets, first 5 voxels):\n", target_voxel_corr_matrix[:2, :5])
    print("-" * 30)
except ValueError as e:
    print(f"Error calculating target-voxel correlation: {e}")

# --- Case 3: Single Target ---
try:
    single_target = target_matrix[:, 0] # Get the first target as a 1D array
    print(f"Single target shape (original): {single_target.shape}")
    single_target_corr_matrix = create_conn_mat(data_matrix, targets=single_target)
    print("--- Single Target-to-Voxel Correlation ---")
    print(f"Data shape: {data_matrix.shape}")
    print(f"Single Target shape (input): {single_target.shape}") # Should be (timepoints,)
    print(f"Output correlation matrix shape: {single_target_corr_matrix.shape}") # Should be (1, voxels) -> (1, 50)
    # print("Sample correlations (first 5 voxels):\n", single_target_corr_matrix[0, :5])
    print("-" * 30)
except ValueError as e:
    print(f"Error calculating single target-voxel correlation: {e}")

# --- Case 4: Mismatched timepoints (should raise ValueError) ---
try:
    mismatched_targets = np.random.randn(timepoints - 10, num_targets)
    print("--- Mismatched Timepoints Test ---")
    create_conn_mat(data_matrix, targets=mismatched_targets)
except ValueError as e:
    print(f"Successfully caught expected error: {e}")
    print("-" * 30)

# --- Case 5: Data with NaNs (should raise ValueError) ---
try:
    data_with_nan = data_matrix.copy()
    data_with_nan[10, 5] = np.nan # Introduce a NaN
    print("--- Data with NaN Test ---")
    create_conn_mat(data_with_nan, targets=target_matrix)
except ValueError as e:
    print(f"Successfully caught expected error: {e}")
    print("-" * 30)


#%%

import os
import sys
import numpy as np
import h5py
import scipy.io as spio
import nibabel as nib

import argparse
parser = argparse.ArgumentParser(description='Argument Parser')
parser.add_argument("-sub", "--sub",help="Subject Number",default=1)
args = parser.parse_args()
sub=int(args.sub)
assert sub in [1,2,5,7]

def loadmat(filename):
    '''
    this function should be called instead of direct spio.loadmat
    as it cures the problem of not properly recovering python dictionaries
    from mat files. It calls the function check keys to cure all entries
    which are still mat-objects
    '''
    def _check_keys(d):
        '''
        checks if entries in dictionary are mat-objects. If yes
        todict is called to change them to nested dictionaries
        '''
        for key in d:
            if isinstance(d[key], spio.matlab.mio5_params.mat_struct):
                d[key] = _todict(d[key])
        return d

    def _todict(matobj):
        '''
        A recursive function which constructs from matobjects nested dictionaries
        '''
        d = {}
        for strg in matobj._fieldnames:
            elem = matobj.__dict__[strg]
            if isinstance(elem, spio.matlab.mio5_params.mat_struct):
                d[strg] = _todict(elem)
            elif isinstance(elem, np.ndarray):
                d[strg] = _tolist(elem)
            else:
                d[strg] = elem
        return d

    def _tolist(ndarray):
        '''
        A recursive function which constructs lists from cellarrays
        (which are loaded as numpy ndarrays), recursing into the elements
        if they contain matobjects.
        '''
        elem_list = []
        for sub_elem in ndarray:
            if isinstance(sub_elem, spio.matlab.mio5_params.mat_struct):
                elem_list.append(_todict(sub_elem))
            elif isinstance(sub_elem, np.ndarray):
                elem_list.append(_tolist(sub_elem))
            else:
                elem_list.append(sub_elem)
        return elem_list
    data = spio.loadmat(filename, struct_as_record=False, squeeze_me=True)
    return _check_keys(data)

#%%
stim_order_f = 'Users/Tram/Desktop/hyperalignment_rfmri/nsd_expdesign.mat'
stim_order = loadmat(stim_order_f)

#%%
from scipy.io import loadmat

file_path = r'C:\Users\Tram\Desktop\hyperalignment_rfmri\nsd_expdesign.mat'
mat_data = loadmat(file_path)

# To see the keys in the file
print(mat_data.keys())

from scipy.io import loadmat

file_path = r'C:\Users\Tram\Desktop\hyperalignment_rfmri\nsd_expdesign.mat'
mat_data = loadmat(file_path)

# Filter out the meta keys that scipy adds
for key in mat_data:
    if not key.startswith('__'):
        print(f"Key: {key}")
        print(f"Value:\n{mat_data[key]}\n")

#%%
sub = 1
stim_order = mat_data
num_trials = 37*750
for idx in range(num_trials):
    ''' nsdId as in design csv files'''
    nsdId = stim_order['subjectim'][sub-1, stim_order['masterordering'][idx] - 1] - 1