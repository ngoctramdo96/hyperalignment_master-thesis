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
