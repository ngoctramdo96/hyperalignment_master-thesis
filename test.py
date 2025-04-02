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

