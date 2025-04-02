#%%
# LOAD MODULES #
################

import torch
import numpy as np
import matplotlib.pyplot as plt
from torch_hyperalign_procrustes import *
from torch_hyperalign_visualisation import *
from torch_hyperalign_perfmetrics import *
from torch_hyperalign_searchlight import *

#%%
# HYPERALIGNMENT 2 TASK DATA #
##############################

# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Number of timepoints and voxels
n_timepoints = 100
n_voxels = 50
image_shape = (2, 5, 5, 100)

# Create underlying patterns
t = torch.linspace(0, 4*np.pi, n_timepoints)
pattern1 = torch.sin(t).unsqueeze(1)
pattern2 = torch.cos(t).unsqueeze(1)

# Create subject 1 data with two clear patterns
data1 = torch.hstack([
    pattern1 * torch.rand(1, 25) * 1.0 + 0.5,  # First half responds like pattern 1
    pattern2 * torch.rand(1, 25) * 1.0 + 0.5   # Second half responds like pattern 2
])

# Create rotation matrix
theta = np.pi/2  # 90 degree rotation
scale = 2.0  # Scale up subject 2's data
shift = 1.0  # Add a constant shift

rotation = torch.tensor([[np.cos(theta), -np.sin(theta)],
                        [np.sin(theta), np.cos(theta)]], dtype=torch.float32)

# Create subject 2 data by rotating subject 1's patterns and adding noise
patterns = torch.hstack([pattern1, pattern2])  # Combine patterns
rotated_patterns = patterns @ rotation   # Apply rotation to patterns

base_data2 = torch.hstack([
    rotated_patterns[:, 0:1] * torch.rand(1, 25) * 1.0 + 0.5,  # First rotated pattern
    rotated_patterns[:, 1:2] * torch.rand(1, 25) * 1.0 + 0.5   # Second rotated pattern
])

# Apply scale and shift transformations
base_data2 = scale * base_data2 + shift

noise = torch.randn_like(base_data2) * 0.2
data2 = base_data2 + noise

# data_list = [data.T.reshape(image_shape) for data in [data1, data2]]
data_list = [data1, data2]

# Run hyperalignment
result = procrustes_hyperalign(data_list,                  # list of data matrices
                              normalize_method="euclidean",    # normalization applied to data matrices prior to alignment in a column-wise/feature-wise manner
                              hyp_method="RHA",                # alignment done directly on data matrices shape (timepoints, voxels)
                              ref_subject=0,                   # alignment reference subject index
                              device=None)                     # Use GPU if available

# Print alignment metrics
print("Initial disparity:", result['initial_disparity_mat'].mean().item())
print("Final disparity:", result['final_disparity_mat'].mean().item())
print("Initial ISC:", result['initial_tp_isc'].mean().item())
print("Final ISC:", result['final_tp_isc'].mean().item())

# Plot results
normalized_data_list = [euclidean_normalize(data1), euclidean_normalize(data2)]
aligned_data_list = result['aligned_data_list']

plot_aligned_signals_timewise(normalized_data_list, aligned_data_list, common_model=None, input_type="timexvoxel")
plot_aligned_signals_voxelwise(normalized_data_list, aligned_data_list, common_model=None, input_type="timexvoxel")
plot_aligned_matrices(normalized_data_list, aligned_data_list, common_model=None, n_voxels=50, input_type="timexvoxel")
plot_disparity_matrices(result['initial_disparity_mat'], result['final_disparity_mat'])
plot_isc_matrices(result['initial_tp_isc'], result['final_tp_isc'])

#%%

### HYPERALIGN MORE COMPLEX DATA ###

# Create synthetic test data
torch.manual_seed(42)
np.random.seed(42)

# Number of timepoints and voxels
n_timepoints = 100
n_voxels = 50

# Create underlying patterns
t = torch.linspace(0, 4*np.pi, n_timepoints)
patterns = torch.zeros((n_timepoints, 10))

# Define 10 different patterns
patterns[:, 0] = torch.sin(t)                    # Sine wave
patterns[:, 1] = torch.cos(t)                    # Cosine wave
patterns[:, 2] = torch.tanh(t)                   # Hyperbolic tangent
patterns[:, 3] = t                               # Linear
patterns[:, 4] = t**2                           # Quadratic
patterns[:, 5] = torch.exp(-t/4)                # Exponential decay
patterns[:, 6] = torch.log(t + 1)               # Logarithmic
patterns[:, 7] = torch.sin(t) * torch.cos(t)    # Sine-cosine product
patterns[:, 8] = torch.abs(t - 2*np.pi)         # V-shape
patterns[:, 9] = torch.fmod(t, 2)               # Sawtooth-like

# Normalize patterns to have similar scales
patterns = (patterns - patterns.mean(dim=0)) / patterns.std(dim=0)

# Create subject 1 data with 10 patterns (5 voxels per pattern)
data1 = torch.hstack([
    patterns[:, 0:1] * (torch.rand(1, 5) * 1.0 + 0.5),
    patterns[:, 1:2] * (torch.rand(1, 5) * 1.0 + 0.5),
    patterns[:, 2:3] * (torch.rand(1, 5) * 1.0 + 0.5),
    patterns[:, 3:4] * (torch.rand(1, 5) * 1.0 + 0.5),
    patterns[:, 4:5] * (torch.rand(1, 5) * 1.0 + 0.5),
    patterns[:, 5:6] * (torch.rand(1, 5) * 1.0 + 0.5),
    patterns[:, 6:7] * (torch.rand(1, 5) * 1.0 + 0.5),
    patterns[:, 7:8] * (torch.rand(1, 5) * 1.0 + 0.5),
    patterns[:, 8:9] * (torch.rand(1, 5) * 1.0 + 0.5),
    patterns[:, 9:10] * (torch.rand(1, 5) * 1.0 + 0.5)
])

# Create rotation matrix for 10D space (simplified to 2D rotation applied in pairs)
theta = np.pi/2  # 90 degree rotation
scale = 2.0      # Scale up subject 2's data
shift = 1.0      # Add a constant shift

rotation = torch.tensor([[np.cos(theta), -np.sin(theta)],
                        [np.sin(theta), np.cos(theta)]], dtype=torch.float32)

# Create subject 2 data by rotating pattern pairs and adding more noise
base_data2 = torch.zeros((n_timepoints, n_voxels))
for i in range(5):  # 5 pairs of patterns
    pair = patterns[:, 2*i:2*i+2] @ rotation
    base_data2[:, 10*i:10*i+5] = pair[:, 0:1] * (torch.rand(1, 5) * 1.0 + 0.5)
    base_data2[:, 10*i+5:10*i+10] = pair[:, 1:2] * (torch.rand(1, 5) * 1.0 + 0.5)

# Apply scale and shift transformations
base_data2 = scale * base_data2 + shift

# Add more noise (increased from 0.2 to 0.5 standard deviation)
noise = torch.randn_like(base_data2) * 0.15
data2 = base_data2 + noise

data_list = [data.T.reshape(image_shape) for data in [data1, data2]]

# Run hyperalignment
result = procrustes_hyperalign(data_list,                  # list of data matrices
                              normalize_method="euclidean",    # normalization applied to data matrices prior to alignment in a column-wise/feature-wise manner
                              hyp_method="RHA",                # alignment done directly on data matrices shape (timepoints, voxels)
                              ref_subject=0,                   # alignment reference subject index
                              device='cuda' if torch.cuda.is_available() else 'cpu')  # Use GPU if available

# Print alignment metrics
print("Initial disparity:", result['initial_disparity_mat'].mean().item())
print("Final disparity:", result['final_disparity_mat'].mean().item())
print("Initial ISC:", result['initial_tp_isc'].mean().item())
print("Final ISC:", result['final_tp_isc'].mean().item())

# Plot results
normalized_data_list = [euclidean_normalize(data1), euclidean_normalize(data2)]
aligned_data_list = result['aligned_data_list']

plot_aligned_signals_timewise(normalized_data_list, aligned_data_list, common_model=None, input_type="timexvoxel")
plot_aligned_matrices(normalized_data_list, aligned_data_list, common_model=None, n_voxels=50, input_type="timexvoxel")
plot_disparity_matrices(result['initial_disparity_mat'], result['final_disparity_mat'])
plot_isc_matrices(result['initial_tp_isc'], result['final_tp_isc'])

#%%
# HYPERALIGNMENT 2 CONNECTIVITY MATRICES #
##########################################

# Create synthetic 4D data with high correlation among columns
n_timepoints = 10  # Number of timepoints
n_voxels = 5      # Number of voxels in each dimension

# Create a base pattern that will be used to generate correlated data
base_pattern = torch.rand(n_timepoints, n_voxels)

# Create 4D data with high correlation among columns
data1 = torch.zeros((n_timepoints, n_voxels, n_voxels, n_timepoints))
data2 = torch.zeros((n_timepoints, n_voxels, n_voxels, n_timepoints))

for i in range(n_timepoints):
    # Create correlated data by adding small random noise to the base pattern
    noise = torch.randn(n_voxels, n_voxels) * 0.1  # Adjust noise shape to match data1 and data2
    data1[i, :, :, 0] = base_pattern[i, :] + noise  # Fill subject 1
    data2[i, :, :, 0] = base_pattern[i, :] + noise * 0.5  # Fill subject 2 with slightly less correlation

# Reshape data to 4D format
data_list = [data1, data2]

# Run hyperalignment on these matrices
result = procrustes_hyperalign(data_list,                  # list of data matrices
                              normalize_method="euclidean",    # normalization applied to data matrices prior to alignment in a column-wise/feature-wise manner
                              hyp_method="CHA",                # set RHA to skip con_matt calculation step, the actual method is therefore still CHA
                              ref_subject=0,                   # alignment reference subject index
                              device='cuda' if torch.cuda.is_available() else 'cpu')  # Use GPU if available

print("\nSimple Rotated Matrices Hyperalignment Results:")
print("Initial disparity:", result['initial_disparity_mat'].mean().item())
print("Final disparity:", result['final_disparity_mat'].mean().item())
print("Initial ISC:", result['initial_tp_isc'].mean().item())
print("Final ISC:", result['final_tp_isc'].mean().item())

# Plot aligned results
from math import prod 
data1_flat = data1.reshape(prod(data1.shape[:-1]), -1).T  # Flatten to shape (t, x*y*z)
data2_flat = data2.reshape(prod(data2.shape[:-1]), -1).T  # Flatten to shape (t, x*y*z)
normalized_data_list = [euclidean_normalize(data1_flat), euclidean_normalize(data2_flat)]

# Calculate correlation matrices
corr_matrix1 = create_conn_mat(normalized_data_list[0])
corr_matrix2 = create_conn_mat(normalized_data_list[1])
aligned_data_list = result['aligned_data_list']

plot_aligned_matrices(normalized_data_list, aligned_data_list, input_type="voxelxvoxel")
plot_disparity_matrices(result['initial_disparity_mat'], result['final_disparity_mat'])
plot_isc_matrices(result['initial_tp_isc'], result['final_tp_isc'])

#%%

#%%
# SEARCHLIGHT HYPERALIGNMENT TESTING - MULTIPLE SUBJECTS #
##########################################################

# NOTE: PERFORMANCE IS NOT AS GOOD AS RUNNING ALIGNMENT FOR THE WHOLE IN ONE STEP SINCE FAKE DATA DOES NOT REPLICATE THE ANATOMICAL STRUCTURE OF BRAIN
# LOCAL IMAGE CONTAIN DIFFERENT VOXEL AT DIFFERENT LOCATION IN THE WELL-CREATED 2D MATRICES 

hyp_method = "RHA"
normalize_method = "euclidean"
ref_subject = 0
input_type_vis = "timexvoxel"

image_shape = (2, 5, 10, 100)

# Create 2D data for 5 subjects with different rotations
data_list_2D = []
for i in range(5):
    # Create rotation matrix with different angles for each subject
    theta = np.pi/2 * i  # Rotate by different multiples of 90 degrees
    rotation = torch.tensor([[np.cos(theta), -np.sin(theta)],
                           [np.sin(theta), np.cos(theta)]], dtype=torch.float32)
    
    # Create patterns with subject-specific transformations
    patterns = torch.hstack([pattern1, pattern2])
    rotated_patterns = patterns @ rotation
    
    # Add subject-specific scaling and noise
    scale = 1.0 + 0.5 * i  # Increasing scale for each subject
    base_data = torch.hstack([
        rotated_patterns[:, 0:1] * (torch.rand(1, 50) * 0.5 + 0.5),
        rotated_patterns[:, 1:2] * (torch.rand(1, 50) * 0.5 + 0.5)
    ])
    base_data = scale * base_data
    data = base_data  # No noise for cleaner visualization
    
    data_list_2D.append(data)
    
data_list = [data.T.reshape(image_shape) for data in data_list_2D]

normalized_data = []
for data in data_list_2D:
    data_mat_normalized = euclidean_normalize(data)
    normalized_data.append(data_mat_normalized)
    
fig, axes = plt.subplots(1, 5, figsize=(15, 3))
for i, data in enumerate(normalized_data[:5]):
    axes[i].imshow(data.cpu().numpy(), aspect='auto', cmap='viridis')
    axes[i].set_title(f'Normalized Data {i+1}')
    axes[i].axis('off')
plt.tight_layout()
plt.show()
    
#%%
import random
radius = 1
output_dir = os.getcwd()

# random.shuffle(data_list)
results = searchlight_hyperalign(data_list, output_dir=output_dir,
                               radius=radius, hyp_method=hyp_method, normalize_method=normalize_method, 
                               ref_subject=ref_subject, stride=1, correct_transmat="zscore",
                               device=None)

#%%
# Load performance metrics from h5 file
import h5py
with h5py.File('performance_metrics_RHA.h5', 'r') as f:
    initial_local_disparity = torch.from_numpy(f['initial_local_disparity'][:])
    final_local_disparity = torch.from_numpy(f['final_local_disparity'][:])
    initial_local_feature_isc = torch.from_numpy(f['initial_local_feature_isc'][:]) 
    final_local_feature_isc = torch.from_numpy(f['final_local_feature_isc'][:])


plt.plot(initial_local_disparity, label='initial')
plt.plot(final_local_disparity, label='final')
plt.title('Local Disparity')
plt.legend()
plt.show()  

plt.plot('initial_local_feature_isc', label='initial')
plt.plot('final_local_feature_isc', label='final')
plt.title('Local ISC')
plt.legend()
plt.show()

#%%
subj_list = np.arange(1,6)

transmat = []
for subj in subj_list:
    with h5py.File(f'transmat_subj{subj:02d}_RHA_refsubj01.h5', 'r') as f:
        transmat.append(f['matrix'][:])


# whole brain
aligned_data = []
for i, data in enumerate(data_list):
    img_aligned = normalized_data[i] @ transmat[i]
    aligned_data.append(img_aligned)
    
# common_model = torch.mean(torch.stack(aligned_data), dim=0)

torch.manual_seed(42)
voxel_indices = torch.randint(0, data_list[0].shape[1], (5,))
plot_aligned_signals_timewise(normalized_data, aligned_data, voxel_indices, common_model=None, input_type=input_type_vis)
plot_aligned_matrices(normalized_data, aligned_data, common_model=None, input_type=input_type_vis)

disparity_matrix_before = cal_disparity_matrix(normalized_data)
disparity_matrix_after = cal_disparity_matrix(aligned_data)
isc_matrix_before = cal_isc(normalized_data, mode="timepoint")
isc_matrix_after = cal_isc(aligned_data, mode="timepoint")

plot_disparity_matrices(disparity_matrix_before, disparity_matrix_after)
plot_isc_matrices(isc_matrix_before, isc_matrix_after)

print("Initial disparity mean:", disparity_matrix_before.mean().item(), 
      "Final disparity mean:", disparity_matrix_after.mean().item())

print("Initial ISC mean:", isc_matrix_before.mean().item(),
      "Final ISC mean:", isc_matrix_after.mean().item())

#%%

