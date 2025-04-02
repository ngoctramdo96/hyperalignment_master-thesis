"""
SET RADIUS=0 AND NO CORRECTION FOR SCALING OF TRANSMAT GIVE EXAMPLE OF ALGORITHM DO NOTHING
SET RADIUS TO HIGHER RESULTS GIVE BETTER RESULTS
CHA NEVER WORKS ON THIS RANDOM DATA 
"""

#%%
# LOAD MODULES #
################

from hyperalign_procrustes import procrustes_hyperalign, euclidean_normalize
from hyperalign_searchlight import *
from hyperalign_visualization import *
from hyperalign_perfmetrics import *
import numpy as np

import matplotlib.pyplot as plt
# %matplotlib inline

#%%
# CREATE SYNTHETIC DATA # 
np.random.seed(42)

# Number of timepoints and voxels
n_timepoints = 10
n_voxels = 100
image_shape=(2, 5, 10, 10)


# Create underlying patterns
t = np.linspace(0, 4*np.pi, n_timepoints)
patterns = np.zeros((n_timepoints, 10))

# Define 10 different patterns
patterns[:, 0] = np.sin(t)                    # Sine wave
patterns[:, 1] = np.cos(t)                    # Cosine wave
patterns[:, 2] = np.tanh(t)                   # Hyperbolic tangent
patterns[:, 3] = t                            # Linear
patterns[:, 4] = t**2                         # Quadratic
patterns[:, 5] = np.exp(-t/4)                 # Exponential decay
patterns[:, 6] = np.log(t + 1)                # Logarithmic
patterns[:, 7] = np.sin(t) * np.cos(t)        # Sine-cosine product
patterns[:, 8] = np.abs(t - 2*np.pi)          # V-shape
patterns[:, 9] = np.mod(t, 2)                 # Sawtooth-like

# Normalize patterns to have similar scales
patterns = (patterns - patterns.mean(axis=0)) / patterns.std(axis=0)

# Create random pattern assignments for data1 - one pattern per timepoint across all voxels
pattern_assignments1 = np.random.choice(10, n_timepoints)  # Randomly choose pattern for each timepoint
data1 = np.zeros((n_timepoints, n_voxels))
for time_idx in range(n_timepoints):
    pattern_idx = pattern_assignments1[time_idx]
    # Apply the same pattern across all voxels for this timepoint with some random scaling
    data1[time_idx, :] = patterns[time_idx, pattern_idx] * np.random.uniform(0.5, 1.5, n_voxels)

# Create random pattern assignments for data2 - independent from data1
pattern_assignments2 = np.random.choice(10, n_timepoints)  # Independent random choices
base_data2 = np.zeros((n_timepoints, n_voxels))
for time_idx in range(n_timepoints):
    pattern_idx = pattern_assignments2[time_idx]
    # Apply the same pattern across all voxels for this timepoint with some random scaling
    base_data2[time_idx, :] = patterns[time_idx, pattern_idx] * np.random.uniform(0.5, 1.5, n_voxels)

# Apply scale and shift transformations to data2
scale = 2.0
shift = 1.0
base_data2 = scale * base_data2 + shift

# Add noise to data2
noise = np.random.normal(0, 1.55, base_data2.shape)
data2 = base_data2 + noise

data_list = [data1, data2]

#%%
# IF NEED 4D input type
data_list = [data.T.reshape(image_shape) for data in data_list]

#%%

# plot voxel timeseries 
# for i in range(data1.shape[1]):
# 2D Data Plotting
# for i in range(20):
#     plt.plot(data1[:, i])
#     plt.plot(data2[:, i])
#     plt.xlabel("Time")
#     plt.title("Each line = One voxel timeseries")
# plt.show()

# # plot time points over all voxels
# for i in range(3):
#     plt.plot(data1[i, :])
#     plt.plot(data2[i, :])
#     plt.xlabel('Voxel')
#     plt.title('Each line = One time point')
# plt.show()

# 4D Data Plotting
for i in range(n_timepoints):
    plt.plot(data_list[0][:, :, :, i].flatten())
    plt.plot(data_list[1][:, :, :, i].flatten())
    plt.xlabel("Time")
    plt.title("Each line = One voxel timeseries (4D)")
plt.show()

# plot time points over all voxels (4D)
from math import prod 
n_voxels = prod(image_shape[:-1])

temp0 = data_list[0].reshape(-1, n_voxels).T
temp1= data_list[1].reshape(-1, n_voxels).T

for i in range(n_voxels):
    plt.plot(temp0[i, :])
    plt.plot(temp0[i, :])
    plt.xlabel('Voxel')
    plt.title('Each line = One time point (4D)')
plt.show()


#%%
# HYPERALIGNMENT #
hyp_method = "RHA"
normalize_method = "zscore"
ref_subject = 0
input_type_vis = "timexvoxel"
radius = 0
iterations = 3
correct_transmat=None
stride = 1


results = searchlight_hyperalign(data_list, 
                                 image_shape=image_shape, # for defining the searchlight sphere
                                 radius=radius, 
                                 hyp_method=hyp_method, 
                                 iterations=iterations, 
                                 normalize_method=normalize_method, 
                                 ref_subject=ref_subject,
                                 stride=stride,
                                 correct_transmat=correct_transmat)

#%%
plt.plot(results['initial_local_disparity'], label='initial')
plt.plot(results['final_local_disparity'], label='final')
plt.title('Local Disparity')
plt.legend()
plt.show()  

# local feature ISC for radius = 0 is none since nothing to correlate with 
plt.plot(results['initial_local_feature_isc'], label='initial')
plt.plot(results['final_local_feature_isc'], label='final')
plt.title('Local ISC')
plt.legend()
plt.show()

plt.plot(results['initial_local_tp_isc'], label='initial')
plt.plot(results['final_local_tp_isc'], label='final')
plt.title('Local ISC')
plt.legend()
plt.show()

# whole brain
# normalized_data = []
# for data in data_list:
#     if normalize_method == "euclidean":
#         data_mat_normalized = euclidean_normalize(data)
#     elif normalize_method == "zscore":
#         data_mat_normalized = zscore(data)
#     else:
#         data_mat_normalized = data
#     normalized_data.append(data_mat_normalized)

# 4D version
normalized_data = []
for data in data_list:
    data = create_data_matrix(data)
    if normalize_method == "euclidean":
        data_mat_normalized = euclidean_normalize(data)
    elif normalize_method == "zscore":
        data_mat_normalized = zscore(data)
    else:
        data_mat_normalized = data
    normalized_data.append(data_mat_normalized)

aligned_data = []
for i, data in enumerate(data_list):
    img_aligned = normalized_data[i] @ results['transformation_matrices'][i]
    aligned_data.append(img_aligned)
    
# common_model = np.mean(aligned_data, axis=0)

#%%
voxel_indices = np.random.choice(data_list[0].shape[1], 5, replace=False)
plot_aligned_signals_voxelwise(normalized_data, aligned_data, voxel_indices, input_type=input_type_vis)
plot_aligned_signals_timewise(normalized_data, aligned_data, voxel_indices, input_type=input_type_vis)
plot_aligned_matrices(normalized_data, aligned_data, input_type=input_type_vis)

disparity_matrix_before = cal_disparity_matrix(normalized_data)
disparity_matrix_after = cal_disparity_matrix(aligned_data)

feature_isc_before = cal_feature_isc(normalized_data)
feature_isc_after = cal_feature_isc(aligned_data)

timepoint_isc_before = cal_feature_isc(normalized_data)
timepoint_isc_after = cal_feature_isc(aligned_data)

plot_disparity_matrices(disparity_matrix_before, disparity_matrix_after)
plot_isc_matrices(feature_isc_before, feature_isc_after)
plot_isc_matrices(timepoint_isc_before, timepoint_isc_after)

print("Initial disparity mean:", disparity_matrix_before.mean(),    
      "Final disparity mean:", disparity_matrix_after.mean())

print("Initial feature ISC mean:", feature_isc_before.mean(),
      "Final feature ISC mean:", feature_isc_after.mean())

print("Initial timepoint ISC mean:", timepoint_isc_before.mean(),
      "Final timepoint ISC mean:", timepoint_isc_after.mean())

#%%