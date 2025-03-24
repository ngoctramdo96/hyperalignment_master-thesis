
#%%
# LOAD MODULES #
################

from hyperalign_procrustes import procrustes_hyperalign, euclidean_normalize
from hyperalign_searchlight import *
from hyperalign_visualization import *
from hyperalign_perfmetrics import *
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

#%%
# CREATE SYNTHETIC DATA # 
np.random.seed(42)

# Number of timepoints and voxels
n_timepoints = 10
n_voxels = 100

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

#%%
# HYPERALIGNMENT #

data_list = [data1, data2]

hyp_method = "RHA"
normalize_method = "euclidean"
ref_subject = None
input_type_vis = "timexvoxel"
radius = 4
iterations = 3

results = searchlight_hyperalign(data_list, 
                                 image_shape=(2, 5, 10, 100), # for defining the searchlight sphere
                                 radius=radius, hyp_method=hyp_method, 
                                 iterations=iterations, normalize_method=normalize_method, 
                                 ref_subject=ref_subject, stride=1, correct_transmat=None)

plt.plot(results['initial_local_disparity'], label='initial')
plt.plot(results['final_local_disparity'], label='final')
plt.title('Local Disparity')
plt.legend()
plt.show()  

plt.plot(results['initial_local_isc'], label='initial')
plt.plot(results['final_local_isc'], label='final')
plt.title('Local ISC')
plt.legend()
plt.show()

# whole brain
normalized_data = []
for data in data_list:
    data_mat_normalized = euclidean_normalize(data)
    normalized_data.append(data_mat_normalized)

aligned_data = []
for i, data in enumerate(data_list):
    img_aligned = normalized_data[i] @ results['transformation_matrices'][i]
    aligned_data.append(img_aligned)
    
# common_model = np.mean(aligned_data, axis=0)

np.random.seed(42)
voxel_indices = np.random.choice(data_list[0].shape[1], 5, replace=False)
plot_aligned_signals(normalized_data, aligned_data, voxel_indices, input_type=input_type_vis)
plot_aligned_signals_timewise(normalized_data, aligned_data, voxel_indices, input_type=input_type_vis)
plot_aligned_matrices(normalized_data, aligned_data, input_type=input_type_vis)

disparity_matrix_before = calculate_disparity_matrix(normalized_data)
disparity_matrix_after = calculate_disparity_matrix(aligned_data)
# isc_matrix_before = calculate_isc_matrix(normalized_data)
# isc_matrix_after = calculate_isc_matrix(aligned_data)

plot_disparity_matrices(disparity_matrix_before, disparity_matrix_after)
# plot_isc_matrices(isc_matrix_before, isc_matrix_after)

print("Initial disparity mean:", disparity_matrix_before.mean(), 
      "Final disparity mean:", disparity_matrix_after.mean())

# print("Initial ISC mean:", isc_matrix_before.mean(),
#       "Final ISC mean:", isc_matrix_after.mean())

#%%