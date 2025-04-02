
#%%
# LOAD MODULES #
################

from hyperalign_procrustes import procrustes_hyperalign, euclidean_normalize, create_conn_mat
from hyperalign_searchlight import *
from hyperalign_visualization import *
from hyperalign_perfmetrics import *
import numpy as np
import matplotlib.pyplot as plt
# %matplotlib inline

#%%
# HYPERALIGNMENT 2 TASK DATA #
##############################

# Create synthetic test data
np.random.seed(42)

# Number of timepoints and voxels
n_timepoints = 100
n_voxels = 50
image_shape = (2, 5, 10, 100)

# Create underlying patterns
t = np.linspace(0, 4*np.pi, n_timepoints)
pattern1 = np.sin(t)[:, np.newaxis]
pattern2 = np.cos(t)[:, np.newaxis]

# Create subject 1 data with two clear patterns
data1 = np.hstack([
    pattern1 * np.random.uniform(0.5, 1.5, (1, 25)),  # First half responds like pattern 1
    pattern2 * np.random.uniform(0.5, 1.5, (1, 25))   # Second half responds like pattern 2
])

# Create rotation matrix
theta = np.pi/2  # 90 degree rotation
scale = 2.0  # Scale up subject 2's data
shift = 1.0  # Add a constant shift

rotation = np.array([[np.cos(theta), -np.sin(theta)],
                    [np.sin(theta), np.cos(theta)]])

# Create subject 2 data by rotating subject 1's patterns and adding noise
patterns = np.hstack([pattern1, pattern2])  # Combine patterns
rotated_patterns = patterns @ rotation   # Apply rotation to patterns

base_data2 = np.hstack([
    rotated_patterns[:, 0:1] * np.random.uniform(0.5, 1.5, (1, 25)),  # First rotated pattern
    rotated_patterns[:, 1:2] * np.random.uniform(0.5, 1.5, (1, 25))   # Second rotated pattern
])

# Apply scale and shift transformations
base_data2 = scale * base_data2 + shift

noise = np.random.normal(0, 0.2, base_data2.shape)
data2 = base_data2 + noise

data_list = [data.T.reshape(image_shape) for data in [data1, data2]]


# Run hyperalignment
result = procrustes_hyperalign(data_list,                  # list of data matrices
                               normalize_method="euclidean",    # normalization applied to data matrices prior to alignment in a column-wise/feature-wise manner
                               hyp_method="RHA",                # alignment done directly on data matrices shape (timepoints, voxels)
                               ref_subject=0)                   # alignment reference subject index

# Print alignment metrics
print("Initial disparity:", result['initial_disparity_mat'].mean())
print("Final disparity:", result['final_disparity_mat'].mean())
print("Initial ISC:", result['initial_tp_isc'].mean())
print("Final ISC:", result['final_tp_isc'].mean())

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
import numpy as np

# Create synthetic test data
np.random.seed(42)

# Number of timepoints and voxels
n_timepoints = 100
n_voxels = 50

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

# Create subject 1 data with 10 patterns (5 voxels per pattern)
data1 = np.hstack([
    patterns[:, 0:1] * np.random.uniform(0.5, 1.5, (1, 5)),
    patterns[:, 1:2] * np.random.uniform(0.5, 1.5, (1, 5)),
    patterns[:, 2:3] * np.random.uniform(0.5, 1.5, (1, 5)),
    patterns[:, 3:4] * np.random.uniform(0.5, 1.5, (1, 5)),
    patterns[:, 4:5] * np.random.uniform(0.5, 1.5, (1, 5)),
    patterns[:, 5:6] * np.random.uniform(0.5, 1.5, (1, 5)),
    patterns[:, 6:7] * np.random.uniform(0.5, 1.5, (1, 5)),
    patterns[:, 7:8] * np.random.uniform(0.5, 1.5, (1, 5)),
    patterns[:, 8:9] * np.random.uniform(0.5, 1.5, (1, 5)),
    patterns[:, 9:10] * np.random.uniform(0.5, 1.5, (1, 5))
])

# Create rotation matrix for 10D space (simplified to 2D rotation applied in pairs)
theta = np.pi/2  # 90 degree rotation
scale = 2.0      # Scale up subject 2's data
shift = 1.0      # Add a constant shift

rotation = np.array([[np.cos(theta), -np.sin(theta)],
                    [np.sin(theta), np.cos(theta)]])

# Create subject 2 data by rotating pattern pairs and adding more noise
base_data2 = np.zeros((n_timepoints, n_voxels))
for i in range(5):  # 5 pairs of patterns
    pair = patterns[:, 2*i:2*i+2] @ rotation
    base_data2[:, 10*i:10*i+5] = pair[:, 0:1] * np.random.uniform(0.5, 1.5, (1, 5))
    base_data2[:, 10*i+5:10*i+10] = pair[:, 1:2] * np.random.uniform(0.5, 1.5, (1, 5))

# Apply scale and shift transformations
base_data2 = scale * base_data2 + shift

# Add more noise (increased from 0.2 to 0.5 standard deviation)
noise = np.random.normal(0, 0.15, base_data2.shape)
data2 = base_data2 + noise

for i in range(data2.shape[1]):
    plt.plot(data1[:, i])
    plt.plot(data2[:, i])
    # plt.show()
    
data_list = [data.T.reshape(image_shape) for data in [data1, data2]]

# Run hyperalignment
result = procrustes_hyperalign(data_list,                  # list of data matrices
                               normalize_method="euclidean",    # normalization applied to data matrices prior to alignment in a column-wise/feature-wise manner
                               hyp_method="RHA",                # alignment done directly on data matrices shape (timepoints, voxels)
                               ref_subject=0)                   # alignment reference subject index

# Print alignment metrics
print("Initial disparity:", result['initial_disparity_mat'].mean())
print("Final disparity:", result['final_disparity_mat'].mean())
print("Initial ISC:", result['initial_tp_isc'].mean())
print("Final ISC:", result['final_tp_isc'].mean())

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
base_pattern = np.random.rand(n_timepoints, n_voxels)

# Create 4D data with high correlation among columns
data1 = np.zeros((n_timepoints, n_voxels, n_voxels, n_timepoints))
data2 = np.zeros((n_timepoints, n_voxels, n_voxels, n_timepoints))

for i in range(n_timepoints):
    # Create correlated data by adding small random noise to the base pattern
    noise = np.random.normal(0, 0.1, (n_voxels, n_voxels))  # Adjust noise shape to match data1 and data2
    data1[i, :, :, 0] = base_pattern[i, :] + noise  # Fill subject 1
    data2[i, :, :, 0] = base_pattern[i, :] + noise * 0.5  # Fill subject 2 with slightly less correlation

# Reshape data to 4D format
data_list = [data1, data2]

# Run hyperalignment on these matrices
result = procrustes_hyperalign(data_list,                  # list of data matrices
                               normalize_method="euclidean",    # normalization applied to data matrices prior to alignment in a column-wise/feature-wise manner
                               hyp_method="CHA",                # set RHA to skip con_matt calculation step, the actual method is therefore still CHA
                               ref_subject=0)                   # alignment reference subject index

print("\nSimple Rotated Matrices Hyperalignment Results:")
print("Initial disparity:", result['initial_disparity_mat'].mean())
print("Final disparity:", result['final_disparity_mat'].mean())
print("Initial ISC:", result['initial_tp_isc'].mean())
print("Final ISC:", result['final_tp_isc'].mean())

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
# APPLY TRANSFORMATION MATRIX FROM RESTING TO TASK DATA #
#########################################################



# Create synthetic test data
# Number of timepoints and voxels
n_timepoints = 100
n_voxels = 50
image_shape=(2,5,5,100)

# Create underlying patterns
t = np.linspace(0, 4*np.pi, n_timepoints)
pattern1 = np.sin(t)[:, np.newaxis]
pattern2 = np.cos(t)[:, np.newaxis]

# Create subject 1 data with two clear patterns
data0 = np.hstack([
    pattern1 * np.random.uniform(0.5, 1.5, (1, 25)),  # First half responds like pattern 1
    pattern2 * np.random.uniform(0.5, 1.5, (1, 25))   # Second half responds like pattern 2
])

# Create rotation matrix
theta = np.pi/2  # 90 degree rotation instead of 45
scale = 2.0  # Scale up subject 2's data
shift = 1.0  # Add a constant shift

rotation = np.array([[np.cos(theta), -np.sin(theta)],
                    [np.sin(theta), np.cos(theta)]])

# Create subject 2 data by rotating subject 1's patterns and adding noise
patterns = np.hstack([pattern1, pattern2])  # Combine patterns
rotated_patterns = patterns @ rotation   # Apply rotation to patterns

base_data1 = np.hstack([
    rotated_patterns[:, 0:1] * np.random.uniform(0.5, 1.5, (1, 25)),  # First rotated pattern
    rotated_patterns[:, 1:2] * np.random.uniform(0.5, 1.5, (1, 25))   # Second rotated pattern
])

# Apply scale and shift transformations
base_data1 = scale * base_data1 + shift

noise = np.random.normal(0, 0.2, base_data1.shape)
data1 = base_data1 + noise

data_list = [data.T.reshape(image_shape) for data in [data0, data1]]

# Run hyperalignment 
# Fake data so it's not really replicate the resting state data, only testing purpose here
# The input from CHA should actually be resting state data and not connectivity from task data

result_task = procrustes_hyperalign([data0, data1], hyp_method="RHA", iterations=3, normalize_method="euclidean", ref_subject=0)
result_rest = procrustes_hyperalign([data0, data1], hyp_method="CHA", iterations=3, normalize_method="euclidean", ref_subject=0)


# Apply transformation matrix from resting to task data

# target data
data0_target = euclidean_normalize(data0)

# source data
data1_untransformed = euclidean_normalize(data1)

#tranform source data using resting-based transformation matrix and task-based transformation matrix
data1_transformed_rest = data1_untransformed @ result_rest['transformation_matrices'][1]
data1_transformed_task = result_task['aligned_data_list'][1]
    
# Calculate disparity between 2 types of transformed data and target data
disparity_trans_vs_target = cal_disparity_matrix([data1_transformed_rest, data0_target])

print("Disparity between transformed data using task-based matrix and target data", result_task['final_disparity_mat'].mean())
print("Disparity between transformed data using resting-based matrix and target data:", disparity_trans_vs_target.mean())

    
# Calculate ISC between transformed data and target data
isc_trans_vs_target = cal_feature_isc([data1_transformed_rest, data0_target])
print("ISC between transformed data using task-based matrix and target data", result_task['final_tp_isc'].mean())
print("ISC between transformed data using resting-based matrix and target data:", isc_trans_vs_target.mean())

# Plot aligned signals
voxel_indices = np.random.choice(data1_transformed_rest.shape[1], 3, replace=False)

for voxel_idx in voxel_indices:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
    
    # Plot data in both axes
    ax1.plot(data0_target[:, voxel_idx])
    ax1.plot(data1_transformed_task[:, voxel_idx])
    ax1.legend(['target', 'transformed'])
    ax1.set_title('Using transformation from task')

    ax2.plot(data0_target[:, voxel_idx])
    ax2.plot(data1_transformed_rest[:, voxel_idx])
    ax2.legend(['target', 'transformed'])
    ax2.set_title('Using transformation from resting')
    
    # Get min and max y values across both plots
    ymin = min(data0_target[:, voxel_idx].min(),
               data1_transformed_task[:, voxel_idx].min(),
               data1_transformed_rest[:, voxel_idx].min())
    ymax = max(data0_target[:, voxel_idx].max(),
               data1_transformed_task[:, voxel_idx].max(), 
               data1_transformed_rest[:, voxel_idx].max())
    
    # Set same y axis limits for both plots
    ax1.set_ylim(ymin, ymax)
    ax2.set_ylim(ymin, ymax)
    
    plt.show()


#%%
# MULTIPLE SUBJECTS HYPERALIGNMENT #
####################################


hyp_method = "RHA"
normalize_method = "euclidean"
ref_subject = None
input_type_vis = "timexvoxel"

image_shape = (2,5,10,100)

# Load data
# Create 5 subjects with similar underlying patterns but different transformations
data_list_2D = []
for i in range(5):
    # Create rotation matrix with different angles for each subject
    theta = np.pi/2 * i  # Rotate by different multiples of 90 degrees
    rotation = np.array([[np.cos(theta), -np.sin(theta)],
                        [np.sin(theta), np.cos(theta)]])
    
    # Create patterns with subject-specific transformations
    patterns = np.hstack([pattern1, pattern2])
    rotated_patterns = patterns @ rotation
    
    # Add subject-specific scaling and noise
    scale = 1.0 + 0.5 * i  # Increasing scale for each subject
    base_data = np.hstack([
        rotated_patterns[:, 0:1] * np.random.uniform(0.5, 1.5, (1, 50)),
        rotated_patterns[:, 1:2] * np.random.uniform(0.5, 1.5, (1, 50))
    ])
    base_data = scale * base_data
    noise = np.random.normal(0, 0.2, base_data.shape)
    data = base_data + noise
    
    data_list_2D.append(data)
    
data_list = [data.T.reshape(image_shape) for data in data_list_2D]

# Perform hyperalignment
result = procrustes_hyperalign(data_list, hyp_method=hyp_method, iterations=3, 
                               normalize_method=normalize_method, ref_subject=ref_subject)

# Plot aligned signals
 
normalized_data_list = [euclidean_normalize(data) for data in data_list_2D]
aligned_data_list = result['aligned_data_list']
plot_aligned_signals_timewise(normalized_data_list, aligned_data_list, input_type=input_type_vis)
plot_aligned_matrices(normalized_data_list, aligned_data_list, input_type=input_type_vis)  
        
print("Initial disparity mean:", result['initial_disparity_mat'].mean(), 
      "Final disparity mean:", result['final_disparity_mat'].mean())

print("Initial ISC mean:", result['initial_tp_isc'].mean(),
      "Final ISC mean:", result['final_tp_isc'].mean())

plot_disparity_matrices(result['initial_disparity_mat'], result['final_disparity_mat'])
plot_isc_matrices(result['initial_tp_isc'], result['final_tp_isc'])

#%%
# SEARCHLIGHT HYPERALIGNMENT TESTING - MULTIPLE SUBJECTS #
##########################################################

# NOTE: PERFORMANCE IS NOT AS GOOD AS RUNNING ALIGNMENT FOR THE WHOLE IN ONE STEP SINCE FAKE DATA DOES NOT REPLICATE THE ANATOMICAL STRUCTURE OF BRAIN
# LOCAL IMAGE CONTAIN DIFFERENT VOXEL AT DIFFERENT LOCATION IN THE WELL-CREATED 2D MATRICES 

from hyperalign_procrustes import *
from hyperalign_searchlight import *
from hyperalign_visualization import *
import numpy as np
import matplotlib.pyplot as plt

hyp_method = "RHA"
normalize_method = "euclidean"
ref_subject = 0
input_type_vis = "timexvoxel"

# Create 2D data for 3 subjects with 10 timepoints and 125 voxels (5x5x5=125)
# data_list = [np.random.randn(10, 125) for _ in range(3)]

# Create two simple connectivity matrices that are rotated 90 degrees relative to each other
# n = 10  # Size of matrices
# t = np.linspace(0, 2*np.pi, n)
# x, y = np.meshgrid(t, t)

# # Create first connectivity matrix with a diagonal pattern
# conn1 = np.sin(x - y) 
# conn1 = (conn1 + 1) / 2  # Normalize to 0-1 range
# np.fill_diagonal(conn1, 1)  # Set diagonal to 1

# # Create second connectivity matrix rotated 90 degrees
# conn2 = np.cos(x - y)  # sin(x + 90°) = cos(x)
# conn2 = (conn2 + 1) / 2  # Normalize to 0-1 range
# np.fill_diagonal(conn2, 1)  # Set diagonal to 1

# data_list = [conn1, conn2]

# Optional: Print pattern assignments to verify randomness
# print("Data1 pattern assignments:", pattern_assignments1)
# print("Data2 pattern assignments:", pattern_assignments2)

data_list_2D = []
for i in range(5):
    # Create rotation matrix with different angles for each subject
    theta = np.pi/2 * i  # Rotate by different multiples of 90 degrees
    rotation = np.array([[np.cos(theta), -np.sin(theta)],
                        [np.sin(theta), np.cos(theta)]])
    
    # Create patterns with subject-specific transformations
    # patterns = np.hstack([pattern1, pattern1])
    patterns = np.hstack([pattern1, pattern2])
    rotated_patterns = patterns @ rotation
    
    # Add subject-specific scaling and noise
    scale = 1.0 + 0.5 * i  # Increasing scale for each subject
    base_data = np.hstack([
        rotated_patterns[:, 0:1] * np.random.uniform(0.5, 1, (1, 50)),
        rotated_patterns[:, 1:2] * np.random.uniform(0.5, 1, (1, 50))
    ])
    base_data = scale * base_data
    # noise = np.random.normal(0, 0.2, base_data.shape)
    data = base_data #+ noise
    
    data_list_2D.append(data)
    
data_list = [data.T.reshape(image_shape) for data in data_list_2D]

normalized_data = []
for data in data_list_2D:
    data_mat_normalized = euclidean_normalize(data)
    normalized_data.append(data_mat_normalized)
    
fig, axes = plt.subplots(1, 5, figsize=(15, 3))
for i, data in enumerate(normalized_data[:5]):
    axes[i].imshow(data, aspect='auto', cmap='viridis')
    axes[i].set_title(f'Normalized Data {i+1}')
    axes[i].axis('off')
plt.tight_layout()
plt.show()
    
#%%
# data_list = [data_list[0], data_list[2], data_list[4]]
# data_list_2D = [data_list_2D[0], data_list_2D[2], data_list_2D[4]]

# data_list = [data_list[1], data_list[3], data_list[0]]
# data_list_2D = [data_list_2D[1], data_list_2D[3], data_list_2D[0]]

import random
radius = 2
iterations = 3
# random.shuffle(data_list)
results = searchlight_hyperalign(data_list,
                                 radius=radius, hyp_method=hyp_method, 
                                 iterations=iterations, normalize_method=normalize_method, 
                                 ref_subject=ref_subject, stride=1, correct_transmat="zscore")

plt.plot(results['initial_local_disparity'], label='initial')
plt.plot(results['final_local_disparity'], label='final')
plt.title('Local Disparity')
plt.legend()
plt.show()  

plt.plot(results['initial_local_feature_isc'], label='initial')
plt.plot(results['final_local_feature_isc'], label='final')
plt.title('Local ISC')
plt.legend()
plt.show()

# whole brain


aligned_data = []
for i, data in enumerate(data_list):
    img_aligned = normalized_data[i] @ results['transformation_matrices'][i]
    aligned_data.append(img_aligned)
    
# common_model = np.mean(aligned_data, axis=0)

np.random.seed(42)
voxel_indices = np.random.choice(data_list[0].shape[1], 5, replace=False)
plot_aligned_signals_timewise(normalized_data, aligned_data, voxel_indices, common_model=None, input_type=input_type_vis)
plot_aligned_matrices(normalized_data, aligned_data, common_model=None, input_type=input_type_vis)

disparity_matrix_before = cal_disparity_matrix(normalized_data)
disparity_matrix_after = cal_disparity_matrix(aligned_data)
isc_matrix_before = cal_timepoint_isc(normalized_data)
isc_matrix_after = cal_timepoint_isc(aligned_data)

plot_disparity_matrices(disparity_matrix_before, disparity_matrix_after)
plot_isc_matrices(isc_matrix_before, isc_matrix_after)

print("Initial disparity mean:", disparity_matrix_before.mean(), 
      "Final disparity mean:", disparity_matrix_after.mean())

print("Initial ISC mean:", isc_matrix_before.mean(),
      "Final ISC mean:", isc_matrix_after.mean())

#%%

# CHECK COUNT PATTERNS OF TRANSFORMATION MATRIX and SAVE MEMORY SOLUTION#
#################################################


# data_list = [np.random.randn(10, 125) for _ in range(3)]

base_path = "D:/nsd_tram/natural-scenes-dataset"
test_dir = os.path.join(base_path, "test_synthetic_data")
os.makedirs(test_dir, exist_ok=True)
os.makedirs(os.path.join(test_dir, "task_derived"), exist_ok=True)
os.makedirs(os.path.join(test_dir, "resting_derived"), exist_ok=True)

radius = 1
iterations = 3
stride = 1

# Test save mem to see if writing on disk and working directly on memory are implemented identically
save_mem = True
_ = searchlight_hyperalign(data_list, 
                                 radius=radius, hyp_method="RHA", 
                                 iterations=iterations, normalize_method="euclidean", 
                                 ref_subject=None, stride=stride, save_mem=save_mem, output_dir=os.path.join(test_dir, "task_derived"))

_ = searchlight_hyperalign(data_list, 
                                 radius=radius, hyp_method="CHA", 
                                 iterations=iterations, normalize_method="euclidean", 
                                 ref_subject=None, stride=stride, save_mem=save_mem, output_dir=os.path.join(test_dir, "resting_derived"))

save_mem = False
results_task = searchlight_hyperalign(data_list, 
                                 radius=radius, hyp_method="RHA", 
                                 iterations=iterations, normalize_method="euclidean", 
                                 ref_subject=None, stride=stride, save_mem=save_mem, output_dir=os.path.join(test_dir, "task_derived"))

results_rest = searchlight_hyperalign(data_list,
                                 radius=radius, hyp_method="CHA", 
                                 iterations=iterations, normalize_method="euclidean", 
                                 ref_subject=None, stride=stride, save_mem=save_mem, output_dir=os.path.join(test_dir, "resting_derived"))

#%%
# import transmat from save_mem=True option
test_subj = 3 
resting_derived_transmat_path = os.path.join(test_dir, "resting_derived", f"transmat_subj{test_subj}_CHA_euclidean_commonmodel_zscorecorrection.h5")
with h5py.File(resting_derived_transmat_path, 'r') as f:
    resting_derived_transmat = f['matrix'][()]

task_derived_transmat_path = os.path.join(test_dir, "task_derived", f"transmat_subj{test_subj}_RHA_euclidean_commonmodel_zscorecorrection.h5")
with h5py.File(task_derived_transmat_path, 'r') as f:
    task_derived_transmat = f['matrix'][()]
    
#%%
# PLOT TRANSFORMATION MATRIX OF 2 SAVED OPTIONS #
###############################################

# Get min and max values across both matrices for consistent scaling
vmin = min(resting_derived_transmat.min(), results_rest['transformation_matrices'][test_subj].min())
vmax = max(resting_derived_transmat.max(), results_rest['transformation_matrices'][test_subj].max())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

im1 = ax1.imshow(resting_derived_transmat, vmin=vmin, vmax=vmax)
ax1.set_title('Resting Derived Transmat')

im2 = ax2.imshow(results_rest['transformation_matrices'][test_subj], vmin=vmin, vmax=vmax)
ax2.set_title('Result Rest Transmat')

# Add colorbar that applies to both plots
fig.colorbar(im1, ax=(ax1, ax2), orientation='horizontal', shrink=0.2, pad=0.1)
plt.show()

#%%
# PLOT COUNT MATRICES #
######################

# Check count patterns of transformation matrix since searchlight hyperalignment return transformation matrix calculated by combining all local transformation matrices
# Overlap of the searchlight sphere lead to overlap of transformation matrix in an uneven manner. 

# Load count matrices
task_derived_count_path = os.path.join(test_dir, "task_derived", "trans_matrices_RHA_euclidean_commonmodel.h5")
resting_derived_count_path = os.path.join(test_dir, "resting_derived", "trans_matrices_CHA_euclidean_commonmodel.h5")

with h5py.File(task_derived_count_path, 'r') as f:
    task_count_matrices = {subj: f[f'{subj}/count'][()] for subj in range(2)}
    
with h5py.File(resting_derived_count_path, 'r') as f:
    resting_count_matrices = {subj: f[f'{subj}/count'][()] for subj in range(2)}

# Plot task count matrices
vmin = 0
vmax = max(task_count_matrices[0].max(), task_count_matrices[1].max())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

im1 = ax1.imshow(task_count_matrices[0], vmin=vmin, vmax=vmax)
ax1.set_title('Task Count Matrix Subject 0')

im2 = ax2.imshow(task_count_matrices[1], vmin=vmin, vmax=vmax)
ax2.set_title('Task Count Matrix Subject 1')

# Add colorbar that applies to both plots
fig.colorbar(im1, ax=(ax1, ax2), orientation='horizontal', shrink=0.2, pad=0.1)
plt.show()

# Plot resting count matrices 
vmin = 0
vmax = max(resting_count_matrices[0].max(), resting_count_matrices[1].max())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

im1 = ax1.imshow(resting_count_matrices[0], vmin=vmin, vmax=vmax)
ax1.set_title('Resting Count Matrix Subject 0')

im2 = ax2.imshow(resting_count_matrices[1], vmin=vmin, vmax=vmax)
ax2.set_title('Resting Count Matrix Subject 1')

# Add colorbar that applies to both plots
fig.colorbar(im1, ax=(ax1, ax2), orientation='horizontal', shrink=0.2, pad=0.1)
plt.show()
#%%
# CHECK IF TRANSFORMATION MATRIX FROM REST AND TASK DATA ARE IDENTICAL #
########################################################################

# for save_mem=False
print(np.sum(results_rest['transformation_matrices'][0] == results_task['transformation_matrices'][0]))
print(np.sum(results_rest['transformation_matrices'][1] == results_task['transformation_matrices'][1]))

# for save_mem=True
print(np.sum(resting_derived_transmat[0] == task_derived_transmat[0]))
print(np.sum(resting_derived_transmat[1] == task_derived_transmat[1]))

#%%