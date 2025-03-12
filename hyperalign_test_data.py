
#%%
from hyperalign_procrustes import procrustes_hyperalign, euclidean_normalize
from hyperalign_searchlight import *
from hyperalign_visualization import *
from hyperalign_perfmetrics import *
import numpy as np
import matplotlib.pyplot as plt

#%%
# HYPERALIGNMENT TESTING - 2 TASK DATA #
#######################################

# Create synthetic test data
np.random.seed(42)  # For reproducibility

# Number of timepoints and voxels
n_timepoints = 100
n_voxels = 50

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
theta = np.pi/2  # 90 degree rotation instead of 45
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

# Run hyperalignment
result = procrustes_hyperalign([data1, data2], method="RHA", normalize_method="euclidean", ref_subject=0) # index0 

# Print alignment metrics
print("Initial disparity:", result['initial_disparity_mat'].mean())
print("Final disparity:", result['final_disparity_mat'].mean())
print("Initial ISC:", result['initial_isc_mat'].mean())
print("Final ISC:", result['final_isc_mat'].mean())

# Plot results
normalized_data_list = [euclidean_normalize(data1), euclidean_normalize(data2)]
aligned_data_list = result['aligned_data_list']

plot_aligned_signals(normalized_data_list, aligned_data_list, n_voxels=3)
plot_aligned_matrices(normalized_data_list, aligned_data_list, n_voxels=50)

# np.linalg.norm(normalized_data_list[0] - aligned_data_list[0], 'fro')
# np.linalg.norm(result['transformation_matrices'][0] - np.eye(50), 'fro')
# np.linalg.norm(normalized_data_list[1] - aligned_data_list[1], 'fro')
# np.linalg.norm(result['transformation_matrices'][1] - np.eye(50), 'fro')

#%%
# HYPERALIGNMENT TESTING - 2 CONNECTIVITY MATRICES#
###################################################

# Create two simple connectivity matrices that are rotated 90 degrees relative to each other
n = 10  # Size of matrices
t = np.linspace(0, 2*np.pi, n)
x, y = np.meshgrid(t, t)

# Create first connectivity matrix with a diagonal pattern
conn1 = np.sin(x - y) 
conn1 = (conn1 + 1) / 2  # Normalize to 0-1 range
np.fill_diagonal(conn1, 1)  # Set diagonal to 1

# Create second connectivity matrix rotated 90 degrees
conn2 = np.cos(x - y)  # sin(x + 90°) = cos(x)
conn2 = (conn2 + 1) / 2  # Normalize to 0-1 range
np.fill_diagonal(conn2, 1)  # Set diagonal to 1

# Run hyperalignment on these matrices
result = procrustes_hyperalign([conn1, conn2], method="RHA", normalize_method="euclidean", ref_subject=0) #set RHA to skip con_matt calculation

print("\nSimple Rotated Matrices Hyperalignment Results:")
print("Initial disparity:", result['initial_disparity_mat'].mean())
print("Final disparity:", result['final_disparity_mat'].mean())
print("Initial ISC:", result['initial_isc_mat'].mean())
print("Final ISC:", result['final_isc_mat'].mean())

# Plot aligned results
normalized_data_list = [euclidean_normalize(conn1), euclidean_normalize(conn2)]
aligned_data_list = result['aligned_data_list']
plot_aligned_matrices(normalized_data_list, aligned_data_list, n_voxels=n)

#%%
# APPLY TRANSFORMATION MATRIX FROM RESTING TO TASK DATA #
#########################################################

# Create synthetic test data
# Number of timepoints and voxels
n_timepoints = 100
n_voxels = 50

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
theta = np.pi/2  # 90 degree rotation instead of 45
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

# Run hyperalignment 
# Fake data so it's not really replicate the resting state data. 
# The input from CHA should actually be resting state data and not connectivity from task data

result_task = procrustes_hyperalign([data1, data2], method="RHA", iterations=3, normalize_method="euclidean", ref_subject=0)
result_rest = procrustes_hyperalign([data1, data2], method="CHA", iterations=3, normalize_method="euclidean", ref_subject=0)

# Apply transformation matrix from resting to task data
data1_target = euclidean_normalize(data1)

data2_untransformed = euclidean_normalize(data2)
data2_transformed_rest = data2_untransformed @ result_rest['transformation_matrices'][1]
data2_transformed_task = result_task['aligned_data_list'][1]
    
# Calculate disparity between 2 types of transformed data and target data
disparity_trans_vs_target = calculate_disparity_matrix([data2_transformed_rest, data1_target])
print("Disparity between transformed data using task-based matrix and target data", result_task['final_disparity_mat'].mean())
print("Disparity between transformed data using resting-based matrix and target data:", disparity_trans_vs_target.mean())

    
# Calculate ISC between transformed data and target data
isc_trans_vs_target = calculate_ISC_matrix([data2_transformed_rest, data1_target])
print("ISC between transformed data using task-based matrix and target data", result_task['final_isc_mat'].mean())
print("ISC between transformed data using resting-based matrix and target data:", isc_trans_vs_target.mean())

# Plot aligned signals
voxel_indices = np.random.choice(data2_transformed_rest.shape[1], 3, replace=False)

for voxel_idx in voxel_indices:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
    
    # Plot data in both axes
    ax1.plot(data1_target[:, voxel_idx])
    ax1.plot(data2_transformed_task[:, voxel_idx])
    ax1.legend(['target', 'transformed'])
    ax1.set_title('Using transformation from task')

    ax2.plot(data1_target[:, voxel_idx])
    ax2.plot(data2_transformed_rest[:, voxel_idx])
    ax2.legend(['target', 'transformed'])
    ax2.set_title('Using transformation from resting')
    
    # Get min and max y values across both plots
    ymin = min(data1_target[:, voxel_idx].min(),
               data2_transformed_task[:, voxel_idx].min(),
               data2_transformed_rest[:, voxel_idx].min())
    ymax = max(data1_target[:, voxel_idx].max(),
               data2_transformed_task[:, voxel_idx].max(), 
               data2_transformed_rest[:, voxel_idx].max())
    
    # Set same y axis limits for both plots
    ax1.set_ylim(ymin, ymax)
    ax2.set_ylim(ymin, ymax)
    
    plt.show()


#%%
# MULTIPLE SUBJECTS HYPERALIGNMENT TESTING #
###########################################

# Load data
# Create 5 subjects with similar underlying patterns but different transformations
data_list = []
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
    
    data_list.append(data)

# Perform hyperalignment
result = procrustes_hyperalign(data_list, method="RHA", iterations=3, 
                               normalize_method="euclidean", ref_subject=None)

# Plot aligned signals      
normalized_data_list = [euclidean_normalize(data) for data in data_list]
aligned_data_list = result['aligned_data_list']
plot_aligned_signals(normalized_data_list, aligned_data_list, n_voxels=3)
plot_aligned_matrices(normalized_data_list, aligned_data_list, n_voxels=50)  


print("Initial disparity mean:", result['initial_disparity_mat'].mean(), 
      "Final disparity mean:", result['final_disparity_mat'].mean())

print("Initial ISC mean:", result['initial_isc_mat'].mean(),
      "Final ISC mean:", result['final_isc_mat'].mean())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
# Find global min and max for consistent colorbar range
vmin = min(result['initial_disparity_mat'].min(), result['final_disparity_mat'].min())
vmax = max(result['initial_disparity_mat'].max(), result['final_disparity_mat'].max())

im1 = ax1.imshow(result['initial_disparity_mat'], cmap='autumn', vmin=vmin, vmax=vmax)
im2 = ax2.imshow(result['final_disparity_mat'], cmap='autumn', vmin=vmin, vmax=vmax)
ax1.set_title('Initial disparity')
ax2.set_title('Final disparity')

# Add a single colorbar for both plots
fig.colorbar(im1, ax=[ax1, ax2])  # Use one colorbar for both axes

plt.show()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)

# Find global min and max for consistent colorbar range
vmin = min(result['initial_isc_mat'].min(), result['final_isc_mat'].min())
vmax = max(result['initial_isc_mat'].max(), result['final_isc_mat'].max())

# Apply same vmin and vmax to both imshow calls
im1 = ax1.imshow(result['initial_isc_mat'], cmap='autumn', vmin=vmin, vmax=vmax)
im2 = ax2.imshow(result['final_isc_mat'], cmap='autumn', vmin=vmin, vmax=vmax)

ax1.set_title('Initial ISC')
ax2.set_title('Final ISC')

# Add a single colorbar for both plots
fig.colorbar(im1, ax=[ax1, ax2])  # Use one colorbar for both axes

plt.show()

#%%
# SEARCHLIGHT HYPERALIGNMENT TESTING - MULTIPLE SUBJECTS #
##########################################################

from hyperalign_procrustes import *
from hyperalign_searchlight import *
from hyperalign_visualization import *
import numpy as np
import matplotlib.pyplot as plt

# Create 2D data for 3 subjects with 10 timepoints and 125 voxels (5x5x5=125)
data_list = [np.random.randn(10, 125) for _ in range(3)]
radius = 1
stride = 1
method = "RHA"
iterations = 3
normalize_method = "euclidean"
ref_subject = None
save_transmat = False

results = searchlight_hyperalign(data_list, image_shape=(5, 5, 5, 100), radius=1, stride=1, method="RHA", iterations=3, normalize_method="euclidean", ref_subject=None, save_transmat=False)

#%%
