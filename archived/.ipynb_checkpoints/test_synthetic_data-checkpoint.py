#%%
"""
Test script for hyperalignment using the HyperAlign class with simple synthetic data.

This script generates synthetic fMRI data for two subjects, where subject 2's data is a
30-degree rotation of subject 1's data. It applies regular hyperalignment (RHA) using the
HyperAlign class and evaluates alignment performance with inter-subject correlation (ISC)
and disparity matrices. It also visualizes preprocessed and aligned data for a specific voxel.
"""
import numpy as np
import matplotlib.pyplot as plt
# %matplotlib inline
from HyperAlign import HyperAlign
from hyperalign_utils import normalize, calculate_isc, calculate_disparity_matrix

# Set random seed for reproducibility
np.random.seed(42)

# Define data parameters
n_timepoints = 100
n_voxels = 50
image_shape = (5, 5, 2, 100)  # (x, y, z, timepoints), 5*5*2=50 voxels

# Create underlying patterns
t = np.linspace(0, 4 * np.pi, n_timepoints)
pattern1 = np.sin(t)[:, np.newaxis]  # Shape: (timepoints, 1)
pattern2 = np.cos(t)[:, np.newaxis]  # Shape: (timepoints, 1)

# Create subject 1 data with two clear patterns
data1 = np.hstack([
    pattern1 * np.random.uniform(0.5, 1.5, (1, 25)),  # First half: pattern 1
    pattern2 * np.random.uniform(0.5, 1.5, (1, 25))   # Second half: pattern 2
])  # Shape: (timepoints, voxels)

# Create rotation matrix for subject 2 (30 degrees)
theta = np.pi / 6  # 30-degree rotation
rotation = np.array([
    [np.cos(theta), -np.sin(theta)],
    [np.sin(theta), np.cos(theta)]
])

# Create subject 2 data by rotating patterns
patterns = np.hstack([pattern1, pattern2])  # Shape: (timepoints, 2)
rotated_patterns = patterns @ rotation  # Apply rotation, Shape: (timepoints, 2)
data2 = np.hstack([
    rotated_patterns[:, 0:1] * np.random.uniform(0.5, 1.5, (1, 25)),  # First rotated pattern
    rotated_patterns[:, 1:2] * np.random.uniform(0.5, 1.5, (1, 25))   # Second rotated pattern
])  # Shape: (timepoints, voxels)

# Add minimal noise
noise = np.random.normal(0, 0.001, data2.shape)
data2 = data2 + noise

# Create data_list as 4D arrays
data_list = [data.T.reshape(image_shape) for data in [data1, data2]]  # List of (5, 5, 2, 100) arrays

# Initialize HyperAlign with reference subject 0
aligner = HyperAlign(data_list, reference=0, alignment_method="Procrustes")

# Preprocess data for RHA with z-score normalization
aligner.preprocess_inputs_RHA(
    hyp_mode="spatial",
    normalize_method="zscore"
)

# Perform hyperalignment
result = aligner.align(cal_perf_metric=True)

# Print alignment metrics
print("Initial disparity:", result['initial_disparity_mat'].mean())
print("Final disparity:", result['final_disparity_mat'].mean())
print("Initial ISC:", result['initial_isc'].mean())
print("Final ISC:", result['final_isc'].mean())

# Visualize preprocessed and aligned data for voxel 30
timepoint = 5
plt.figure(figsize=(10, 4))

# Preprocessed data
plt.subplot(1, 2, 1)
plt.plot(aligner.preprocessed_data_list[0][timepoint, :30], label="Subject 1")
plt.plot(aligner.preprocessed_data_list[1][timepoint, :30], label="Subject 2")
plt.title("Preprocessed Data (Voxel 30)")
plt.xlabel("Timepoint")
plt.ylabel("Activity")
plt.legend()

# Aligned data
plt.subplot(1, 2, 2)
plt.plot(result['aligned_data_list'][0][timepoint, :30], label="Subject 1")
plt.plot(result['aligned_data_list'][1][timepoint, :30], label="Subject 2")
plt.title("Aligned Data (Voxel 30)")
plt.xlabel("Timepoint")
plt.ylabel("Activity")
plt.legend()

plt.tight_layout()
plt.show()
