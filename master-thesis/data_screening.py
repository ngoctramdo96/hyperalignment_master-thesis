"""
This script can be used to load different fMRI data to screen for the meta data and plot some chosen part of the data
"""

#%%
# LOAD PACKAGES AND DEFINE PATH #
################################

import numpy as np
import matplotlib.pyplot as plt
import nibabel as nib
from nilearn.datasets import load_mni152_template
from nilearn import plotting
import os

# base_path = "D:/nsd_tram/natural-scenes-dataset" #if use WindowPC
base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset" #if use LaptopLinux

data_dir = os.path.join(base_path, "nsddata_timeseries", "ppdata")
mni_norm_dir = os.path.join(base_path, "nsddata_timeseries_MNInormalized")
beta_dir = os.path.join(base_path, "nsddata_betas", "ppdata")
numpy_dir = os.path.join(base_path, "nsddata_timeseries_numpy")

template_dir = os.path.join(base_path, "nsddata", "templates")
mni_nsd = nib.load(os.path.join(template_dir, "MNI152_T1_1mm.nii.gz"))
mni_nilearn = load_mni152_template(resolution=1)
#%%
# LOAD DATA #
#############

sub = "01"
sess = "21" 
run = "01" #from session 21 to 30, run 1 and 14 are resting state 

# betas
data =nib.load(os.path.join(
    beta_dir, f"subj{sub}", "MNI", "betas_fithrf",f"betas_session{sess}.nii.gz"
    ))

# functional data
# data = nib.load(os.path.join(
#     mni_norm_dir, f"subj{sub}_timeseries_session{sess}_run{run}-func1pt0-to-MNI-cubic.nii.gz"
#     ))

# data = np.load(os.path.join(
#     numpy_dir, f"subj{sub}_timeseries_session{sess}_run{run}_MNI5mm_masked.npy"
#     ))

# note: not applied to numpy file 
print(data.shape)
print(data.header.get_zooms())
print(data.header.get_xyzt_units())

#%%
# PLOT SOME SLICES
# slices = image.index_img(resting, np.arange(0, 8, 2))

# for slice in image.iter_img(slices):
#     plotting.plot_img(slice, display_mode="ortho")
# FIX ME: CHECK NOTE FROM AUTHOR TO TRANSFORM DATA 
slice = data.slicer[:, :, :, 150:151]
# plotting.plot_img(slice, display_mode="ortho")
plotting.plot_stat_map(slice, threshold=0, display_mode='ortho')


#%% 
# PLOT SOME TIMESERIES
resting_df = resting.get_fdata()
for x in np.arange(50, 200, 1):
    voxel = resting_df[x, 30, 20, :]
    plt.plot(voxel)#, label=f"X={x}")
    plt.legend()
plt.show()

for y in np.arange(0, 10, 1):
    voxel = resting_df[y, 35, 40, :]
    plt.plot(voxel)
    # plt.legend()
plt.show()

for z in np.arange(20, 40, 1):
    voxel = resting_df[35, 35, z, :]
    plt.plot(voxel)
plt.show()

# TEST: check voxel with no activity --> conclusion: outside of the brain
# plt.imshow(resting_df[:, :, 50, 100])
# plt.scatter(2, 40, color='red', label="Voxel (2, 50, 40)", marker='x', s=100)
# plt.show()

# plt.imshow(resting_df[:, 40, :, 100])
# plt.scatter(2, 50, color='red', label="Voxel (2, 50, 40)", marker='x', s=100)

#%%
# NORMALIZED AND PLOT TIMESEIRES, INSPECT CORRELATION

#check the variance of voxel activity over time
timeseries = resting_df.reshape(-1, resting_df.shape[-1]).T

mean = timeseries.mean(axis=0)
std = timeseries.std(axis=0)
std_safe = np.where(std == 0, 1, std) #deal with voxel with constant activity or no activity at all

timeseries_norm = (timeseries - mean) / std_safe


#TEST reshape
# array_4d = np.arange(24).reshape(2, 2, 2, 3)
# print(f'Original array: {array_4d}')
# print(f'Original array shape: {array_4d.shape}')
# array_4d_reshaped = array_4d.reshape(-1, array_4d.shape[-1]).T
# print(f'Original array - fist element of the last dim: {array_4d[:,:,:, 0]}')
# print(f'Reshaped array shape: {array_4d_reshaped.shape}')
# print(f'Reshaped array - fist element of the last dim: {array_4d_reshaped[:, 0]}')

for i in np.arange(50000, 60000, 1000):
    plt.plot(timeseries[:, i], label=f'Voxel {i}')
    plt.title('Original timeseries')
    plt.legend()
plt.show()

for i in np.arange(50000, 60000, 1000):
    plt.plot(timeseries_norm[:, i], label=f'Voxel {i}')
    plt.title('Normalized timeseries')
    plt.legend()
plt.show()

#check correlation of activity pattern 
corr_matrix = np.corrcoef(timeseries_norm)
plt.imshow(corr_matrix, cmap="coolwarm")
plt.colorbar()
plt.title("Voxel Activity Correlation Matrix")
plt.xlabel("Voxel Index")
plt.ylabel("Voxel Index")


#%%
#check the frequence that contribute the most to the signal
TR = resting.header.get_zooms()[3]

#transfer time domain signal to frequency domain 
# return trieout frequency (wrapping rate around the circle), f component in the formula 
# return magnitude and amplitude of f 

test_voxel=timeseries_norm[:, 59000]
fft_result = np.fft.fft(test_voxel)

# gives the frequencies (f) in Hz (cycles per second) that the FFT will "try out"
# f(k) = k/(N*TR) for k=0, 1, 2, ..., N/2
# f(k) = k/(N*TR) for k=0, -1, -2, ..., -N/2
# N is the number of timepoins 
freq = np.fft.fftfreq(test_voxel.shape[0], d=TR)

#magnitude show the contribution of each tried out f 
magnitude = np.abs(fft_result)

plt.plot(freq, magnitude)
plt.show()

plt.plot(freq, fft_result.real, freq, fft_result.imag)
plt.show()

#%%
# Screen tranformation files 
data =nib.load(os.path.join(
    transform_dir, "func1pt8-to-MNI.nii.gz"
    ))


print(data.shape)
print(data.header.get_zooms())
print(data.header)
print(data.affine)

#%%
### COMPARE DATA BEFORE AND AFTER NORMALIZATION ###

# Load data
subj = "01"
sess = "21"
resting_run = "01"
task_run = "02"

resting_ori =nib.load(os.path.join(
    data_dir, f"subj{subj}", "func1mm", "timeseries", f"timeseries_session{sess}_run{resting_run}.nii.gz"
    ))

task_ori =nib.load(os.path.join(
    data_dir, f"subj{subj}", "func1mm", "timeseries", f"timeseries_session{sess}_run{task_run}.nii.gz"
    ))

resting_norm_1mm =nib.load(os.path.join(
    mni_norm_dir, f"subj{subj}_timeseries_session{sess}_run{resting_run}-func1pt0-to-MNI-cubic.nii.gz"
    ))

task_norm_1mm = nib.load(os.path.join(
    mni_norm_dir, f"subj{subj}_timeseries_session{sess}_run{task_run}-func1pt0-to-MNI-cubic.nii.gz"
    ))

resting_norm_5mm =nib.load(os.path.join(
    mni_norm_dir, f"subj{subj}_timeseries_session{sess}_run{resting_run}-MNI5mm-masked.nii.gz"
    ))

task_norm_5mm = nib.load(os.path.join(
    mni_norm_dir, f"subj{subj}_timeseries_session{sess}_run{task_run}-MNI5mm-masked.nii.gz"
    ))

#%%
# Calculate the total count of zero values in resting_ori and task_ori without loading the entire dataset
# total_zero_count_resting = 0
# total_zero_count_task = 0
# total_count_resting = 0
# total_count_task = 0

# # Iterate through all voxels in the resting_ori and task_ori
# for voxel_x in range(resting_ori.shape[0]):
#     for voxel_y in range(resting_ori.shape[1]):
#         for voxel_z in range(resting_ori.shape[2]):
#             resting_voxel = resting_ori.slicer[voxel_x:voxel_x+1, voxel_y:voxel_y+1, voxel_z:voxel_z+1, :].get_fdata().flatten()
#             task_voxel = task_ori.slicer[voxel_x:voxel_x+1, voxel_y:voxel_y+1, voxel_z:voxel_z+1, :].get_fdata().flatten()
            
#             total_zero_count_resting += np.sum(resting_voxel == 0)
#             total_zero_count_task += np.sum(task_voxel == 0)
#             total_count_resting += resting_voxel.size  # Count total elements in resting
#             total_count_task += task_voxel.size      # Count total elements in task

# # Calculate proportions
# proportion_zero_resting = total_zero_count_resting / total_count_resting
# proportion_zero_task = total_zero_count_task / total_count_task

# print(f"Total count of zero values in resting_ori: {total_zero_count_resting}")
# print(f"Total count of zero values in task_ori: {total_zero_count_task}")
# print(f"Proportion of zero values in resting_ori: {proportion_zero_resting:.2%}")
# print(f"Proportion of zero values in task_ori: {proportion_zero_task:.2%}")



#%%
# PLOT RESTING AND TASK ORIGINAL DATA #
#######################################

import random

# Select random voxel coordinates from x, y, and z axes
num_voxels = 5
random_voxels_x = random.sample(range(resting_ori.shape[0]), num_voxels)
random_voxels_y = random.sample(range(resting_ori.shape[1]), num_voxels)
random_voxels_z = random.sample(range(resting_ori.shape[2]), num_voxels)

plt.figure(figsize=(num_voxels*3, 10))

for i, (voxel_x, voxel_y, voxel_z) in enumerate(zip(random_voxels_x, random_voxels_y, random_voxels_z)):
    # Load only the necessary voxels for resting_ori and task_ori
    resting_voxel = resting_ori.slicer[voxel_x:voxel_x+1, voxel_y:voxel_y+1, voxel_z:voxel_z+1, :].get_fdata().flatten()
    task_voxel = task_ori.slicer[voxel_x:voxel_x+1, voxel_y:voxel_y+1, voxel_z:voxel_z+1, :].get_fdata().flatten()
    
    are_voxels_equal = np.array_equal(resting_voxel, task_voxel)
    print(f'Voxels at ({voxel_x}, {voxel_y}, {voxel_z}) are equal: {are_voxels_equal}')
    
    # Plot resting_ori voxel and task_ori voxel on the same subplot
    plt.subplot(num_voxels, 1, i + 1)  # Create a subplot for each voxel
    plt.plot(resting_voxel, label='Resting')
    plt.plot(task_voxel, label='Task')
    plt.title(f'Voxel {voxel_x},{voxel_y},{voxel_z}')
    plt.legend()

plt.tight_layout()  # Adjust layout to prevent overlap
plt.show()


#%%

# PLOT RESTING BEFORE AND AFTER MNI NORMALIZATION (ori and 1mm) #
#############################################################

# Select random voxel coordinates from x, y, and z axes
num_voxels = 5
random_voxels_x = random.sample(range(resting_ori.shape[0]), num_voxels)
random_voxels_y = random.sample(range(resting_ori.shape[1]), num_voxels)
random_voxels_z = random.sample(range(resting_ori.shape[2]), num_voxels)

plt.figure(figsize=(num_voxels*3, 10))

for i, (voxel_x, voxel_y, voxel_z) in enumerate(zip(random_voxels_x, random_voxels_y, random_voxels_z)):
    # Load only the necessary voxels for resting and normalized data
    resting_voxel = resting_ori.slicer[voxel_x:voxel_x+1, voxel_y:voxel_y+1, voxel_z:voxel_z+1, :].get_fdata().flatten()
    norm_voxel = resting_norm_1mm.slicer[voxel_x:voxel_x+1, voxel_y:voxel_y+1, voxel_z:voxel_z+1, :].get_fdata().flatten()
    
    # Plot resting voxel on the left and normalized voxel on the right
    plt.subplot(num_voxels, 1, i + 1)  # Create a subplot for each voxel
    plt.plot(resting_voxel, label='Resting')
    plt.plot(norm_voxel, label='Normalized')
    plt.title(f'Voxel {voxel_x},{voxel_y},{voxel_z}')
    plt.legend()

plt.tight_layout()
plt.show()



#%%
# PLOT TASK BEFORE AND AFTER MNI NORMALIZATION (ori and 1mm) #
##########################################################
# Select random voxel coordinates from x, y, and z axes
num_voxels = 5
random_voxels_x = random.sample(range(task_ori.shape[0]), num_voxels)
random_voxels_y = random.sample(range(task_ori.shape[1]), num_voxels)
random_voxels_z = random.sample(range(task_ori.shape[2]), num_voxels)

plt.figure(figsize=(num_voxels*3, 10))

for i, (voxel_x, voxel_y, voxel_z) in enumerate(zip(random_voxels_x, random_voxels_y, random_voxels_z)):
    # Load only the necessary voxels for resting and normalized data
    task_voxel = task_ori.slicer[voxel_x:voxel_x+1, voxel_y:voxel_y+1, voxel_z:voxel_z+1, :].get_fdata().flatten()
    norm_voxel = task_norm_1mm.slicer[voxel_x:voxel_x+1, voxel_y:voxel_y+1, voxel_z:voxel_z+1, :].get_fdata().flatten()
    
    # Plot resting voxel on the left and normalized voxel on the right
    plt.subplot(num_voxels, 1, i + 1)  # Create a subplot for each voxel
    plt.plot(task_voxel, label='Task')
    plt.plot(norm_voxel, label='Normalized')
    plt.title(f'Voxel {voxel_x},{voxel_y},{voxel_z}')
    plt.legend()

plt.tight_layout()
plt.show()



#%%
# PLOT RESTING AND TASK AFTER MNI NORMALIZATION 1mm #
####################################################

# Select random voxel coordinates from x, y, and z axes
num_voxels = 5
random_voxels_x = random.sample(range(resting_norm_1mm.shape[0]), num_voxels)
random_voxels_y = random.sample(range(resting_norm_1mm.shape[1]), num_voxels)
random_voxels_z = random.sample(range(resting_norm_1mm.shape[2]), num_voxels)

plt.figure(figsize=(num_voxels*3, 10))

for i, (voxel_x, voxel_y, voxel_z) in enumerate(zip(random_voxels_x, random_voxels_y, random_voxels_z)):
    # Load only the necessary voxels for resting_ori and task_ori
    resting_voxel = resting_norm_1mm.slicer[voxel_x:voxel_x+1, voxel_y:voxel_y+1, voxel_z:voxel_z+1, :].get_fdata().flatten()
    task_voxel = task_norm_1mm.slicer[voxel_x:voxel_x+1, voxel_y:voxel_y+1, voxel_z:voxel_z+1, :].get_fdata().flatten()
    
    are_voxels_equal = np.array_equal(resting_voxel, task_voxel)
    print(f'Voxels at ({voxel_x}, {voxel_y}, {voxel_z}) are equal: {are_voxels_equal}')
    
    # Plot resting_ori voxel and task_ori voxel on the same subplot
    plt.subplot(num_voxels, 1, i + 1)  # Create a subplot for each voxel
    plt.plot(resting_voxel, label='Resting')
    plt.plot(task_voxel, label='Task')
    plt.title(f'Voxel {voxel_x},{voxel_y},{voxel_z}')
    plt.legend()

plt.tight_layout()  # Adjust layout to prevent overlap
plt.show()


#%%
# PLOT RESTING AND TASK AFTER MNI NORMALIZATION 5mm #
#####################################################

# Select random voxel coordinates from x, y, and z axes
num_voxels = 5
random_voxels_x = random.sample(range(resting_norm_5mm.shape[0]), num_voxels)
random_voxels_y = random.sample(range(resting_norm_5mm.shape[1]), num_voxels)
random_voxels_z = random.sample(range(resting_norm_5mm.shape[2]), num_voxels)

plt.figure(figsize=(num_voxels*3, 10))

for i, (voxel_x, voxel_y, voxel_z) in enumerate(zip(random_voxels_x, random_voxels_y, random_voxels_z)):
    # Load only the necessary voxels for resting_ori and task_ori
    resting_voxel = resting_norm_5mm.slicer[voxel_x:voxel_x+1, voxel_y:voxel_y+1, voxel_z:voxel_z+1, :].get_fdata().flatten()
    task_voxel = task_norm_5mm.slicer[voxel_x:voxel_x+1, voxel_y:voxel_y+1, voxel_z:voxel_z+1, :].get_fdata().flatten()
    
    are_voxels_equal = np.array_equal(resting_voxel, task_voxel)
    print(f'Voxels at ({voxel_x}, {voxel_y}, {voxel_z}) are equal: {are_voxels_equal}')
    
    # Plot resting_ori voxel and task_ori voxel on the same subplot
    plt.subplot(num_voxels, 1, i + 1)  # Create a subplot for each voxel
    plt.plot(resting_voxel, label='Resting')
    plt.plot(task_voxel, label='Task')
    plt.title(f'Voxel {voxel_x},{voxel_y},{voxel_z}')
    plt.legend()

plt.tight_layout()  # Adjust layout to prevent overlap
plt.show()



#%%
# TEST IF NUMERICAL NORMALIZATION MAKE RESTING AND TASK MORE SIMILAR AND MORE 0 #
#################################################################################


from math import prod
# numerical normalization
method = "euclidean"
threshold = None


# test before and after numerical normalization
task_normed_matrix = create_data_matrix(task_norm_5mm)
resting_normed_matrix = create_data_matrix(resting_norm_5mm)

if method == "zscore":
    task_num_normed = zscore(task_normed_matrix)
    resting_num_normed = zscore(resting_normed_matrix)
elif method == "euclidean":
    task_num_normed = euclidean_normalize(task_normed_matrix)
    resting_num_normed = euclidean_normalize(resting_normed_matrix)

# print(f"Proportion of zero values in task data before {method} normalization: {np.sum(task == 0)/prod(task.shape)}")
print(f"Proportion of zero values in task data after {method} normalization: {np.sum(task_num_normed == 0)/prod(task_num_normed.shape)}")

# print(f"Proportion of zero values in rest data before {method} normalization: {np.sum(task == 0)/prod(task.shape)}")
print(f"Proportion of zero values in rest data after {method} normalization: {np.sum(resting_num_normed == 0)/prod(resting_num_normed.shape)}")

# print(f"Proportion of NaN values in task data after {method} normalization: {np.sum(np.isnan(task_num_normed))/prod(task_num_normed.shape)}")
# print(f"Proportion of NaN values in rest data after {method} normalization: {np.sum(np.isnan(resting_num_normed))/prod(resting_num_normed.shape)}")

# print(f"Proportion of unique values in task data before {method} normalization: {len(np.unique(task))/prod(task.shape)}")
print(f"Proportion of unique values in task data after {method} normalization: {len(np.unique(task_num_normed))/prod(task_num_normed.shape)}")

# print(f"Proportion of unique values in rest data before {method} normalization: {len(np.unique(rest))/prod(rest.shape)}")
print(f"Proportion of unique values in rest data after {method} normalization: {len(np.unique(resting_num_normed))/prod(resting_num_normed.shape)}")

# print(f"Proportion of unique non-zero values in task data before {method} normalization: {len(np.unique(task[task != 0]))/prod(task.shape)}")
print(f"Proportion of unique non-zero values in task data after {method} normalization: {len(np.unique(task_num_normed[task_num_normed != 0]))/prod(task_num_normed.shape)}")

# print(f"Proportion of unique non-zero values in rest data before {method} normalization: {len(np.unique(rest[rest != 0]))/prod(rest.shape)}")
print(f"Proportion of unique non-zero values in rest data after {method} normalization: {len(np.unique(resting_num_normed[resting_num_normed != 0]))/prod(resting_num_normed.shape)}")


# start_index = 15000
# end_index = 18000

# fig, axs = plt.subplots(2, 2, figsize=(10, 10))

# cax0 = axs[0, 0].imshow(task[:, start_index:end_index])
# axs[0, 0].set_title('Task Data')
# plt.colorbar(cax0, ax=axs[0, 0], orientation='horizontal', shrink=0.8)  # Make colorbar horizontal

# cax1 = axs[0, 1].imshow(task_num_normed[:, start_index:end_index])
# axs[0, 1].set_title('Task Normalized Data')
# plt.colorbar(cax1, ax=axs[0, 1], orientation='horizontal', shrink=0.8)  # Make colorbar horizontal

# cax2 = axs[1, 0].imshow(rest[:, start_index:end_index])
# axs[1, 0].set_title('Rest Data')
# plt.colorbar(cax2, ax=axs[1, 0], orientation='horizontal', shrink=0.8)  # Make colorbar horizontal

# cax3 = axs[1, 1].imshow(resting_num_normed[:, start_index:end_index])
# axs[1, 1].set_title('Resting Normalized Data')
# plt.colorbar(cax3, ax=axs[1, 1], orientation='horizontal', shrink=0.8)  # Make colorbar horizontal

# plt.tight_layout()
# plt.show()


#%%
# plot before and after numerical normalization
import random
num_voxels = 5
random_voxels_x = random.sample(range(resting_norm_5mm.shape[0]), num_voxels)
random_voxels_y = random.sample(range(resting_norm_5mm.shape[1]), num_voxels)
random_voxels_z = random.sample(range(resting_norm_5mm.shape[2]), num_voxels)


plt.figure(figsize=(num_voxels*3, 10))

for i, (voxel_x, voxel_y, voxel_z) in enumerate(zip(random_voxels_x, random_voxels_y, random_voxels_z)):

    # Load only the necessary voxels for resting_ori and task_ori
    rest_bef = resting_norm_5mm.slicer[voxel_x:voxel_x+1, voxel_y:voxel_y+1, voxel_z:voxel_z+1, :].get_fdata().flatten()
    print(np.sum(rest_bef==0))
    voxel_indices = voxel_tracking((voxel_x, voxel_y, voxel_z), resting_norm_5mm.shape, conversion_type="coord_to_index")
    rest_aft = resting_num_normed[:, voxel_indices]

    print(voxel_indices)
    print("Variance of data before normalization: ", np.var(rest_bef))
    print("Variance of data after normalization: ", np.var(rest_aft))

    plt.subplot(num_voxels, 1, i + 1)
    plt.plot(rest_bef, label=f'Resting (Before {method} Normalization)')
    plt.plot(rest_aft, label=f'Resting (After {method} Normalization)')
    plt.title(f'Voxel {voxel_x},{voxel_y},{voxel_z}')
    plt.legend()

plt.tight_layout()
plt.show()

#%%
#TEST SOME VOXELS
rest_bef = resting_norm_5mm.slicer[3:7, 25:29, 16:20, :].get_fdata().flatten()
voxel_indices = voxel_tracking((3, 25, 16), resting_norm_5mm.shape, conversion_type="coord_to_index")
rest_aft = resting_num_normed[:, 6607]

#%%

# Choose a specific part of the data for correlation calculation
# start_index = 200  # Define the starting index for the chosen part
# end_index = 500  # Define the ending index for the chosen part

# conn_matrix = create_conn_mat(resting_normed[:, start_index:end_index])
# task_normed = task_normed[:, start_index:end_index]
# resting_normed = resting_normed[:, start_index:end_index]

# # Calculate correlation only for the chosen part of the data
# corr_resting_task = np.corrcoef(resting_normed, task_normed)
# plt.imshow(corr_resting_task, cmap="coolwarm")
# plt.colorbar()
# plt.title("Correlation between resting and task")
# plt.show()
# corr_mean = np.mean(corr_resting_task)
# print(f"Correlation between resting and task: {corr_mean}")

# # correaltion between task and conn_matrix
# corr_task_conn = np.corrcoef(conn_matrix, task_normed)
# plt.imshow(corr_task_conn, cmap="coolwarm")
# plt.colorbar()
# plt.title("Correlation between conn_matrix and task")
# plt.show()
# corr_mean = np.mean(corr_task_conn)
# print(f"Correlation between conn_matrix and task: {corr_mean}")


# np.sum(task_normed == 0)























