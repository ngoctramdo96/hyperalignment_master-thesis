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

timeseries_dir = os.path.join(base_path, "nsddata_timeseries", "ppdata") # original 1mm data
mni_dir = os.path.join(base_path, "nsddata_timeseries_MNI") # normalized data to MNI1mm
beta_dir = os.path.join(base_path, "nsddata_betas", "ppdata") # original betas
preproc_dir = os.path.join(base_path, "nsddata_preproc") # preprocessed data 

template_dir = os.path.join(base_path, "nsddata", "templates")
mni_nsd = nib.load(os.path.join(template_dir, "MNI152_T1_1mm.nii.gz"))
mni_nilearn = load_mni152_template(resolution=1)
mni_nilearn_5mm = load_mni152_template(resolution=5)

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
#     mni_dir, f"subj{sub}_timeseries_session{sess}_run{run}-func1pt0-to-MNI-cubic.nii.gz"
#     ))

print(data.shape)
print(data.header.get_zooms())
print(data.header.get_xyzt_units())

#%%
# PLOT SOME SLICES
slice = data.slicer[:, :, :, 150:151]
plotting.plot_img(slice, display_mode="ortho")
plotting.plot_stat_map(slice, threshold=0, display_mode='ortho')

#%%
# FOR BETAS ONLY 
# check if signal is in percentage or transformed by the NSD authors (*300 and change to int16)
subject_list = range(1,4)
session_list = range(21, 31)

for subject in subject_list:
    for session in session_list:
        data =nib.load(os.path.join(
            beta_dir, f"subj{subject:02d}", "MNI", "betas_fithrf",f"betas_session{session:02d}.nii.gz"
            ))
        slice = data.slicer[:, :, :, 150:151]

        data_sample = slice.get_fdata()
        print("Before transformation")
        print("Mean value (approx.):", np.mean(data_sample))
        print("Max value (approx.):", np.max(data_sample))
        print("Percentiles (approx.):", np.percentile(data_sample, [0, 1, 25, 50, 75, 99, 100]))

        #transform signal back to float and percentage (back to check with one subject)
        data_float = data_sample.astype(np.float32) / 300.0
        print("After transformation")
        print("Mean value (approx.):", np.mean(data_float))
        print("Max value (approx.):", np.max(data_float))
        print("Percentiles (approx.):", np.percentile(data_float, [0, 1, 25, 50, 75, 99, 100]))

        # plt.hist(data_sample.flatten(), bins=100)
        # plt.title("Distribution of Beta Values (Sampled)")
        # plt.show()

# Note int16 range: [-32,768, 32,767]
# values larger than 100 possibly larger than 100 since before transformation of the authors - most likely artifacts


# check for reasonale threshold for exclude outliers and see if data already brain masked 
data_float = slice.get_fdata().astype(np.float32) / 300.0
print(np.sum(data_float >= 100))

threshold=20

data_nifti = nib.Nifti1Image(data_float, affine=slice.affine, header=slice.header)
plotting.plot_stat_map(
    data_nifti,
    threshold=threshold,
    display_mode='ortho',
    title=f"Beta Values (Percent Signal Change, Threshold >={threshold})",
    cut_coords=(0, 0, 0),  # Center the crosshair at origin (adjust as needed)
    cmap='cold_hot'  # Suitable colormap for positive/negative values
)
plotting.show()

#%%
# BETAS BEFORE AND AFTER PREPROC

sub = "02"
sess = "30" 
run = "14" #from session 21 to 30, run 1 and 14 are resting state 

# betas
ori_betas =nib.load(os.path.join(
    beta_dir, f"subj{sub}", "MNI", "betas_fithrf",f"betas_session{sess}.nii.gz"
    ))

# betas - preprocessed 
preproc_betas =nib.load(os.path.join(
    preproc_dir, "nsddata_betas", f"subj{sub}_betas_session{sess}_MNI5mm_masked.nii.gz"
    ))

#%%
# check meta data
print(ori_betas.shape)
print(ori_betas.header.get_zooms())
print(ori_betas.header.get_xyzt_units())
print(ori_betas.affine)
print(mni_nsd.affine)

print(preproc_betas.shape)
print(preproc_betas.header.get_zooms())
print(preproc_betas.header.get_xyzt_units())
print(preproc_betas.affine)
print(mni_nilearn.affine)
print(mni_nilearn_5mm.affine)

#%%
# plot to see preproc effect 
slice_ori = ori_betas.slicer[:, :, :, 150:151]
slice_preproc = preproc_betas.slicer[:, :, :, 150:151]

data_ori = np.squeeze(slice_ori.get_fdata().copy())
ori_threshold = 9000
data_ori[data_ori > ori_threshold] = 0 
data_ori[data_ori < -ori_threshold] = 0 
data_ori /= 300
data_preproc = np.squeeze(slice_preproc.get_fdata().copy())

# List of indices to plot for original and preprocessed data
ori_indices = [10, 60, 90, 120, 150]      
preproc_indices = [2, 13, 20, 26, 30]   

# Ensure lengths match
assert len(ori_indices) == len(preproc_indices), "Mismatch in number of indices"

# Plot
num_slices = len(ori_indices)
fig, axes = plt.subplots(num_slices, 2, figsize=(10, 4 * num_slices))

# Make sure axes is always a 2D array for consistency
if num_slices == 1:
    axes = np.expand_dims(axes, axis=0)

for i, (ori_idx, pre_idx) in enumerate(zip(ori_indices, preproc_indices)):
    slice_ori_img = data_ori[:, :, ori_idx]
    slice_preproc_img = data_preproc[:, :, pre_idx]

    # Get common color scale
    vmin = min(slice_ori_img.min(), slice_preproc_img.min())
    vmax = max(slice_ori_img.max(), slice_preproc_img.max())

    im1 = axes[i, 0].imshow(slice_ori_img.T, origin='lower', cmap='cold_hot', vmin=vmin, vmax=vmax)
    axes[i, 0].set_title(f"Original (1mm), Slice {ori_idx}")
    axes[i, 0].axis('off')

    im2 = axes[i, 1].imshow(slice_preproc_img.T, origin='lower', cmap='cold_hot', vmin=vmin, vmax=vmax)
    axes[i, 1].set_title(f"Resampled (5mm), Slice {pre_idx}")
    axes[i, 1].axis('off')

plt.tight_layout()
plt.show()

#%%
# RESTING BEFORE AND AFTER PREPROC

sub = "02"
sess = "30" 
run = "14" #from session 21 to 30, run 1 and 14 are resting state 

ori_resting =nib.load(os.path.join(
    mni_dir, f"subj{sub}_timeseries_session{sess}_run{run}-func1pt0-to-MNI-cubic.nii.gz"
    ))

preproc_resting =nib.load(os.path.join(
    preproc_dir, "nsddata_timeseries", f"subj{sub}_timeseries_session{sess}_run{run}_MNI5mm_masked.nii.gz"
    ))

#%%
# check meta data
print(ori_resting.shape)
print(ori_resting.header.get_zooms())
print(ori_resting.header.get_xyzt_units())
print(ori_resting.affine)
print(mni_nsd.affine)

print(preproc_resting.shape)
print(preproc_resting.header.get_zooms())
print(preproc_resting.header.get_xyzt_units())
print(preproc_resting.affine)
print(mni_nilearn.affine)
print(mni_nilearn_5mm.affine)

#%%
# plot to see preproc effect 
slice_ori = ori_resting.slicer[:, :, :, 150:151]
slice_preproc = preproc_resting.slicer[:, :, :, 150:151]

data_ori = np.squeeze(slice_ori.get_fdata().copy())
data_preproc = np.squeeze(slice_preproc.get_fdata().copy())

# List of indices to plot for original and preprocessed data
ori_indices = [10, 60, 90, 120, 150]      
preproc_indices = [2, 13, 18, 26, 30]   

# Ensure lengths match
assert len(ori_indices) == len(preproc_indices), "Mismatch in number of indices"

# Plot
num_slices = len(ori_indices)
fig, axes = plt.subplots(num_slices, 2, figsize=(10, 4 * num_slices))

# Make sure axes is always a 2D array for consistency
if num_slices == 1:
    axes = np.expand_dims(axes, axis=0)

for i, (ori_idx, pre_idx) in enumerate(zip(ori_indices, preproc_indices)):
    slice_ori_img = data_ori[:, :, ori_idx]
    slice_preproc_img = data_preproc[:, :, pre_idx]

    # Get common color scale
    vmin = min(slice_ori_img.min(), slice_preproc_img.min())
    vmax = max(slice_ori_img.max(), slice_preproc_img.max())

    im1 = axes[i, 0].imshow(slice_ori_img.T, origin='lower', cmap='cold_hot', vmin=vmin, vmax=vmax)
    axes[i, 0].set_title(f"Original (1mm), Slice {ori_idx}")
    axes[i, 0].axis('off')

    im2 = axes[i, 1].imshow(slice_preproc_img.T, origin='lower', cmap='cold_hot', vmin=vmin, vmax=vmax)
    axes[i, 1].set_title(f"Resampled (5mm), Slice {pre_idx}")
    axes[i, 1].axis('off')

plt.tight_layout()
plt.show()
