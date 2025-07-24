"""
Check if 1mm data has higher ISC  --> does not seem to be the case for voxelxvoxel conn mat 

"""



#%%
# IMPORT PACKAGES #
################### 
import os 
import numpy as np
np.float=float
from nilearn import datasets, image
import nibabel as nib
import matplotlib.pyplot as plt


def preprocess_inputs_CHA(data_list, brain_mask, atlas, hyp_mode, normalize_method="zscore"):
    # Step 1: Reshape data
    if data_list[0].ndim == 4:
        # Step 1: Reshape data only if 4D
        data_reshaped = reshape_data(data_list, output_shape="tpxvoxel")
    else:
        print("Please make sure the input data has shape time x voxel")

    # Step 2: Apply brain mask
    data_processed = data_reshaped
    if brain_mask is not None:
        data_processed = brain_masking(data_reshaped, brain_mask, input_shape="tpxvoxel")

    # Step 3: Normalize data
    data_normalized = normalize(
        data_processed,
        method=normalize_method,
        axis=0
    ) 

    # Step 4: Compute connectivity matrices
    if (hyp_mode == "parcellation") and (atlas is None):
        raise ValueError(f"Please provide atlas for parcellation method (alignment input is connectivity matrix with shape targetxvoxel)")
    elif (hyp_mode == "voxel_correlation") and (atlas is not None):
        print("Input for alignment is the connectivity matrices of voxel correlation. Atlas will not be used.")
    elif (hyp_mode == "voxel_correlation") and (atlas is None):
        preprocessed_data_list = calculate_connectivity_matrix(data_normalized, target_list=None)
    elif (hyp_mode == "parcellation") and (atlas is not None):
        target_list = define_targets(data_normalized, atlas, brain_mask=brain_mask)
        if not target_list:
            raise ValueError("No valid target time series generated from atlas")
        
        print(target_list[0].shape)
        print(data_normalized[0].shape)
        preprocessed_data_list = calculate_connectivity_matrix(data_normalized, target_list)


    return preprocessed_data_list

#%%
# DEFINE PATHS #
################
# base_path = r"D:\nsd_tram\natural-scenes-dataset"
base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset"
nsd_numpy_dir = os.path.join(base_path, "nsddata_timeseries_numpy")
nifti_dir = os.path.join(base_path, "nsddata_timeseries_MNInormalized")

# only for targetxvoxel nessesary due to masking and matching affine among images
# use nsd 1mm directly which was normalized to fsl mni 1mm
# brain_mask still needed to be resampled? to be same affine as nsd 1mm func data? 
# since author export data in one cooridnate, mni is in another coordinate?
template_dir = os.path.join(base_path, "nsddata", "templates")
res=1


#%%
# LOAD AND PROCESS DATA #
#########################
res = 1
sess = 21
run_resting_list = [1]  # or 14
subjects = range(1, 3)  # Subjects 1 and 2
rest_list = []

# # Load data for each subject
# for subj in subjects:
#     subject_data = []
#     for run in run_resting_list:
#         file_name = os.path.join(
#             nsd_numpy_dir, 
#             f"subj{subj:02d}_timeseries_session{sess:02d}_run{run:02d}_MNI{res}mm_masked.npy"
#         )
#         if not os.path.exists(file_name):
#             raise FileNotFoundError(f"File not found: {file_name}")
        
#         # Use memory-mapped loading to handle large files
#         data = np.load(file_name, mmap_mode='r')  # Shape: (x, y, z, t)
#         subject_data.append(data)
    
#     # Concatenate runs along time axis
#     subject_concatenated_data = np.concatenate(subject_data, axis=-1)
#     rest_list.append(subject_concatenated_data)

# # Check shapes
# print(f"Subject 1 data shape: {rest_list[0].shape}")
# print(f"Subject 2 data shape: {rest_list[1].shape}")

import os
import nibabel as nib
import numpy as np

fr = 80
to = 100
for subj in subjects:
    for run in run_resting_list:
        file_name = os.path.join(
            nifti_dir, 
            f"subj{subj:02d}_timeseries_session{sess:02d}_run{run:02d}-func1pt0-to-MNI-cubic.nii.gz"
        )

        if not os.path.exists(file_name):
            raise FileNotFoundError(f"File not found: {file_name}")

        # Load NIfTI data
        img = nib.load(file_name)
        data = img.dataobj[fr:to, fr:to, fr:to, :]  # shape: (x, y, z, t)
        
    # Concatenate runs along time axis (4th dimension)
    rest_list.append(data)

# Check shapes
print(f"Subject 1 data shape: {rest_list[0].shape}")
print(f"Subject 2 data shape: {rest_list[1].shape}")

#%%
# CALCULATE ISC VOXEL-BY-VOXEL #
################################
# Assuming rest_list[0] and rest_list[1] have compatible shapes: (x, y, z, t)
# x_dim, y_dim, z_dim, _ = rest_list[0].shape
# isc = np.zeros((x_dim, y_dim, z_dim))  # Store ISC for each voxel

# # Iterate over each voxel
# for x in range(x_dim):
#     for y in range(y_dim):
#         for z in range(z_dim):
#             # Extract time series for the voxel from both subjects
#             ts1 = rest_list[0][x, y, z, :]  # Time series for subject 1
#             ts2 = rest_list[1][x, y, z, :]  # Time series for subject 2
            
#             # Compute correlation for the voxel
#             corr_matrix = np.corrcoef(ts1, ts2)
#             isc[x, y, z] = corr_matrix[0, 1]  # Store correlation coefficient

# # Print summary statistics of ISC
# print("ISC array shape:", isc.shape)
# print("Mean ISC:", np.nanmean(isc))
# print("Min ISC:", np.nanmin(isc))
# print("Max ISC:", np.nanmax(isc))

# # Optional: Visualize ISC distribution
# plt.hist(isc.flatten(), bins=50, density=True)
# plt.title("Distribution of ISC Values")
# plt.xlabel("ISC")
# plt.ylabel("Density")
# plt.show()
# #%%

# np.save(os.path.join(nsd_numpy_dir, "subject1&2_ISC_1mm_resolution_fr_nsdauthor_normalization.npy"), isc)

#%%
## target x voxel 

#%%
from HyperAlign import *

### 1mm ###
 # --- Load cortical and subcortical maxprob atlases ---
cort = datasets.fetch_atlas_harvard_oxford('cort-maxprob-thr25-1mm')
sub = datasets.fetch_atlas_harvard_oxford('sub-maxprob-thr25-1mm')

cort_data = cort.maps.get_fdata()
sub_data = sub.maps.get_fdata()

# --- Remap subcortical labels to follow cortical labels sequentially ---
max_cort_label = int(np.max(cort_data))
sub_offset = max_cort_label
sub_data_relabel = np.zeros_like(sub_data)

unique_sub = np.unique(sub_data)[1:]  # skip 0 (background)
for i, val in enumerate(unique_sub, start=1):  # skip label 0
    sub_data_relabel[sub_data == val] = sub_offset + i

# --- Combine: cortical has priority in overlap ---
combined_data = np.where(cort_data > 0, cort_data, sub_data_relabel)
combined_img = nib.Nifti1Image(combined_data, affine=cort.maps.affine)

# --- Resample using nearest neighbor ---
# mni = datasets.load_mni152_template(resolution=1)
base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset"
template_dir = os.path.join(base_path, "nsddata", "templates")
mni = nib.load(os.path.join(template_dir, "MNI152_T1_1mm.nii.gz")) # fsl
mni = image.resample_to_img(mni, img)
atlas = image.resample_to_img(combined_img, mni, interpolation='nearest')
atlas = atlas.get_fdata()[fr:to, fr:to, fr:to] 


brain_mask = nib.load(os.path.join(template_dir, "MNI152_T1_1mm_brain_mask.nii.gz"))
brain_mask = image.resample_to_img(brain_mask, img)
brain_mask = brain_mask.get_fdata()[fr:to, fr:to, fr:to] 

#%%
conn_mat = preprocess_inputs_CHA(data_list=rest_list, atlas=atlas, brain_mask=brain_mask, hyp_mode="parcellation")

#%%
del rest_list
isc = [np.corrcoef(conn_mat[0][i, :], conn_mat[1][i, :])[0,1] for i in range(conn_mat[0].shape[0])]

#%%
np.save(os.path.join(nsd_numpy_dir, "subject1&2_ISC_targetxvoxel_1mm_resolution_fr_nsdauthor_normalization_partofdata.npy"), conn_mat)
#%%