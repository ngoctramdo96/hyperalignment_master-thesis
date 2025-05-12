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
        # data = img.get_fdata(dtype=np.float32)  # shape: (x, y, z, t)
        data = img
    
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

atlas = nib.load(os.path.join(template_dir,f"harvard_oxford_atlas_{res}mm_fsl.nii.gz"))
atlas = image.resample_to_img(atlas, img)
atlas = atlas.get_fdata()

brain_mask = nib.load(os.path.join(template_dir, "MNI152_T1_1mm_brain_mask.nii.gz"))
brain_mask = image.resample_to_img(brain_mask, img)
brain_mask = brain_mask.get_fdata()

aligner = HyperAlign(rest_list, reference=0,hyp_mode="parcellation",brain_mask=brain_mask, atlas=atlas)
conn_mat = aligner.preprocess_inputs_CHA()

#%%
isc = [np.corrcoef(conn_mat[0][i, :], conn_mat[1][i, :])[0,1] for i in range(conn_mat[0].shape[0])]

#%%
np.save(os.path.join(nsd_numpy_dir, "subject1&2_ISC_targetxvoxel_1mm_resolution_fr_nsdauthor_normalization.npy"), conn_mat)
