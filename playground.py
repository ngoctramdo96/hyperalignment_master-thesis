# #%%

# ###############################
# ##### DYNAMICAL TIME WARP #####
# ###############################

# from fastdtw import fastdtw
# import numpy as np
# import matplotlib.pyplot as plt

# # Example data: 2 participants (A and B), each with signals from 10 voxels across 5 timepoints
# sequence_A = np.random.random((5, 10))  # 5 time points, 10 voxels for participant A
# sequence_B = np.random.random((5, 10))  # 5 time points, 10 voxels for participant B

# # Transpose the data to treat each voxel as a "time series"
# transposed_A = sequence_A.T  # 10 voxels, 5 time points for participant A
# transposed_B = sequence_B.T  # 10 voxels, 5 time points for participant B

# # Initialize a distance matrix to store DTW distances for each voxel pair
# distance_matrix = np.zeros((transposed_A.shape[0], transposed_B.shape[0]))

# # Compute DTW for each voxel in A against each voxel in B
# for i in range(transposed_A.shape[0]):  # Loop over each voxel in A
#     for j in range(transposed_B.shape[0]):  # Loop over each voxel in B
#         voxel_A = transposed_A[i]  # Time series for voxel i in A
#         voxel_B = transposed_B[j]  # Time series for voxel j in B
#         distance, _ = fastdtw(voxel_A.reshape(-1, 1), voxel_B.reshape(-1, 1))  # DTW distance
#         distance_matrix[i, j] = distance  # Store the DTW distance in the matrix

# # Print the distance matrix
# print("DTW Distance Matrix (A vs B):")
# print(distance_matrix)

# # Find the best matches (lowest DTW distance)
# matches = []
# for i in range(distance_matrix.shape[0]):  # For each voxel in A
#     min_index = np.argmin(distance_matrix[i, :])  # Find the voxel in B with the smallest DTW distance
#     min_distance = distance_matrix[i, min_index]
#     matches.append((i, min_index, min_distance))  # Store the matching pair and its DTW distance

# # Print the best matches (Voxel A -> Voxel B)
# for match in matches:
#     voxel_A_index, voxel_B_index, dist = match
#     print(f"Voxel {voxel_A_index + 1} in A matches with Voxel {voxel_B_index + 1} in B (DTW distance: {dist})")

# # Visualizing the voxel alignments
# plt.figure(figsize=(10, 6))

# # Plotting each voxel's signal alignment (each voxel treated as a time series)
# for i in range(transposed_A.shape[0]):
#     plt.subplot(5, 2, i + 1)
#     plt.title(f"Voxel {i + 1}")
#     plt.plot(transposed_A[i], label="Participant A", color='b')
#     plt.plot(transposed_B[i], label="Participant B", color='r')
#     plt.legend()

# plt.tight_layout()
# plt.show()

# #%%
# from nilearn import datasets, image
# import matplotlib.pyplot as plt
# import nibabel as nib 
# import os 

# subj = "01"

# base_path = "D:/nsd_tram/natural-scenes-dataset"
# template_dir = os.path.join(base_path, "nsddata", "templates")
# output_dir = os.path.join(base_path, "output")
# timeseries_dir = os.path.join(base_path, "nsddata_timeseries", "ppdata", f'subj{subj}')


# # Load the MNI152 template
# mni_image_5mm = datasets.load_mni152_template(resolution=5)
# mni_image_1mm = nib.load(os.path.join(template_dir, "MNI152_T1_1mm.nii.gz"))
# func = nib.load(os.path.join(timeseries_dir, "func1mm", "timeseries", "timeseries_session21_run01.nii.gz"))

# nib.save(mni_image_5mm, 'output_image.nii.gz')
# # Print basic information
# print(mni_image_5mm.affine)
# print(mni_image_1mm.affine)
# print(func.affine)


# plt.imshow(mni_image_1mm.get_fdata()[:, :, 20])
# plt.imshow(mni_image_5mm.get_fdata()[:, :, 20])
# plt.imshow(func.get_fdata()[:, :, 20, 30])

# #%%

# x = image.resample_to_img(mni_image_1mm, mni_image_5mm, interpolation="linear")


#%%
### Hypertools Plot ###
import hypertools as hyp
import numpy as np

%matplotlib inline

#%%
data = hyp.load('weights').get_data()
# average into two groups
group1 = np.mean(data[:17], 0)
group2 = np.mean(data[18:], 0)

# plot
geo = hyp.plot([group1[:50, :], group2[:50, :]])
#%%
from nilearn import datasets

# Fetch the MNI152 T1 template (5mm resolution)
mni_template = datasets.load_mni152_template(resolution=5)