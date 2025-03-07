#%%
"""
for resting: connectivity matrix --> align 
for task: normalize --> align

for sanity check of normalization: 

normalize 1 subject, then warp mean image to MNI, open MNI, mean and normalized 
then need to map normalized back to 4D

note: align from nltools: 
dict_keys(['transformed', 'common_model', 'transformation_matrix', 'disparity', 'scale', 'isc'])

"""

#%%
# LOAD PACKAGES and DEFINE PATH
%matplotlib inline
import nibabel as nib
from nilearn import plotting, image
import os
import numpy as np
import matplotlib.pyplot as plt
# from hyperalign_func import * 
import itertools
import pandas as pd 
from nltools.stats import align

base_path = "D:/nsd_tram/natural-scenes-dataset"
nds_MNInorm_dir = os.path.join(base_path, "nsddata_timeseries_MNInormalized")

output_dir = os.path.join(base_path, "output")
os.makedirs(output_dir, exist_ok=True)

#%%    
def extract_local_img(img, center_voxel_coord, sl_radius):
    """
    Extracts a local region from a 3D image array around a given voxel coordinate.

    Args:
        img (Nifti): 4D image array.
        center_voxel_coord (np.ndarray): (x, y, z) coordinate of the voxel.
        sl_radius (int): Radius defining the neighborhood to extract.

    Returns:
        np.ndarray: Extracted local image region.
    """
    center_voxel_coord = np.array(center_voxel_coord)  # Ensure it's an array
    
    # Compute markers (boundaries for slicing)
    marker_neg = np.maximum(center_voxel_coord - sl_radius, 0)
    marker_pos = np.minimum(center_voxel_coord + sl_radius, img.shape[:-1])+1
    
    # Extract the local region
    slicer = tuple(slice(start, stop) for start, stop in zip(marker_neg, marker_pos))
    local_img_array = img.slicer[slicer].get_fdata()
    local_img_flattened = local_img_array.reshape(-1, local_img_array.shape[-1])
    
    # Extract voxel numbers 
    voxel_coordinates = list(itertools.product(range(marker_neg[0], marker_pos[0]), 
                                    range(marker_neg[1], marker_pos[1]), 
                                    range(marker_neg[2], marker_pos[2])
                                    )
                  )
    
    # voxel_numbers = []
    # for coord in voxel_coordinates:
    #     voxel_numbers.append(f'v{voxel_tracking(img, coord, type="coord_to_num")[0]}')
        
    local_img_df = pd.DataFrame(data=local_img_flattened.T, columns=voxel_coordinates)


    
    return local_img_df

def cal_connectivity_mat(img_df):
    conn_mat = np.corrcoef(img_df.T)
    voxel_coords = img_df.columns
    return conn_mat, voxel_coords

#TEST: 
# img = np.arange(125).reshape(5, 5, 5, 1)
# img = np.arange(250).reshape(5, 5, 5, 2)
# source_voxel = np.array([0, 2, 3])
# sl_radius = 1
# result = extract_local_img(img, source_voxel, sl_radius)
# conn_df = cal_connectivity_mat(result)
    
#%%
def hyperalignment(img_list, mode = "cha", searchlight=True, sl_radius = 1, test=True):

    """
    image: 4D Nifti images, all same shape 
    mode: only develope for connectivity hyperalignment for now ("cha")
    sl_radius: seach light radius, only build case for search light hyperalignment for now 
    """

    voxel_coord = np.array(list(itertools.product(range(img_list[0].shape[0]), 
                                                range(img_list[0].shape[1]), 
                                                range(img_list[0].shape[2])
                                                )
                                )
                           )
    
    if test == True:
        fr = 20 
        to = 21
        voxel_coord = np.array(list(itertools.product(range(fr, to), 
                                            range(fr, to), 
                                            range(fr, to)
                                            )
                                    )
                               )
        
    if searchlight == True:
        # Initialize dictionary of transformation matrices for each subject
        # Matrix size based on flattened image dimensions (excluding time dimension)
        spatial_dims = np.prod(img_list[0].shape[:-1])  # multiply x*y*z dimensions
        whole_brain_trans_matrices = {i: np.zeros((spatial_dims, spatial_dims)) 
                                    for i in range(len(img_list))}
        
        for center_voxel in voxel_coord:
            unaligned_arrays = []
            
            # extract local image
            for img in img_list: 
                local_img = extract_local_img(img, center_voxel, sl_radius)
            
                # build local connectivity matrix
                if mode == "cha":
                    conn_mat, voxel_coords = cal_connectivity_mat(local_img)
                    unaligned_arrays.append(conn_mat)
                
            # local alignment
            aligned_outputs = align(unaligned_arrays, method='procrustes')
            transform_matrices = aligned_outputs['transformation_matrix']
            
            # # For each subject's transformation matrix
            # for subj_idx, transform_matrix in enumerate(transform_matrices):
            #     # Get the voxel indices from voxel_coords
            #     for i, coord in enumerate(voxel_coords):
            #         for j, coord2 in enumerate(voxel_coords):
            #             # Convert local coordinates to global brain coordinates
            #             global_i = coord[0] * img_list[0].shape[1] * img_list[0].shape[2] + coord[1] * img_list[0].shape[2] + coord[2]
            #             global_j = coord2[0] * img_list[0].shape[1] * img_list[0].shape[2] + coord2[1] * img_list[0].shape[2] + coord2[2]
                        
            #             # Add transformation value to subject's whole brain transformation matrix
            #             whole_brain_trans[subj_idx][global_i, global_j] += transform_matrix[i, j]
            
            
            if test==True:
                aligned_arrays = aligned_outputs['transformed']
                aligned_df = []
                for array in aligned_arrays:
                    aligned_df.append(pd.DataFrame(array, index=voxel_coords, columns=voxel_coords))

                unaligned_df = []
                for array in unaligned_arrays:
                    unaligned_df.append(pd.DataFrame(array, index=voxel_coords, columns=voxel_coords))
                #visualize unaligned data 
                
                fig, axes = plt.subplots(int(len(unaligned_df)/3)+1, 3, figsize=(15, 5))
                
                for i, input in enumerate(unaligned_df):
                    plot = axes[i].imshow(input.values, cmap="autumn")
                
                fig.colorbar(plot, ax=axes, orientation='horizontal', fraction=0.02, pad=0.1)
                plt.show()
                
                # visualize aligned data 
                fig, axes = plt.subplots(int(len(aligned_df)/3)+1, 3, figsize=(15, 5))
                
                for i, input in enumerate(aligned_df):
                    plot = axes[i].imshow(input, cmap="autumn")
                
                fig.colorbar(plot, ax=axes, orientation='horizontal', fraction=0.02, pad=0.1)
                plt.show()
                
                # visualize (implicitly lower the dimension)
                # fig = plt.figure(figsize=(10, 8))
                # ax1 = fig.add_subplot(121, projection='3d')
                # ax2 = fig.add_subplot(122, projection='3d')
                
                # num_tp = 10
                # # num_tp = len(unaligned_df[0]) #all
                # unaligned_sample = [data.iloc[:num_tp, :].values for data in unaligned_df]
                # aligned_sample = [data.iloc[:num_tp, :].values for data in aligned_df]
                
                # hyp.plot(unaligned_sample, ax = ax1)
                # hyp.plot(aligned_sample, ax = ax2)
                
                plt.show()
                        
                        
    return aligned_outputs, unaligned_df 
                
#%%
# LOAD DATA
res = 5 
sess = 21
run = 1
source_subj = 1
target_subj = 2 

img1 = nib.load(
        os.path.join(nds_MNInorm_dir, f"subj{source_subj:02d}_timeseries_session{sess:02d}_run{run:02d}-MNI{res}mm-masked.nii.gz")
    )

img2 = nib.load(
        os.path.join(nds_MNInorm_dir, f"subj{target_subj:02d}_timeseries_session{sess:02d}_run{run:02d}-MNI{res}mm-masked.nii.gz")
    )

#%%
aligned_output, aligned_df, unaligned_df = hyperalignment([img1, img2], mode="cha", searchlight=True, sl_radius = 1, test=True)

# calculate isc before alignment? 
# what is scale 
# how is disparity calculated 

#%%
# ICS before and after hyperalignment
# from nltools.stats import isc
# stats_phase = isc(sub_rois, method='phase_randomize', n_bootstraps=5000, return_bootstraps=True)

# print(f"ISC: {stats_phase['isc']:.02}, p = {stats_phase['p']:.03}")

#%%
################################################
################ ARCHIEVED #####################
################################################

# # CREATE CONNECTIVITY MATRIX 
# # Note: to play with some fake data, refer to TEST3 in TEST AREA

# # Get voxel coodinates 
# voxel_list = list(itertools.product(range(data.shape[0]), range(data.shape[1]), range(data.shape[2])))  # [(0,0,0), (0,0,1), ..., (1,1,1)]
# num_vox = len(voxel_list)

# # Create a memory-mapped NumPy array to store the connectivity matrix 
# output_file = os.path.join(output_dir, f"subj{subj:02d}_timeseries_session{sess:02d}_run{run:02d}_connmat.npy")
# connmat = np.memmap(output_file, dtype=np.float64, mode='w+', shape=(num_vox, num_vox))

# for (i, (x1, y1, z1)), (j, (x2, y2, z2)) in itertools.combinations(enumerate(voxel_list), 2):
#     # Extract time series
#     ts1 = data[x1, y1, z1, :]   
#     ts2 = data[x2, y2, z2, :]
    
#     # Compute Pearson correlation
#     correlation = np.corrcoef(ts1, ts2)[0, 1]  
    
#     # Store in matrix
#     connmat[i, j] = correlation
#     connmat[j, i] = correlation  # Symmetric matrix
    
# # Fix diagonal: Set self-correlation to 1
# np.fill_diagonal(connmat, 1)

# # export voxel mapping - run once for all subj
# with open(f'{output_dir}/voxel_mapping.csv', "w", newline="") as f:
#     writer = csv.writer(f)
#     writer.writerow(["Voxel_Index", "X", "Y", "Z"])  # Header
#     for idx, (x, y, z) in enumerate(voxel_list):
#         writer.writerow([idx, x, y, z])  # Write voxel index and coordinates

# print("Voxel mapping saved to 'voxel_mapping.csv'.")


# # RESHAPE AND NORMALIZATION

# # Note: refer to TEST1 and TEST2 in the TEST AREA if some doubts about the reconstruction of original 4D data arise

# # Define dimension of the result: 
# num_voxel = math.prod(data.shape[:-1])
# num_timepoint = data.shape[-1]

# # Create a memory-mapped NumPy array to store the normalized output
# output_file = os.path.join(output_dir, f"subj{subj:02d}_timeseries_session{sess:02d}_run{run:02d}_num_norm.npy")
# normalized_data = np.memmap(output_file, dtype=np.float64, mode='w+', shape=(num_voxel, num_timepoint))

# # to do sanity check after normalization
# output_file_4D = os.path.join(output_dir, f"subj{subj:02d}_timeseries_session{sess:02d}_run{run:02d}_num_norm4D.npy")
# normalized_data_4D = np.memmap(output_file_4D, dtype=np.float64, mode='w+', shape=data.shape)

# # Process slice by slice along the x axis 
# track_vox = 0
# increase_vox = math.prod(data.shape[:-2])

# # for x in np.arange(data.shape[0]):
# for x in np.arange(1):
#     # extract slice
#     slice = data.slicer[x:x+1, :, :, :].get_fdata(dtype=np.float64)

#     # reshape to voxel x time
#     slice_reshaped = slice.reshape(-1, slice.shape[-1])
    
#     # normalize and store
#     normalized_slice = NormalizeVoxel(slice_reshaped)
    
#     normalized_data[track_vox:track_vox+increase_vox, :] = normalized_slice
#     normalized_data_4D[x, :, :, :] = normalized_slice.reshape(slice.shape)
#     track_vox += increase_vox  
            
# normalized_data.flush()
# normalized_data_4D.flush()


#%%

################################################
################ TEST AREA #####################
################################################


# # TEST1: TEST FOR RESHAPE
# array_4d = np.arange(24).reshape(2, 2, 2, 3)
# print(f'Original array: {array_4d}')
# print(f'Original array shape: {array_4d.shape}')
# array_4d_reshaped = array_4d.reshape(-1, array_4d.shape[-1])
# print(f'Original array - fist element of the last dim: {array_4d[:,:,:, 0]}')
# print(f'Reshaped array shape: {array_4d_reshaped.shape}')
# print(f'Reshaped array - fist element of the last dim: {array_4d_reshaped[:, 0]}')

# # TEST2: KEEP TRACK OF VOXEL GRID FOR RESHAPE AND NORMALIZATION:
# # number the voxel 
# voxel_indices = np.arange(math.prod(data.shape)).reshape(data.shape)

# # indices after reshaped and normalized
# num_voxel = math.prod(voxel_indices.shape[:-1])
# num_timepoint = voxel_indices.shape[-1]
# normalized_indices = np.zeros(shape=(num_voxel, num_timepoint))#, dtype=int)

# track_vox = 0
# increase_vox = math.prod(voxel_indices.shape[:-2])

# for x_idx in np.arange(voxel_indices.shape[0]):
# # for x_idx in np.arange(2):
#     # extract slice
#     slice_indices = voxel_indices[x_idx, :, :, :]
    
#     # reshape to voxel x time
#     slice_indices = slice_indices.reshape(-1, slice_indices.shape[-1])
    
#     normalized_indices[track_vox:track_vox+increase_vox, :] = slice_indices
#     track_vox += increase_vox

# # slicing along the x axis allow reshape the normalized data to its original 3D space
# print(np.array_equal(voxel_indices, normalized_indices.reshape(voxel_indices.shape)))

# # TEST3: Fake data to check the calcullation of connectivity matrix 
# # Small example: 2x2x2 grid with 3 time points
# data = np.array([
#     [[[1, 2, 3], [2, 3, 4]],  # (0,0,0)  (0,0,1)
#      [[3, 4, 5], [4, 5, 6]]], # (0,1,0)  (0,1,1)

#     [[[5, 6, 7], [6, 7, 8]],  # (1,0,0)  (1,0,1)
#      [[7, 8, 9], [8, 9, 10]]] # (1,1,0)  (1,1,1)
# ])  # Shape: (2,2,2,3)

# # Get voxel coodinates 
# voxel_list = list(itertools.product(range(data.shape[0]), range(data.shape[1]), range(data.shape[2])))  # [(0,0,0), (0,0,1), ..., (1,1,1)]
# num_vox = len(voxel_list)

# # Create a memory-mapped NumPy array to store the connectivity matrix 
# output_file = os.path.join(output_dir, f"test_timeseries_session{sess:02d}_run{run:02d}_connmat.npy")
# connmat = np.memmap(output_file, dtype=np.float64, mode='w+', shape=(num_vox, num_vox))

# for (i, (x1, y1, z1)), (j, (x2, y2, z2)) in itertools.combinations(enumerate(voxel_list), 2):
#     ts1 = data[x1, y1, z1, :]  # Extract time series for voxel 1
#     ts2 = data[x2, y2, z2, :]  # Extract time series for voxel 2
    
#     correlation = np.corrcoef(ts1, ts2)[0, 1]  # Compute Pearson correlation
    
#     # Store in matrix
#     connmat[i, j] = correlation
#     connmat[j, i] = correlation  # Symmetric matrix
    
# # Fix diagonal: Set self-correlation to 1
# np.fill_diagonal(connmat, 1)
