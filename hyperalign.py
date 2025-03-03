#%%
"""
for resting: connectivity matrix --> align 
for task: normalize --> align

for sanity check of normalization: 

normalize 1 subject, then warp mean image to MNI, open MNI, mean and normalized 
then need to map normalized back to 4D
"""

#%%
# LOAD PACKAGES and DEFINE PATH
import nibabel as nib
from nilearn import plotting, image
import os
import numpy as np
import matplotlib.pyplot as plt 
# from hyperalign_func import * 
import math 
import csv
import itertools
import pandas as pd 

base_path = "D:/nsd_tram/natural-scenes-dataset"
nds_MNInorm_dir = os.path.join(base_path, "nsddata_timeseries_MNInormalized")

output_dir = os.path.join(base_path, "output")
os.makedirs(output_dir, exist_ok=True)

#%%
# Functions
def voxel_tracking(img, coordinate):
    """_summary_

    Args:
        img (_type_): _description_
        coordinate (tuple): _description_

    Returns:
        _type_: _description_
    """
    voxel_coord = np.array(list(itertools.product(range(img.shape[0]), 
                                                    range(img.shape[1]), 
                                                    range(img.shape[2])))) # [(0,0,0), (0,0,1), ..., (1,1,1)]
    voxel_number = np.where(np.all(voxel_coord == coordinate, axis=1))[0]
    
    return voxel_number
    
def extract_local_img(img, source_voxel_coor, sl_radius):
    """
    Extracts a local region from a 3D image array around a given voxel coordinate.

    Args:
        img (Nifti): 4D image array.
        source_voxel_coor (np.ndarray): (x, y, z) coordinate of the voxel.
        sl_radius (int): Radius defining the neighborhood to extract.

    Returns:
        np.ndarray: Extracted local image region.
    """
    source_voxel_coor = np.array(source_voxel_coor)  # Ensure it's an array
    
    # Compute markers (boundaries for slicing)
    marker_neg = np.maximum(source_voxel_coor - sl_radius, 0)
    marker_pos = np.minimum(source_voxel_coor + sl_radius, img.shape[:-1])+1
    
    # Extract the local region
    local_img_array = img[marker_neg[0]:marker_pos[0], marker_neg[1]:marker_pos[1], marker_neg[2]:marker_pos[2], :]
    local_img_flattened = local_img_array.reshape(-1, local_img_array.shape[-1])
    
    # Extract voxel numbers 
    voxel_coordinates = list(itertools.product(range(marker_neg[0], marker_pos[0]), 
                                    range(marker_neg[1], marker_pos[1]), 
                                    range(marker_neg[2], marker_pos[2])
                                    )
                  )
    
    voxel_numbers = []
    for coord in voxel_coordinates:
        voxel_numbers.append(f'v{voxel_tracking(img, coord)[0]}')
        
    local_img_df = pd.DataFrame(data=local_img_flattened.T, columns=voxel_numbers)
    
    return local_img_df

def cal_connectivity_mat(img_df):
    conn_mat = np.corrcoef(img_df.T)
    conn_df = pd.DataFrame(conn_mat, index=img_df.columns, columns=img_df.columns)

    return conn_df

#TEST: 
# img = np.arange(125).reshape(5, 5, 5, 1)
# img = np.arange(250).reshape(5, 5, 5, 2)
# source_voxel = np.array([0, 2, 3])
# sl_radius = 1
# result = extract_local_img(img, source_voxel, sl_radius)
# conn_df = cal_connectivity_mat(result)
    
#%%
def hyperalignment(source_img, target_img, mode = "cha", sl_radius = 1):

    """
    image: 4D Nifti image 
    mode: only develope for connectivity hyperalignment for now ("cha")
    sl_radius: seach light radius, only build case for search light hyperalignment for now 
    """
    # check if source and taget image have the same shape: 
    if source_img.shape != target_img.shape: 
        raise ValueError(f"Shape mismatch: source_img has shape {source_img.shape}, but target_img has shape {target_img.shape}")
    
    if mode == "cha": # FIX ME 
        for voxel in all voxel:
            
        # build local connectivity matrix
        


#%%
# LOAD DATA
res = 5 
sess = 21
run = 1
subj = 1 

data = nib.load(
        os.path.join(nds_MNInorm_dir, f"subj{subj:02d}_timeseries_session{sess:02d}_run{run:02d}-MNI{res}mm-masked.nii.gz")
    )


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
