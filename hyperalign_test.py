#%%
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

def voxel_tracking(img, input, type="coord_to_num"):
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
    
    if type == "coord_to_num":
        result = np.where(np.all(voxel_coord == input, axis=1))[0]
    elif type == "num_to_coord":
        result = voxel_coord[input]
        
    return result 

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
    
    voxel_numbers = []
    for coord in voxel_coordinates:
        voxel_numbers.append(f'v{voxel_tracking(img, coord, type="coord_to_num")[0]}')
        
    local_img_df = pd.DataFrame(data=local_img_flattened.T, columns=voxel_numbers)
    
    return local_img_df

def cal_connectivity_mat(img_df):
    conn_mat = np.corrcoef(img_df.T)
    voxel_numbers = img_df.columns
    return conn_mat, voxel_numbers

#%%

base_path = "D:/nsd_tram/natural-scenes-dataset"
nds_MNInorm_dir = os.path.join(base_path, "nsddata_timeseries_MNInormalized")

output_dir = os.path.join(base_path, "output")
os.makedirs(output_dir, exist_ok=True)

#%%
# LOAD DATA
res = 5 
sess = 21
run = 1
subj1 = 1
subj2 = 2 

img1 = nib.load(
        os.path.join(nds_MNInorm_dir, f"subj{subj1:02d}_timeseries_session{sess:02d}_run{run:02d}-MNI{res}mm-masked.nii.gz")
    )

img2 = nib.load(
        os.path.join(nds_MNInorm_dir, f"subj{subj2:02d}_timeseries_session{sess:02d}_run{run:02d}-MNI{res}mm-masked.nii.gz")
    )

#%%
fr = 20 
to = 21
voxel_coord = np.array(list(itertools.product(range(fr, to), 
                                    range(fr, to), 
                                    range(fr, to)
                                    )
                            )
                        )

center_voxel = voxel_coord[0]
sl_radius = 1 

local_img1 = extract_local_img(img1, center_voxel, sl_radius)
local_img2 = extract_local_img(img2, center_voxel, sl_radius)

conn_mat1, voxel_numbers1 = cal_connectivity_mat(local_img1)
conn_mat2, voxel_numbers2 = cal_connectivity_mat(local_img1)

unaligned_arrays = [conn_mat1, conn_mat2]

aligned_outputs = align(unaligned_arrays, method='procrustes')
aligned_arrays = aligned_outputs['transformed']

# reform to df and add voxel info
aligned_df = []
for array in aligned_arrays:
    aligned_df.append(pd.DataFrame(array, index=voxel_numbers1, columns=voxel_numbers1))

unaligned_df = []
for array in unaligned_arrays:
    unaligned_df.append(pd.DataFrame(array, index=voxel_numbers1, columns=voxel_numbers1))

#%%
#visualize unaligned data 
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for i, input in enumerate(unaligned_df):
    plot = axes[i].imshow(input.values, cmap="autumn")


fig.colorbar(plot, ax=axes, orientation='horizontal', fraction=0.02, pad=0.1)
plt.show()

# visualize aligned data 
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for i, input in enumerate(aligned_df):
    plot = axes[i].imshow(input, cmap="autumn")

axes[2].imshow(aligned_outputs['common_model'], cmap="autumn")

fig.colorbar(plot, ax=axes, orientation='horizontal', fraction=0.02, pad=0.1)
plt.show()

#%%
# INSPECT ISC, DISPARITY AND SCALE 