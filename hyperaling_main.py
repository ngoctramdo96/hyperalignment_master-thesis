#%%
import os 
import nibabel as nib
from hyperalign_searchlight import *


#%%
##### PATH AND SETUP #####
#########################

base_path = "D:/nsd_tram/natural-scenes-dataset"
nds_MNInorm_dir = os.path.join(base_path, "nsddata_timeseries_MNInormalized")

output_dir = os.path.join(base_path, "output")
os.makedirs(output_dir, exist_ok=True)

#%%
##### LOAD DATA #####
#####################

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
##### HYPERALIGNMENT 2 SUBJECTS with SUBJECT 1 as REFERENCE #####
#################################################################

slice_size = 10
img1 = img1.slicer[:, :slice_size, :slice_size, :]
img2 = img2.slicer[:slice_size, :slice_size, :slice_size, :]

results = searchlight_hyperalign(
    [img1, img2],
    image_shape=img1.shape, 
    radius=1,
    stride=2,
    method="CHA",
    iterations=3,
    normalize_method="euclidean",
    ref_subject=1,
    save_transmat=False
)
#%%






