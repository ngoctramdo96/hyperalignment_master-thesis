"""
This script downsample data based on MNI 5mm template provided by nilearn and export data in numpy format
"""

#%%
# LOAD PACKAGES

import numpy as np
np.float=float

from nilearn import datasets, image, masking
import nibabel as nib 
import os

#%%
# DEFINE DOWNSAMPLING

# base_path = "D:/nsd_tram/natural-scenes-dataset" #if use WindowPC
base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset" #if use LaptopLinux
mni_normalization_dir = os.path.join(base_path, "nsddata_timeseries_MNInormalized") #input data
nsd_numpy_dir = os.path.join(base_path, "nsddata_timeseries_numpy") #output directory 

resolution = 5
interpmethod = "linear"

mni_template = datasets.load_mni152_template(resolution=resolution)
mni_brain_mask = datasets.load_mni152_brain_mask(resolution=resolution)

#%%
# DOWNSAMPLING

subjects = range(1,4)
runs = [1, 14]       # 1 and 14 are resting state, the others are task 
sessions = range(21, 31)       # include session 21 to 30 where all participants have resting-state data

for subj in subjects:
    for session in sessions:
        for run in runs:
            # load data 
            func1mm = nib.load(os.path.join(mni_normalization_dir, f"subj{subj:02d}_timeseries_session{session:02d}_run{run:02d}-func1pt0-to-MNI-cubic.nii.gz"))

            
            # downsample
            func = image.resample_to_img(func1mm, mni_template, interpolation=interpmethod)
            del func1mm

            # mask data
            masked_data = masking.apply_mask(func, mni_brain_mask) # remove non-brain tissue 
            masked_img = masking.unmask(masked_data, mni_brain_mask) # change shape back to 4D
            
            # export to array
            numpy_array = np.asanyarray(masked_img.dataobj)

            # save as .npy
            np.save(os.path.join(nsd_numpy_dir,
                                f"subj{subj:02d}_timeseries_session{session:02d}_run{run:02d}_MNI{resolution}mm_masked"), numpy_array)

            # print shape to verify
            print(numpy_array.shape)

#%%