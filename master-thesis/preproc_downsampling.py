"""
This script downsample and mask data based on MNI 5mm template provided by nilearn and export data in nii.gz
For betas, it additionally changes betas to original version (percentage of change) since NSD author multiplied data by 300 and convert to int16 
Finally, betas of common images seen by all participants are extract and orgnaized in train and test set
Check: https://cvnlab.slite.page/p/6CusMRYfk0/Functional-data-NSD)
Note: screening betas show that there are suspicous values after transformation
e.g percentage of change in signal of 109% (suggested clipping issue for int16 - range: [-32,768, 32,767])
"""


#%%
# LOAD PACKAGES

import numpy as np
import gc

from nilearn import datasets, image, masking
import nibabel as nib 
import os

#%%
# DEFINE DOWNSAMPLING

# base_path = "D:/nsd_tram/natural-scenes-dataset" #if use WindowPC
base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset" #if use LaptopLinux

resolution = 5
interpmethod = "linear"

mni_template = datasets.load_mni152_template(resolution=resolution)
mni_brain_mask = datasets.load_mni152_brain_mask(resolution=resolution)

#%%
# PREPROCESS

subjects = range(1,4)
runs = [0]       # 1 and 14 are resting state, the others are task
                 # not applied to betas, set to [0] if want to use for betas
sessions = range(21, 31)       # include session 21 to 30 where all participants have resting-state data
mode = "betas" #or "timeseries" for resting state data 

for subj in subjects:
    for session in sessions:
        for run in runs:

            # load data and define output
            if mode == "timeseries":
                data_img = nib.load(os.path.join(base_path, "nsddata_timeseries_MNI", f"subj{subj:02d}_timeseries_session{session:02d}_run{run:02d}-func1pt0-to-MNI-cubic.nii.gz"))

                output_dir = os.path.join(base_path, "nsddata_preproc", "nsddata_timeseries")
                os.makedirs(output_dir, exist_ok=True)
                output_filename = os.path.join(output_dir,
                                          f"subj{subj:02d}_timeseries_session{session:02d}_run{run:02d}_MNI{resolution}mm_masked.nii.gz")
            
            elif mode == "betas":
                beta_img = nib.load(os.path.join(
                    base_path, "nsddata_betas", "ppdata", f"subj{subj:02d}", "MNI", "betas_fithrf",f"betas_session{session:02d}.nii.gz"
                ))

                output_dir = os.path.join(base_path, "nsddata_preproc", "nsddata_betas")
                os.makedirs(output_dir, exist_ok=True)
                output_filename = os.path.join(output_dir,
                                          f"subj{subj:02d}_betas_session{session:02d}_MNI{resolution}mm_masked.nii.gz")
            
                #transform to original form and threshold: zero out values above threshold to exclude extreme values
                data_img = image.math_img('(img / 300.0) * (img / 300.0 <= 30)', img=beta_img)
                del beta_img
                # threshold for betas set at 30
                # normal range is upto 10%, rare case to 30
                # sample screening show that threshold of 30% show: almost all points lie outside of the brain
                                                        # 20% show: some points lie inside the brain

            # downsample
            func = image.resample_to_img(data_img, mni_template, interpolation=interpmethod)
            del data_img
            
            # mask data
            masked_data = masking.apply_mask(func, mni_brain_mask) # remove non-brain tissue 
            masked_img = masking.unmask(masked_data, mni_brain_mask) # change shape back to 4D
            
            # Save as .nii.gz
            nib.save(masked_img, output_filename)
            
            # Verify by printing the shape of the data
            print(f"Saved {output_filename} with shape: {masked_img.shape}")
            
            del masked_data, masked_img
            gc.collect()

#%%
### EXTRACT CORRESPONDING SIGNALS OF SUBJECTS SEEING THE SAME IMAGES FROM NSD DATA ###

"""
In the NSD experiment, most participants were shown different sets of images, but there was a specific set of images that everyone saw. 
The following steps extract the beta values (which reflect brain responses) for these shared images and rearrange them into a new dataset for each participant. 
This ensures that all participants’ data follow the same image order, as if everyone had viewed the same images in the same sequence.

Since these common images were shown multiple times, the corresponding brain response data can be pooled together, providing multiple samples for each image. 
This repeated data is then split into training and testing sets.

This preprocessing is crucial for the hyperalignment algorithm, as it allows the algorithm to learn how brain activity patterns align across individuals based on a shared sequence of images. 
Without this alignment, applying transformations across participants who viewed different images would not make sense.
"""

