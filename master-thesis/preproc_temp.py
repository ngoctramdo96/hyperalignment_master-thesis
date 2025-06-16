"""
This script downsample and mask data based on MNI 5mm template provided by nilearn and export data in nii.gz
--- FIX For betas, it additionally changes betas to original version (percentage of change) since NSD author multiplied data by 300 and convert to int16 
--- FIX Finally, betas of common images seen by all participants are extract and orgnaized in train and test set
Check: https://cvnlab.slite.page/p/6CusMRYfk0/Functional-data-NSD)
Note: screening betas show that there are suspicous values after transformation
e.g percentage of change in signal of 109% (suggested clipping issue for int16 - range: [-32,768, 32,767])
"""


#%%
##### LOAD PACKAGES and DEFINE PATHS + OTHER PARAMETERS #####
#############################################
import os
from nilearn import datasets
from preproc_utils import * 

# base_path = "D:/nsd_tram/natural-scenes-dataset" #if use WindowPC
base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset" #if use LaptopLinux
nsd_timeseries_nuisance = os.path.join(base_path, "nsddata_timeseries","ppdata")
output_path = os.path.join(base_path, "nsddata_preproc")

# general:
subjects = range(1,2)
sessions = range(21, 22)       # include session 21 to 30 where all participants have resting-state data
data_type = "resting-state" # "betas" for betas data or "resting-state" for resting state data

# for downsampling
resolution = 5 # desired reoslution for downsampling 
interpmethod = "linear"
mni_template = datasets.load_mni152_template(resolution=resolution)
mni_brain_mask = datasets.load_mni152_brain_mask(resolution=resolution)
#%%
##### PRERPOCESS #####
######################

if data_type == "resting-state":
    runs = [1]       # 1 and 14 are resting state, the others are task
elif data_type == "betas":
    runs = range(2, 14)       # 1 and 14 are resting state, the others are task

for subject in subjects:
    for session in sessions:
        for run in runs:

            # Step 1: MNI1mm normalization - provided by NSD authors
            # normalized_data = mni_normalize_NSD(subject, session, run, data_path=base_path)
            nsd_timeseries_MNI = os.path.join(base_path, "nsddata_timeseries_MNI")
            normalized_data = nib.load(f'{nsd_timeseries_MNI}/subj{subject:02d}_timeseries_session{session:02d}_run{run:02d}-func1pt0-to-MNI-cubic.nii.gz' )
 
            # Step 2: 
            if data_type == "resting-state":
                # denoise by regress out motion and physiological signal
                denoised_data = denoise(subject, session, run, nuisance_path=nsd_timeseries_nuisance, fmri_data=normalized_data)
                del normalized_data
            
            elif data_type == "betas":
                pass
            
            # Step 3: Downsampling
            if data_type == "resting-state":
                downsampling(subject, session, run, data_type, output_path, mni_template, mni_brain_mask,
                                       save_output=True, resolution=resolution, interpmethod=interpmethod)
                del denoised_data

            elif data_type == "betas":
                pass

#%%

