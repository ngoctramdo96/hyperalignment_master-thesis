#%%
### LOAD PACKAGES AND DATA ###

import os 
import nibabel as nib
from nilearn.glm.first_level import FirstLevelModel

# base_path = "D:/nsd_tram/natural-scenes-dataset" #if use WindowPC
base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset" #if use LaptopLinux
nsd_timeseries_MNI = os.path.join(base_path, "nsddata_timeseries_MNI")


#%%
subject = 1
session = 21
run = 1

fmri_img = nib.load(f'{nsd_timeseries_MNI}/subj{subject:02d}_timeseries_session{session:02d}_run{run:02d}-func1pt0-to-MNI-cubic.nii.gz')

#%%
# load confound


glm = FirstLevelModel(t_r=1, hrf_model="glover")
glm = glm.fit(fmri_img, events=events_df, confounds=confounds)



