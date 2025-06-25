#%%
### LOAD PACKAGES AND DATA ###

import os
import pandas as pd
import numpy as np
import nibabel as nib
from nilearn.glm.first_level import FirstLevelModel
import scipy

base_path = "D:/nsd_tram/natural-scenes-dataset" #if use WindowPC
# base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset" #if use LaptopLinux
nsd_timeseries_MNI = os.path.join(base_path, "nsddata_timeseries_MNI")

#%%
import numpy as np
import pandas as pd

design = np.loadtxt('design_session21_run13.tsv', delimiter='\t')

# TR (Repetition Time)
tr = 1.0
# note from nsd author
# The final result of pre-processing was volumetric fMRI time-series data in subject-native space. Two versions were
# generated: the standard-resolution version was prepared at a spatial resolution of 1.8 mm and a temporal resolution of
# 1.333 s, whereas the high-resolution version was prepared at a spatial resolution of 1 mm and a temporal resolution of
# 1.000 s - which is the version I use now so tr=1 

# Find volumes with stimuli
stimulus_vols = np.where(design != 0)[0]
onsets = stimulus_vols * tr
image_ids = design[stimulus_vols].astype(int)

# Unique trial labels
trial_types = [f"trial_{i+1:03d}" for i in range(len(stimulus_vols))]

events_df = pd.DataFrame({
    'onset': onsets,
    'duration': 3.0,
    'trial_type': trial_types,   # Unique trial regressor
    'image_id': image_ids        # Keep image id for reference
})
#%%
# test design matrix 
from nilearn.glm.first_level import make_first_level_design_matrix
from nilearn.plotting import plot_design_matrix

frame_times = np.arange(len(design)) * tr
design_matrix = make_first_level_design_matrix(
    frame_times,
    events=events_df,
    hrf_model="glover",
    drift_model="cosine"
    # add_regs=confounds_df.values, add_reg_names=confounds_df.columns.tolist()
)
plot_design_matrix(design_matrix)


#%%
#load confound 
glm = FirstLevelModel(t_r=1, hrf_model="glover", high_pass=0.01, drift_model="cosine")
glm = glm.fit(fmri_img, events=events_df,confounds=confounds)





