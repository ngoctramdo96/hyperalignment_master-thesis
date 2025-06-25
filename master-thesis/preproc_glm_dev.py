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
TR = 1.0

# Find volumes with stimuli
stimulus_vols = np.where(design > 0)[0]
onsets = stimulus_vols * TR

# Create trial labels (1 regressor per trial)
events_df = pd.DataFrame({
    'onset': onsets,
    'duration': [3.0] * len(onsets),  # 3 seconds per stimulus trial
    'trial_type': [f"trial_{i:03d}" for i in range(len(onsets))]
})

# Optional: Add image ID for reference (not required by GLM)
events_df['image_id'] = design[stimulus_vols].astype(int)

print(events_df.head())

#%%


# Load functional image
func_img = nib.load("path_to_func.nii.gz")  # or use nibabel.load if needed
n_scans = func_img.shape[-1]
tr=1
frame_times = np.arange(n_scans) * tr


# note from nsd author
# The final result of pre-processing was volumetric fMRI time-series data in subject-native space. Two versions were
# generated: the standard-resolution version was prepared at a spatial resolution of 1.8 mm and a temporal resolution of
# 1.333 s, whereas the high-resolution version was prepared at a spatial resolution of 1 mm and a temporal resolution of
# 1.000 s - which is the version I use now so tr=1 
#%%
# old code of mine
events_df = pd.DataFrame(columns=['onset', 'duration', 'trial_type'])

events_df['trial_type'] = ['image_%03d' % i for i in range(len(events_df))]


# loop through all condition, use start time of each condition to sort the onset in different condition.

# determine morph level:
for i, name in enumerate(n[0] for n in onsets_data['names'][0] if "morph" in n[0]):
    current_onset = onsets_data['onsets'][0][i].squeeze()
    onset.extend(current_onset)
    
    # quantify morph level 
    modulation_factor = int(name.split("_")[1])/int(name.split("_")[2])
    modulation_factor = int(name.split("_")[1])/100
    modulation.extend([modulation_factor]*len(current_onset))
    
    modulation_ori.extend([name]*len(current_onset))

events_df['modulation_ori']=modulation_ori
events_df['onset']=onset
events_df['modulation']=modulation
events_df['modulation']-=events_df['modulation'].mean()
events_df['duration']=1

# determine emotion of stimuli in each trial 
bins = sorted([o[0][0] for o in onsets_data['onsets'][0][5:]])
labels = [n[0] for n in onsets_data['names'][0] if "morph" not in n[0]]
bins.append(max(events_df['onset'])+0.01)

events_df['trial_type'] = pd.cut(events_df['onset'], bins=bins, labels=labels, right=False)
events_df['trial_type'] = events_df['trial_type'].astype(str)
events_df = events_df.sort_values(by="onset", ascending=True).reset_index(drop=True)
#%%
# load confound

glm = FirstLevelModel(t_r=1, hrf_model="glover")
glm = glm.fit(fmri_img, events=events_df, confounds=confounds)



