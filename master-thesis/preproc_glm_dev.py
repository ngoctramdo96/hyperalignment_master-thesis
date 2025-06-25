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
# old code of mine
events_df = pd.DataFrame(columns=['onset', 'duration', 'trial_type'])

onset = []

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



