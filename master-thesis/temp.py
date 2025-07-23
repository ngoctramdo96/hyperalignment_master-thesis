"""
This script preprocess resting-state and task fMRI data 

RESTING STATE:
1. MNI normalized in 1mm template 
2. Clean data for motion signal, cardiac and respiratory signal, detrend, band-pass filter
3. Dowmsample to MNI5mm 

TASK DATA
1. MNI normalized in 1mm template 
2. GLM + clean data for motion signal, cardiac and respiratory signal, detrend, filter
3. Dowmsample to MNI5mm 
4. Betas of common images seen by all participants are extract and organized in train and test set

TASK DATA - pick 2 random runs to clean - serve another type of hyperalignment later
1. MNI normalized in 1mm template 
2. Clean data for motion signal, cardiac and respiratory signal, detrend, filter
3. Dowsample to MNI5mm 
"""


#%%
##### LOAD PACKAGES and DEFINE PATHS + OTHER PARAMETERS #####
#############################################################
import os
from nilearn import datasets
from preproc_utils import * 
import random 

# base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset" #if use LaptopLinux
base_path = "D:/nsd_tram/natural-scenes-dataset" #if use WindowPC

# general:
subjects = [6]
sessions = [25]       # include session 21 to 30 where all participants have resting-state data
run_rest = [1, 14]
run_task = range(2, 14)

# for downsampling 
resolution = 5 # desired resolution for downsampling 
interpmethod = "nearest"
mni_template = datasets.load_mni152_template(resolution=resolution)
mni_brain_mask = datasets.load_mni152_brain_mask(resolution=resolution)


#%%
##### PRERPOCESS RESTING STATE DATA #####
#########################################

for subject in subjects:
    for session in sessions:
        for run in run_rest:
            print('Subject: ', subject)
            print('Session: ', session)
            print("Run: ", run)

            # Step 1: MNI1mm normalization
            print("Normalizing...")
            mni_normalize_NSD(subject, session, run, base_path=base_path)

#%%
##### PRERPOCESS TASK DATA #####
################################
for subject in subjects:
    for session in sessions:

        # pick two runs from task run to serve task fc
        random_runs_for_task_fc = random.sample(run_task, 2)
        print(random_runs_for_task_fc)

        for run in run_task:
            print('Subject: ', subject)
            print('Session: ', session)
            print("Run: ", run)

            # Step 1: MNI1mm normalization
            print("Normalizing...")
            mni_normalize_NSD(subject, session, run, base_path=base_path)
