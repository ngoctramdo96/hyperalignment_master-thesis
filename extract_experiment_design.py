import scipy.io
import numpy as np

file_path = r'C:\Users\Tram\Desktop\hyperalignment_rfmri\nsd_expdesign.mat'

# Load the .mat file
data = scipy.io.loadmat(file_path)

"""
<subjectim> is 8 x 10000 with indices of images (relative to 73k). 
the first 1000 are the common shared 1000 images. it turns out that the indices 
for these 1000 are in sorted order. this is for simplicity, and there is no 
significance to the order (since the order in which the 1000 images are shown
is randomly determined). the remaining 9000 for each subject are in a randomized 
non-sorted order.

<masterordering> is 1 x 30000 with the sequence of trials (indices relative to 10k)

<stimpattern> is 40 sessions x 12 runs x 75 trials. elements are 0/1 indicating when 
stimulus trials actually occur. note that the same <stimpattern> is used for all subjects.

<sharedix> is 1 x 1000 with sorted indices of the shared images (relative to 73k)

<basiccnt> is 3 x 40 where we calculate, for each scan session separately, 
the number of distinct images in that session that have a number of presentations 
equal to the row index.

"""

# Extract variables
subjectim = data['subjectim']        # shape (8, 10000) # 10000 images (ids) shown to each of the 8 subjects 
masterordering = data['masterordering'].flatten() - 1  # shape (30000,), 1-based  # ordering of 30000 trials with stimuli
stimpattern = data['stimpattern']    # shape (40, 12, 75) # shape session x runs x trials - boolean stating whether a stimulus was shown or not 

#%% 
################ OPTION 1 #############
################ ONE RUN ##############

# Parameters
session = 21
real_run_number = 2  # corresponds to first stimulus run


stim_run_index = real_run_number - 2  # 0-based index in stimpattern


stimulus_indices = {}

# For each subject, get the stimulus sequence for this session and run
for subj in [0, 1]:
    # PREP GLOBAL: sequence of images in all sessions and runs 
    subj_img_global_seq = subjectim[subj, masterordering] 
    
    # PREP RUN: starting point of the trials in that session and run - used to index the global sequence
    trial_offset = (session - 1) * 12 * 75 + stim_run_index * 75
    
    # Index the 75 stimulus trials for this session/run from the global masterordering
    stimulus_indices[subj] = subj_img_global_seq[trial_offset:trial_offset + 75]

#%% 
################ OPTION 2 #############
################ ALL ##################

stimulus_indices = []
for subj in [0, 1]:
    # PREP GLOBAL: sequence of images in all sessions and runs 
    stimulus_indices.append(subjectim[subj, masterordering])

common_images = np.intersect1d(stimulus_indices[0], stimulus_indices[1])

# Print results
print("Number of common images:", len(common_images))
print("Common images:", common_images)


    
#%%
from collections import Counter
sharedix = data['sharedix'].flatten()   

# Get full 30,000 sequence of image IDs shown to each subject
full_sequences = [subjectim[subj, masterordering] for subj in [0, 1]]

# Count occurrences of each shared image
for subj in [0, 1]:
    counts = Counter(full_sequences[subj])
    print(f"\nSubject {subj+1}:")
    for img_id in sharedix:
        print(f"Image {img_id}: {counts[img_id]} times")
        
#%%

session = 21
session_index = session - 1

# Get the mask of trials with stimulus in session 21 (shape: 12 runs × 75 trials)
session_mask = stimpattern[session_index]  # shape (12, 75)
session_mask_flat = session_mask.flatten()  # shape (900,)
stim_trial_indices = np.where(session_mask_flat == 1)[0]  # 0-based indices within session

# Compute global trial indices for this session
session_start_idx = session_index * 12 * 75
global_trial_indices = session_start_idx + stim_trial_indices

# Extract image IDs shown to each subject in this session
subject_images = []
for subj in [0, 1]:
    sequence = subjectim[subj, masterordering]  # subject’s 30000 trial image sequence
    session_images = sequence[global_trial_indices]
    subject_images.append(session_images)

# Find and print common images in session 21
common_images = np.intersect1d(subject_images[0], subject_images[1])
print("Number of common images in session 21:", len(common_images))
print("Common images in session 21:", common_images)

#%%

