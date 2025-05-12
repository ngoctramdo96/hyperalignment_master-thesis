#%%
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
################################
################################
################################

import scipy.io
import numpy as np

file_path = r'C:\Users\Tram\Desktop\hyperalignment_rfmri\nsd_expdesign.mat'

# Load the .mat file
exp_des = scipy.io.loadmat(file_path)

import scipy.io
import numpy as np

def extract_session_stimuli(mat_data_or_path, session, subjects):
    """
    Extracts a single 900-trial stimulus sequence for the given session across selected subjects,
    filling in 0s for non-stimulus trials.

    Parameters:
        mat_data_or_path (str or dict): Path to .mat file OR already-loaded dictionary.
        session (int): 1-based session number to extract.
        subjects (list of int): Subject indices to include.

    Returns:
        dict: {subject_index: np.ndarray of stimulus indices for that session}
              Each array is length 900.
    """
    # Load .mat file if needed
    if isinstance(mat_data_or_path, str):
        data = scipy.io.loadmat(mat_data_or_path)
    else:
        data = mat_data_or_path

    subjectim = data['subjectim']                # shape: (num_subjects, 10000)
    masterordering = data['masterordering'].flatten() - 1  # shape: (30000,)
    stimpattern = data['stimpattern']            # shape: (40, 12, 75)

    session_idx = session - 1  # 0-based session index
    stim_mask = stimpattern[session_idx].flatten()  # shape: (900,)

    stimulus_indices_dict = {}

    for subj in subjects:
        subj_img_seq = subjectim[subj, masterordering]  # shape: (30000,)
        stim_images = subj_img_seq[session_idx * 750 : (session_idx + 1) * 750]

        full_seq = np.zeros(900, dtype=int)
        full_seq[stim_mask == 1] = stim_images

        stimulus_indices_dict[subj] = full_seq

    return stimulus_indices_dict


#%%
stim_data = extract_session_stimuli(exp_des, session=21, subjects=[0, 1])

#%%
session_range = range(21, 31)
subjects=[0, 1]

# Initialize dictionary to hold combined sequences for each subject
stimulus_indices_dict = {subj: [] for subj in range(data['subjectim'].shape[0])}

# Loop through each session and extract sequences
for session in session_range:
    session_data = extract_session_stimuli(data, session=session, subjects=subjects)
    
    for subj in subjects:
        stimulus_indices_dict[subj].append(session_data[subj])
        
# Initialize list to store non-zero image indices for each subject
subject_sets = []

# Loop through subjects and get the unique, non-zero image indices
for subj in subjects:
    full_sequence = np.concatenate(stimulus_indices_dict[subj])  # Combine sequences for all sessions
    non_zero_images = set(full_sequence[full_sequence != 0])  # Remove zeros (non-stimulus trials)
    subject_sets.append(non_zero_images)
    
    
#%%
import numpy as np
import scipy.io

import numpy as np
import scipy.io
from collections import Counter

def extract_session_stimuli(mat_data_or_path, session_list, subjects, min_occurrences=2):
    """
    Extracts stimulus sequences for the given sessions across selected subjects, 
    and also returns common images seen by all subjects during these sessions,
    that have been seen at least `min_occurrences` times.

    Parameters:
        mat_data_or_path (str or dict): Path to .mat file OR already-loaded dictionary.
        session_list (list): List of session numbers to extract.
        subjects (list of int): List of subject indices to include.
        min_occurrences (int): Minimum number of occurrences for an image to be included as common.
    
    Returns:
        dict: Stimulus sequences for each subject.
        list: List of common images seen at least `min_occurrences` times.
    """
    # Load .mat file if needed
    if isinstance(mat_data_or_path, str):
        data = scipy.io.loadmat(mat_data_or_path)
    else:
        data = mat_data_or_path

    subjectim = data['subjectim']                # shape: (num_subjects, 10000)
    masterordering = data['masterordering'].flatten() - 1  # shape: (30000,)
    stimpattern = data['stimpattern']            # shape: (40, 12, 75)

    # Initialize a dictionary to hold combined sequences for each subject
    stimulus_indices_dict = {subj: {} for subj in subjects}

    # Dictionary to count occurrences of each image across all subjects and sessions
    image_count = Counter()

    # Loop through each session in the session_list
    for session in session_list:
        session_idx = session - 1  # Convert to 0-based index
        stim_mask = stimpattern[session_idx].flatten()  # shape: (900,)

        for subj in subjects:
            subj_img_seq = subjectim[subj, masterordering]  # shape: (30000,)
            stim_images = subj_img_seq[session_idx * 750 : (session_idx + 1) * 750]

            full_seq = np.zeros(900, dtype=int)
            full_seq[stim_mask == 1] = stim_images

            # Store the sequence for this session and subject
            stimulus_indices_dict[subj][session] = []
            stimulus_indices_dict[subj][session].append(full_seq)

            # Update the image count based on non-zero stimuli
            non_zero_images = full_seq[full_seq != 0]
            image_count.update(non_zero_images)

    # Now calculate the common images seen by both participants across all sessions
    common_images = set()

    # For the first subject, initialize the common_images set with their non-zero images
    for subj in subjects:
        all_sequences = np.concatenate([np.concatenate(stimulus_indices_dict[subj][session]) for session in stimulus_indices_dict[subj]])
        
        # Get the set of non-zero images (stimuli) for this subject
        non_zero_images = set(all_sequences[all_sequences != 0])
        
        if not common_images:
            common_images = non_zero_images
        else:
            # Take the intersection of the current subject's non-zero images with the common set
            common_images &= non_zero_images

    # Filter the common images to include only those that have been seen at least `min_occurrences` times
    common_images = [img for img in common_images if image_count[img] >= min_occurrences]

    return stimulus_indices_dict, common_images


#%%
session_list = range(21, 31)
subjects = [0, 1]
min_occurrences = 2

stimulus_indices_dict, common_images = extract_session_stimuli(data, session_list, subjects, min_occurrences)

print("Common images seen at least twice:", common_images)
