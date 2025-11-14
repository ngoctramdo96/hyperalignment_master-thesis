#%%
##########################
##### LOAD PACKAGES ######
##########################

import numpy as np
np.float = float 
import os
import scipy.io
from collections import Counter

def extract_session_stimuli(mat_data_or_path, session_list, subjects, min_occurrences=2):
    """
    Extracts stimulus sequences for the given sessions across selected subjects,
    and returns common images seen by all subjects, that have been seen at least `min_occurrences` times.

    Parameters:
        mat_data_or_path (str or dict): Path to .mat file OR already-loaded dictionary.
        session_list (list): List of session to extract.
        subjects (list of int): List of subject to include.
        min_occurrences (int): Minimum number of occurrences for an image to be included as common.

    Returns:
        dict: Stimulus sequences for each subject, and common images.
    """
    # Load .mat file if needed
    if isinstance(mat_data_or_path, str):
        data = scipy.io.loadmat(mat_data_or_path)
    else:
        data = mat_data_or_path

    subjectim = data['subjectim']  # shape: (num_subjects, 10000) # all the images the subject saw - unique list
    masterordering = data['masterordering'].flatten() - 1  # shape: (30000,) # all the images the subject saw through out 40 session - timely ordered

    # Initialize a dictionary to hold combined sequences for each subject
    stimulus_indices_dict = {subj: {} for subj in subjects}

    # Initialize a dictionary to hold image counts for each subject
    image_count = {subj: Counter() for subj in subjects}

    # Take image sequences and count image occurence 
    for session in session_list:
        session_idx = session - 1  # Convert to 0-based index

        for subj in subjects:
            subj_img_seq = subjectim[subj-1, masterordering]  # shape: (30000,)
            stim_images = subj_img_seq[session_idx * 750: (session_idx + 1) * # each run has 900 trials, in which 750 contain stimuli
                                        750] 
            # Note: in betas data, only trial with stimuli are included (no need to consider for trials without stimuli)
            
            # Store the sequence for this session and subject
            stimulus_indices_dict[subj][session] = []
            stimulus_indices_dict[subj][session].append(stim_images)

            # Update the image count
            image_count[subj].update(stim_images)

    # Determine the common images seen by all participants across all sessions
    common_images = set()

    for subj in subjects:
        all_sequences = np.concatenate(
            [np.concatenate(stimulus_indices_dict[subj][session])
             for session in stimulus_indices_dict[subj]])

        if not common_images:
            common_images = set(all_sequences)
        else:
            # Take the intersection of the current subject with the common set
            common_images &= set(all_sequences)

    # Filter the common images to include only those that have been seen at least `min_occurrences` times
    common_images = [
        img for img in common_images
        if all(image_count[subject][img] >= min_occurrences
               for subject in subjects)
    ]

    return stimulus_indices_dict, common_images