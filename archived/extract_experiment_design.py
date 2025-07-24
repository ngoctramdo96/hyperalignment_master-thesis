#%%

# Load the .mat file
exp_des = scipy.io.loadmat(file_path)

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
subjectim = exp_des['subjectim']        # shape (8, 10000) # 10000 images (ids) shown to each of the 8 subjects 
masterordering = exp_des['masterordering'].flatten() - 1  # shape (30000,), 1-based  # ordering of 30000 trials with stimuli
stimpattern = exp_des['stimpattern']    # shape (40, 12, 75) # shape session x runs x trials - boolean stating whether a stimulus was shown or not 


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

def extract_session_stimuli(mat_exp_des_or_path, session, subjects):
    """
    Extracts a single 900-trial stimulus sequence for the given session across selected subjects,
    filling in 0s for non-stimulus trials.

    Parameters:
        mat_exp_des_or_path (str or dict): Path to .mat file OR already-loaded dictionary.
        session (int): 1-based session number to extract.
        subjects (list of int): Subject indices to include.

    Returns:
        dict: {subject_index: np.ndarray of stimulus indices for that session}
              Each array is length 900.
    """
    # Load .mat file if needed
    if isinstance(mat_exp_des_or_path, str):
        exp_des = scipy.io.loadmat(mat_exp_des_or_path)
    else:
        exp_des = mat_exp_des_or_path

    subjectim = exp_des['subjectim']                # shape: (num_subjects, 10000)
    masterordering = exp_des['masterordering'].flatten() - 1  # shape: (30000,)
    stimpattern = exp_des['stimpattern']            # shape: (40, 12, 75)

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
stim_exp_des = extract_session_stimuli(exp_des, session=21, subjects=[0, 1])

#%%
session_range = range(21, 31)
subjects=[0, 1]

# Initialize dictionary to hold combined sequences for each subject
stimulus_indices_dict = {subj: [] for subj in range(exp_des['subjectim'].shape[0])}

# Loop through each session and extract sequences
for session in session_range:
    session_exp_des = extract_session_stimuli(exp_des, session=session, subjects=subjects)
    
    for subj in subjects:
        stimulus_indices_dict[subj].append(session_exp_des[subj])
        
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

def extract_session_stimuli(mat_exp_des_or_path, session_list, subjects, min_occurrences=2):
    """
    Extracts stimulus sequences for the given sessions across selected subjects, 
    and also returns common images seen by all subjects during these sessions,
    that have been seen at least `min_occurrences` times.

    Parameters:
        mat_exp_des_or_path (str or dict): Path to .mat file OR already-loaded dictionary.
        session_list (list): List of session numbers to extract.
        subjects (list of int): List of subject indices to include.
        min_occurrences (int): Minimum number of occurrences for an image to be included as common.
    
    Returns:
        dict: Stimulus sequences for each subject.
        list: List of common images seen at least `min_occurrences` times.
    """
    # Load .mat file if needed
    if isinstance(mat_exp_des_or_path, str):
        exp_des = scipy.io.loadmat(mat_exp_des_or_path)
    else:
        exp_des = mat_exp_des_or_path

    subjectim = exp_des['subjectim']                # shape: (num_subjects, 10000)
    masterordering = exp_des['masterordering'].flatten() - 1  # shape: (30000,)
    stimpattern = exp_des['stimpattern']            # shape: (40, 12, 75)

    # Initialize a dictionary to hold combined sequences for each subject
    stimulus_indices_dict = {subj: {} for subj in subjects}

    # Dictionary to count occurrences of each image across all subjects and sessions
    image_count = Counter()

    # Loop through each session in the session_list
    for session in session_list:
        session_idx = session - 1  # Convert to 0-based index
        stim_mask = stimpattern[session_idx].flatten()  # shape: (900,)

        for subj in subjects:
            subj_img_seq = subjectim[subj-1, masterordering]  # shape: (30000,)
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
exp_des = scipy.io.loadmat("nsd_expdesign.mat")

session_list = range(21, 31)
subjects = range(3)
min_occurrences = 2

stimulus_indices_dict, common_images = extract_session_stimuli(exp_des, session_list, subjects, min_occurrences)
stimulus_indices_dict, common_images = extract_session_stimuli(exp_des, session_list, subjects, min_occurrences)

print("Common images seen at least twice:", common_images)

#%%
########################
########################
########################
### CURRENT VERSION ####

import scipy.io
import numpy as np
from collections import Counter
import os
import nibabel as nib

def extract_session_stimuli(mat_data_or_path, session_list, subjects, min_occurrences=2):
    """
    Extracts stimulus sequences for the given sessions across selected subjects,
    and returns common images seen by all subjects, that have been seen at least `min_occurrences` times.

    Parameters:
        mat_data_or_path (str or dict): Path to .mat file OR already-loaded dictionary.
        session_list (list): List of session numbers to extract.
        subjects (list of int): List of subject indices to include.
        min_occurrences (int): Minimum number of occurrences for an image to be included as common.

    Returns:
        dict: Stimulus sequences for each subject, and common images.
    """
    # Load .mat file if needed
    if isinstance(mat_data_or_path, str):
        data = scipy.io.loadmat(mat_data_or_path)
    else:
        data = mat_data_or_path

    subjectim = data['subjectim']  # shape: (num_subjects, 10000)
    masterordering = data['masterordering'].flatten() - 1  # shape: (30000,)
    stimpattern = data['stimpattern']  # shape: (40, 12, 75)

    # Initialize a dictionary to hold combined sequences for each subject
    stimulus_indices_dict = {subj: {} for subj in subjects}

    # Initialize a dictionary to hold image counts for each subject
    image_count = {subj: Counter() for subj in subjects}

    # Loop through each session in the session_list
    for session in session_list:
        session_idx = session - 1  # Convert to 0-based index
        stim_mask = stimpattern[session_idx].flatten()  # shape: (900,)

        for subj in subjects:
            subj_img_seq = subjectim[subj+1, masterordering]  # shape: (30000,)
            stim_images = subj_img_seq[session_idx * 750: (session_idx + 1) *
                                        750]

            # Store the sequence for this session and subject
            stimulus_indices_dict[subj][session] = []
            stimulus_indices_dict[subj][session].append(stim_images)

            # Update the image count
            image_count[subj].update(stim_images)

    # Now calculate the common images seen by both participants across all sessions
    common_images = set()

    # For the first subject, initialize the common_images set with their non-zero images
    for subj in subjects:
        all_sequences = np.concatenate(
            [np.concatenate(stimulus_indices_dict[subj][session])
             for session in stimulus_indices_dict[subj]])

        if not common_images:
            common_images = set(all_sequences)
        else:
            # Take the intersection of the current subject's non-zero images
            # with the common set
            common_images &= set(all_sequences)

    # Filter the common images to include only those that have been seen
    # at least `min_occurrences` times
    common_images = [
        img for img in common_images
        if all(image_count[subject][img] >= min_occurrences
               for subject in subjects)
    ]

    return stimulus_indices_dict, common_images


def create_train_test_dict(stimulus_indices_dict, common_images, subjects):
    """
    Organizes exp_des into training and test sets, ensuring the same common images
    are present in both sets for each subject.

    Parameters:
        stimulus_indices_dict (dict):  {subject: {session: [stim_indices_array]}}
        common_images (list): List of common image IDs.
        subjects (list): List of subject IDs.
    """
    # Initialize the result dictionary
    train_set = {subj: {} for subj in subjects}
    test_set = {subj: {} for subj in subjects}

    for subj in subjects:
        # Get all stimulus exp_des for this subject
        subject_exp_des = stimulus_indices_dict[subj]

        # Create a list to store (image_id, session, trial) tuples
        common_images_location = []

        for session in subject_exp_des.keys():  # Iterate through sessions.
            # session_runs is a list of length 1, containing the 900-element array.
            session_stimuli = subject_exp_des[session][0]  # Get the 900 element array

            for trial, image_id in enumerate(session_stimuli):
                if image_id in common_images and image_id != 0:
                    common_images_location.append(
                        (image_id, session, trial))

        # Distribute the (image_id, session, trial) tuples into training and test sets.
        for image_id in common_images:
            # Collect all occurrences of this image_id
            image_occurrences = [
                item for item in common_images_location if item[0] == image_id
            ]

            # Separate into training and test.
            num_occurrences = len(image_occurrences)
            if num_occurrences > 0:
                train_items = image_occurrences[:1]
                test_items = image_occurrences[1:2]

                # Store with image_id as key
                train_set[subj][image_id] = [(session, trial) for _, session, trial in train_items]
                test_set[subj][image_id] = [(session, trial) for _, session, trial in test_items]
            else:
                print(f"Warning: Image {image_id} not found for subject {subj}")

    return train_set, test_set


def extract_data(train_set, test_set, nifti_folder, subjects, output_folder): 
    """
    Extracts data from NIfTI files based on the provided training and test sets.
    Checks if all subjects have the same image IDs in their training and test sets.
    Combines the extracted data along the trial dimension for each subject.

    Parameters:
        train_test_dict (dict): A dictionary containing the training and test
            sets for each subject, structured as:
            {subject: {'training': {image_id: [(session, trial), ...]},
                       'test': {image_id: [(session, trial), ... ]}}}
        nifti_folder (str): Path to the folder containing the NIfTI files.
        subjects (list): List of subject IDs.

    Returns:
        dict: A dictionary where keys are subject IDs, and values are dictionaries
              containing 'training_data' and 'test_data'.  Each of these
              'training_data' and 'test_data' is a 4D numpy array (x, y, z, num_trials).
    """
    train_data = {}
    test_data = {}
    train_ids = train_set[subjects[0]].keys()
    test_ids = test_set[subjects[0]].keys()

    for subj in subjects:
        train_data[subj] = {}
        test_data[subj] = {}
        
        subj_train_ids = train_set[subj].keys()
        subj_test_ids = test_set[subj].keys()
        
        if subj_train_ids != train_ids:
            raise ValueError(f"Subject {subj} has different training image order than subject {subjects[0]}")
        if subj_test_ids != test_ids:
            raise ValueError(f"Subject {subj} has different test image order than subject {subjects[0]}")
        if train_ids != test_ids:
            raise ValueError(f"Please reorder the image IDs so that the train and test set have the same image order.")
        
        trial_data_list_train = []
        example_affine = None

        for _, sessions_trials in train_set[subj].items():
            for session, trial in sessions_trials:
                nifti_file = os.path.join(nifti_folder,
                                          f"subj{subj:02d}_betas_session{session:02d}_MNI5mm_masked.nii.gz")
                img = nib.load(nifti_file)
                if example_affine is None:
                    example_affine = img.affine
                img_data = img.slicer[:, :, :, trial].get_fdata()
                trial_data_list_train.append(img_data)

        train_data[subj] = np.stack(trial_data_list_train, axis=3) # Combine along the last axis (time/trials)

        trial_data_list_test = []
        for _, sessions_trials in test_set[subj].items():
            
            for session, trial in sessions_trials:
                nifti_file = os.path.join(nifti_folder,
                                          f"subj{subj:02d}_betas_session{session:02d}_MNI5mm_masked.nii.gz")
                img = nib.load(nifti_file)
                trial_data_list_test.append(img.slicer[:, :, :, trial].get_fdata())
        
        test_data[subj] = np.stack(trial_data_list_test, axis=3)  # Combine along the last axis (time/trials)

        # # Save data as nifti - FIX ME 
        train_nifti = nib.Nifti1Image(train_data[subj], affine=example_affine)
        test_nifti = nib.Nifti1Image(test_data[subj], affine=example_affine)

        os.makedirs(output_folder, exist_ok=True)
        nib.save(train_nifti, os.path.join(output_folder, f"subj{subj:02d}_train.nii.gz"))
        nib.save(test_nifti, os.path.join(output_folder, f"subj{subj:02d}_test.nii.gz"))

    return train_data, test_data


#%%
base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset" #if use LaptopLinux

file_path = os.path.join(base_path, 'nsddata', 'experiments', 'nsd', 'nsd_expdesign.mat')
exp_des = scipy.io.loadmat(file_path)
session_range = range(21, 23)
subjects = range(1,3)

# Extract stimulus exp_des and common images
stimulus_indices_dict, common_images = extract_session_stimuli(
    exp_des, session_range, subjects, min_occurrences=2)

# Create training and test exp_des dictionary
train_set, test_set = create_train_test_dict(
    stimulus_indices_dict, common_images, subjects)

# # Take data
nifti_folder = os.path.join(base_path, "nsddata_preproc", "nsddata_betas")
output_folder = os.path.join(nifti_folder, "train_test")
train_data, test_data = extract_data(train_set, test_set, nifti_folder, subjects, output_folder=output_folder)