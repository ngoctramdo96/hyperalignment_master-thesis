"""
EXTRACT CORRESPONDING SIGNALS OF SUBJECTS SEEING THE SAME IMAGES FROM NSD DATA

In the NSD experiment, most participants were shown different sets of images, but there was a specific set of images that everyone saw. 
The following steps extract the beta values (which reflect brain responses) for these shared images and rearrange them into a new dataset for each participant. 
This ensures that all participants’ data follow the same image order, as if everyone had viewed the same images in the same sequence.

Since these common images were shown multiple times, the corresponding brain response data can be pooled together, providing multiple samples for each image. 
This repeated data is then split into training and testing sets.

This preprocessing is crucial for the hyperalignment algorithm, as it allows the algorithm to learn how brain activity patterns align across individuals based on a shared sequence of images. 
Without this alignment, applying transformations across participants who viewed different images would not make sense.
"""

#%%
### PACKAGES AND FUNCTIONS ####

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

    subjectim = data['subjectim']  # shape: (num_subjects, 10000) # all the images the subject saw - unique list
    masterordering = data['masterordering'].flatten() - 1  # shape: (30000,) # all the images the subject saw through out 40 session - timely ordered

    # Initialize a dictionary to hold combined sequences for each subject
    stimulus_indices_dict = {subj: {} for subj in subjects}

    # Initialize a dictionary to hold image counts for each subject
    image_count = {subj: Counter() for subj in subjects}

    # Loop through each session in the session_list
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

    # Now calculate the common images seen by both participants across all sessions
    common_images = set()

    # For the first subject, initialize the common_images set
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


def create_train_test_dict(stimulus_indices_dict, common_images, subjects):
    """
    Organizes exp_des into training and test sets, ensuring the same common images are present in both sets for each subject.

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

        for session in subject_exp_des.keys():
            session_stimuli = subject_exp_des[session][0]

            for trial, image_id in enumerate(session_stimuli):

                if image_id in common_images and image_id != 0:
                    common_images_location.append(
                        (image_id, session, trial))

        # Distribute the (image_id, session, trial) into training and test sets.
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

    # for test common key only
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
        
        # TRAIN DATA
        trial_data_list_train = []
        example_affine = None

        for _, sessions_trials in train_set[subj].items():
            for session, trial in sessions_trials:
                #fix me - allow loading all runs and concatenate runs
                nifti_file = os.path.join(nifti_folder,
                                          f"subj{subj:02d}_betas_session{session:02d}.nii.gz")
                img = nib.load(nifti_file)
                if example_affine is None:
                    example_affine = img.affine
                img_data = img.slicer[:, :, :, trial].get_fdata()
                trial_data_list_train.append(img_data)

        train_data[subj] = np.stack(trial_data_list_train, axis=3) # Combine along the last axis (time/trials)

        # TEST DATA
        trial_data_list_test = []
        for _, sessions_trials in test_set[subj].items():
            
            for session, trial in sessions_trials:
                nifti_file = os.path.join(nifti_folder,
                                          f"subj{subj:02d}_betas_session{session:02d}_MNI5mm_masked.nii.gz")
                img = nib.load(nifti_file)
                trial_data_list_test.append(img.slicer[:, :, :, trial].get_fdata())
        
        test_data[subj] = np.stack(trial_data_list_test, axis=3)  # Combine along the last axis (time/trials)

        # Save data as nifti
        train_nifti = nib.Nifti1Image(train_data[subj], affine=example_affine)
        test_nifti = nib.Nifti1Image(test_data[subj], affine=example_affine)

        os.makedirs(output_folder, exist_ok=True)
        nib.save(train_nifti, os.path.join(output_folder, f"subj{subj:02d}_train.nii.gz"))
        nib.save(test_nifti, os.path.join(output_folder, f"subj{subj:02d}_test.nii.gz"))

    return train_data, test_data

#%%
### REORDER ###

# base_path = "D:/nsd_tram/natural-scenes-dataset" #if use WindowPC
base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset" #if use LaptopLinux

exp_des = scipy.io.loadmat(os.path.join(base_path, 'nsddata', 'experiments', 'nsd', 'nsd_expdesign.mat'))
session_range = range(1, 41)
subjects = range(1,9)

# Extract stimulus exp_des and common images
stimulus_indices_dict, common_images = extract_session_stimuli(
    exp_des, session_range, subjects, min_occurrences=2)

# Create training and test exp_des dictionary
train_set, test_set = create_train_test_dict(
    stimulus_indices_dict, common_images, subjects)

#%%
# Take data
nifti_folder = os.path.join(base_path, "nsddata_preproc", "nsddata_betas")
output_folder = os.path.join(nifti_folder, "train_test")
train_data, test_data = extract_data(train_set, test_set, nifti_folder, subjects, output_folder=output_folder)

#%%