#%%
# LOAD PACKAGES
import numpy as np
import neurokit2 as nk
import pandas as pd
import os
import nibabel as nib
from nilearn import image, masking
np.float = float 
import scipy.io
from collections import Counter

#%%
def create_train_test_dict(mat_data_or_path, session_list, subjects, min_occurrences=2):
    """
    Extracts stimulus sequences for given sessions across selected subjects, finds common images
    seen at least `min_occurrences` times, and organizes them into training and test sets.

    Parameters:
        mat_data_or_path (str or dict): Path to .mat file OR already-loaded dictionary.
        session_list (list): List of session numbers to extract.
        subjects (list of int): List of subject indices to include.
        min_occurrences (int): Minimum number of occurrences for an image to be included as common.

    Returns:
        train_set (dict): {subject: {image_id: [(session, trial)]}}
        test_set (dict): {subject: {image_id: [(session, trial)]}}
    """
    # Load .mat file if needed
    if isinstance(mat_data_or_path, str):
        data = scipy.io.loadmat(mat_data_or_path)
    else:
        data = mat_data_or_path

    subjectim = data['subjectim']
    masterordering = data['masterordering'].flatten() - 1

    stimulus_indices_dict = {subj: {} for subj in subjects}
    image_count = {subj: Counter() for subj in subjects}

    # Extract stimuli per session and subject
    for session in session_list:
        session_idx = session - 1

        for subj in subjects:
            subj_img_seq = subjectim[subj-1, masterordering]
            stim_images = subj_img_seq[session_idx * 750: (session_idx + 1) * 750]

            stimulus_indices_dict[subj][session] = []
            stimulus_indices_dict[subj][session].append(stim_images)
            image_count[subj].update(stim_images)

    # Calculate common images seen by all subjects at least `min_occurrences` times
    common_images = set()
    for subj in subjects:
        all_sequences = np.concatenate(
            [np.concatenate(stimulus_indices_dict[subj][session])
             for session in stimulus_indices_dict[subj]])
        if not common_images:
            common_images = set(all_sequences)
        else:
            common_images &= set(all_sequences)

    common_images = [
        img for img in common_images
        if all(image_count[subject][img] >= min_occurrences for subject in subjects)
    ]

    # --- Create train and test dictionaries ---
    train_set = {subj: {} for subj in subjects}
    test_set = {subj: {} for subj in subjects}

    for subj in subjects:
        subject_exp_des = stimulus_indices_dict[subj]
        common_images_location = []

        for session in subject_exp_des.keys():
            session_stimuli = subject_exp_des[session][0]
            print(session_stimuli)
            for trial, image_id in enumerate(session_stimuli):
                if image_id in common_images and image_id != 0:
                    common_images_location.append((image_id, session, trial))

        for image_id in common_images:
            image_occurrences = [
                item for item in common_images_location if item[0] == image_id
            ]

            num_occurrences = len(image_occurrences)
            if num_occurrences > 0:
                train_items = image_occurrences[:1]
                test_items = image_occurrences[1:2]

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
    """
    train_data = {}
    test_data = {}

    # for test common key only
    train_ids = list(train_set[subjects[0]].keys())
    test_ids = list(test_set[subjects[0]].keys())

    for subj in subjects:
        train_data[subj] = {}
        test_data[subj] = {}
        
        subj_train_ids = list(train_set[subj].keys())
        subj_test_ids = list(test_set[subj].keys())
        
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
                nifti_files = [
                    os.path.join(
                        nifti_folder,
                        f"subj{subj:02d}_betas_session{session:02d}_run{run:02d}_5mm.nii.gz"
                    )
                    for run in range(2, 14)
                ]
                img = nib.concat_images(nifti_files, axis=3)

                if example_affine is None:
                    example_affine = img.affine

                img_data = np.asanyarray(img.dataobj[:, :, :, trial])
                trial_data_list_train.append(img_data)

        train_data[subj] = np.stack(trial_data_list_train, axis=3) # Combine along the last axis (time/trials)

        # TEST DATA
        trial_data_list_test = []
        for _, sessions_trials in test_set[subj].items():
            
            for session, trial in sessions_trials:
                nifti_files = [
                    os.path.join(
                        nifti_folder,
                        f"subj{subj:02d}_betas_session{session:02d}_run{run:02d}_5mm.nii.gz"
                    )
                    for run in range(2, 14)
                ]
                img = nib.concat_images(nifti_files, axis=3)

                img_data = np.asanyarray(img.dataobj[:, :, :, trial])
                trial_data_list_test.append(img_data)
        
        test_data[subj] = np.stack(trial_data_list_test, axis=3)  # Combine along the last axis (time/trials)

        # Save data as nifti
        train_nifti = nib.Nifti1Image(train_data[subj], affine=example_affine)
        test_nifti = nib.Nifti1Image(test_data[subj], affine=example_affine)

        os.makedirs(output_folder, exist_ok=True)
        nib.save(train_nifti, os.path.join(output_folder, f"subj{subj:02d}_task_train.nii.gz"))
        nib.save(test_nifti, os.path.join(output_folder, f"subj{subj:02d}_task_test.nii.gz"))

    train_data = {k-1: v for k, v in train_data.items()}
    test_data = {k-1: v for k, v in test_data.items()}

    return train_data, test_data


#%%
### REORDER ###

# base_path = "D:/nsd_tram/natural-scenes-dataset" #if use WindowPC
base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset" #if use LaptopLinux

exp_des = scipy.io.loadmat(os.path.join(base_path, 'nsddata', 'experiments', 'nsd', 'nsd_expdesign.mat'))
session_range = range(1, 20)
subjects = range(1,9)

#%%
# Create training and test exp_des dictionary
train_set_new, test_set_new = create_train_test_dict(exp_des, 
                                                                 session_range, 
                                                                 subjects, 
                                                                 min_occurrences=2)


#%%
# Take data
nifti_folder = os.path.join(base_path, "nsddata_preproc", "nsddata_betas")
output_folder = os.path.join(nifti_folder, "train_test")
train_data, test_data = extract_data(train_set, test_set, nifti_folder, subjects, output_folder=output_folder)




#%%
import scipy.io
import numpy as np
from collections import Counter

