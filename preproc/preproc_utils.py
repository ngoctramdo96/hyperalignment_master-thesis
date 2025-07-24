#%%
##########################
##### LOAD PACKAGES ######
##########################

import numpy as np
np.float = float 
import neurokit2 as nk
import pandas as pd
import os
import gc
import scipy.io
from collections import Counter

import nibabel as nib
from nilearn import image, masking, plotting
from nilearn.glm.first_level import FirstLevelModel

from nsdcode.nsd_mapdata import NSDmapdata
from nsdcode.nsd_datalocation import nsd_datalocation
from nsdcode.nsd_output import nsd_write_fs
from nsdcode.utils import makeimagestack

#%%
#################################
####### MNI NORMALIZATION #######
#################################

def mni_normalize_NSD(subject, session, run, base_path):

    """
    Tools provided by NSD authors to normalize image to MNI 1mm 
    """

    sourcedata = f'{base_path}/nsddata_timeseries/ppdata/subj{subject:02d}/func1mm/timeseries/timeseries_session{session:02d}_run{run:02d}.nii.gz' 
    sourcespace = 'func1pt0'
    targetspace = 'MNI'
    interpmethod = 'cubic'

    nsd = NSDmapdata(base_path)
    nsd_dir = nsd_datalocation(base_path=base_path)
    nsd_timeseries = nsd_datalocation(base_path=base_path, dir0='timeseries')

    normalized_data = nsd.fit(subject,
        sourcespace,
        targetspace,
        sourcedata,
        interptype=interpmethod,
        badval=0,
        outputfile=f'{base_path}/nsddata_preproc/quality_control/nsddata_timeseries_MNI/subj{subject:02d}_timeseries_session{session:02d}_run{run:02d}.nii.gz')

    return normalized_data


#######################
####### DENOISE #######
#######################

def denoise(subject, session, run, base_path, fmri_img, 
            low_pass, high_pass, output_type="cleaned_data", 
            save=False, add_mean_back=False, trim=False):
    
    """
    This function is used to regress out the physiological signal, motion, and filter resting state fMRI.
    Please refer to the following link for more information regarding the recording of the physiological signals:
    https://cvnlab.slite.page/p/vjWTghPTb3/Time-series-data

    The number of data points in the physiological data ranges from 15,030 to 15,041—a minimal difference, so the regressor should remain valid.
    """

    nuisance_path = os.path.join(base_path, "nsddata_timeseries","ppdata")

    ### PHYSIOLOGICAL REGRESSOR ###

    # Step 1: Load raw physiological signals:
    puls = np.loadtxt(os.path.join(nuisance_path, f'subj{subject:02d}', "physio", f"physio_session{session:02d}_run{run:02d}_puls.tsv"))
    resp = np.loadtxt(os.path.join(nuisance_path,  f'subj{subject:02d}', "physio", f"physio_session{session:02d}_run{run:02d}_resp.tsv"))

    #check sample length
    # print(len(puls))
    # print(len(resp))

    total_duration = 300.8 #seconds
    sampling_rate = 50 #of physiological signals

    puls_times = np.linspace(0, total_duration, len(puls))
    resp_times = np.linspace(0, total_duration, len(resp))

    # Step 2: Process signal to get phase:
    """
    The fMRI blood flow signal fluctuates in sync with the phase of 
    physiological cycles—like heartbeat and breathing—not just with 
    the raw amplitude of those signals. So modeling physiological noise 
    using phase captures when during the cycle these fluctuations happen, 
    allowing better removal of these effects from the fMRI data.
    """
    puls_phase = nk.signal_phase(puls, method="hilbert")
    resp_phase = nk.signal_phase(resp, method="hilbert")

    # plt.plot(puls_phase[:1000])
    # plt.title("Pulse Phase")
    # plt.show()
    # plt.plot(resp_phase[:1000])
    # plt.title("Respiration Phase")
    # plt.show()

    # Step 3: Downsample phases to fMRI TR:
    # raw_fmri_times = np.arange(188) * 1.6  # for raw fMRI volumes
    fmri_times_func1mm = np.arange(301) * 0.999878  # for fMRI volume upsampled to func1mm (spatial + temporal upsample)

    puls_phase_at_tr = np.interp(fmri_times_func1mm, puls_times, puls_phase)
    resp_phase_at_tr = np.interp(fmri_times_func1mm,resp_times, resp_phase)

    # Step 5: Build regressors:
    physio_regs = pd.DataFrame({
    'cardiac_sin': np.sin(puls_phase_at_tr),
    'cardiac_cos': np.cos(puls_phase_at_tr),
    'resp_sin': np.sin(resp_phase_at_tr),
    'resp_cos': np.cos(resp_phase_at_tr),
    'interaction_sin': np.sin((puls_phase_at_tr + resp_phase_at_tr)),
    'interaction_cos': np.cos((puls_phase_at_tr + resp_phase_at_tr)),
    })

    ### MOTION REGRESSOR ##########
    motion_file = os.path.join(nuisance_path, f'subj{subject:02d}','func1mm', 'motion', f'motion_session{session:02d}_run{run:02d}.tsv')
    motion_regs = np.loadtxt(motion_file)

    ### CLEAN DATA ###
    confounds = np.hstack([motion_regs, physio_regs])
    if trim:
        confounds = confounds[:-1, :]

    if output_type == "cleaned_data":
        cleaned_img = image.clean_img(fmri_img, confounds=confounds, low_pass=low_pass, high_pass=high_pass, t_r=1, 
                    # note from nsd author
                    # The final result of pre-processing was volumetric fMRI time-series data in subject-native space. Two versions were
                    # generated from NSD authors: the standard-resolution version was prepared at a spatial resolution of 1.8 mm and a temporal resolution of
                    # 1.333 s, whereas the high-resolution version was prepared at a spatial resolution of 1 mm and a temporal resolution of
                    # 1.000 s - which is the version in used now, so t_r=1 
                    detrend=True, standardize=False, n_jobs=-1)
        
        # add mean back to be able to calculate tSNR if wish to check for it
        if add_mean_back:
            voxel_mean_img = image.math_img("img.mean(-1, keepdims=True)", img=fmri_img, njobs=-1)
            cleaned_img = image.math_img("cleaned + mean_img", cleaned=cleaned_img, mean_img=voxel_mean_img, njob=-1)
    
    ### SAVE RESULTS ###
        if save:
            save_path = os.path.join(base_path, "nsddata_preproc", "quality_control", "nsddata_timeseries_denoised")
            file_name = os.path.join(save_path, f"subj{subject:02d}_timeseries_session{session:02d}_run{run:02d}.nii.gz")
            if not os.path.exists(save_path):
                os.makedirs(save_path)
            nib.save(cleaned_img, file_name)

        return cleaned_img
    
    elif output_type == "confounds":
        if save:
            save_path = os.path.join(base_path, "nsddata_preproc", "quality_control", "nsddata_confounds")
            file_name = os.path.join(save_path, f"subj{subject:02d}_confounds_session{session:02d}_run{run:02d}.npy")
            if not os.path.exists(save_path):
                os.makedirs(save_path)
            np.save(file_name, confounds)

        return confounds
    

###################
####### GLM #######
###################
    
def glm(subject, session, run, base_path, fmri_img, confounds, high_pass,
        plot_designmat=False, save_beta=False):
    
    """
    Perform trial-based GLM on task data and return effect size
    """
    
    # Load design vector (volumes with stimulus IDs, 0 = no stimulus)
    design_path = os.path.join(base_path, "nsddata_timeseries","ppdata")
    design = np.loadtxt(os.path.join(design_path, f"subj{subject:02d}", "func1mm", "design",  
                                     f'design_session{session:02d}_run{run:02d}.tsv'), delimiter='\t')
    tr = 1.0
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
    
    # trim image:
    if fmri_img.shape[-1] != len(design):
        fmri_img = image.index_img(fmri_img, slice(0, len(design)))
    
    # Set up and fit GLM
    glm = FirstLevelModel(t_r=1, hrf_model="glover", high_pass=high_pass, drift_model="cosine", n_jobs=1)
    glm = glm.fit(fmri_img, events=events_df, confounds=confounds)

    # Compute and clip beta maps
    def clip_img_percentile(img, lower=1, upper=99):
        data = img.get_fdata()
        vmin, vmax = np.percentile(data, [lower, upper])
        clipped_data = np.clip(data, vmin, vmax)
        return image.new_img_like(img, clipped_data)

    beta_maps = [
        clip_img_percentile(glm.compute_contrast(trial, output_type="effect_size"))
        for trial in events_df['trial_type']
    ]
    beta_img = image.concat_imgs(beta_maps)
    
    # Save betas
    if save_beta:
        save_path = os.path.join(base_path, "nsddata_preproc", "quality_control", "nsddata_betas")
        file_name = os.path.join(save_path, f"subj{subject:02d}_betas_session{session:02d}_run{run:02d}_1mm.nii.gz")
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        beta_img.to_filename(file_name)

    if plot_designmat:        
        plotting.plot_design_matrix(glm.design_matrices_)
    
    return beta_img


############################
####### DOWNSAMPLING #######
############################

def downsampling(subject, session, run, base_path,
                 fmri_img, data_type, 
                 mni_template, mni_brain_mask, 
                 save=True, interpmethod="nearest",
                 resolution=5, qc_check=False):
    
    """
    Downsample image to lower resolution
    """

    # define output path and file name 
    save_path = os.path.join(base_path, "nsddata_preproc")
    if qc_check: # quality check 
        save_path = os.path.join(base_path, "nsddata_preproc", "quality_control")

    os.makedirs(save_path, exist_ok=True)


    if data_type == "timeseries":
        output_filename = os.path.join(save_path, f"subj{subject:02d}_timeseries_session{session:02d}_run{run:02d}_{resolution}mm.nii.gz")

    elif data_type == "betas":
        output_filename = os.path.join(save_path, f"subj{subject:02d}_betas_session{session:02d}_run{run:02d}_{resolution}mm.nii.gz")

    # downsample
    target_affine = mni_template.affine
    target_shape = mni_template.shape[:3]
    func = image.resample_img(fmri_img, 
                             target_affine=target_affine, 
                             target_shape=target_shape, 
                             interpolation=interpmethod)
    del fmri_img

    # mask data
    masked_data = masking.apply_mask(func, mni_brain_mask) # remove non-brain tissue 
    masked_img = masking.unmask(masked_data, mni_brain_mask) # change shape back to 4D

    # Save as .nii.gz
    if save:
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        nib.save(masked_img, output_filename)
        print(f"Saved {output_filename} with shape: {masked_img.shape}")

    del masked_data
    gc.collect()

    return masked_img

#%%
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
# fix me: keep writing docu here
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

                if image_id in common_images:
                    common_images_location.append(
                        (image_id, session, trial))

        # Distribute the (image_id, session, trial) into training and test sets.
        for image_id in common_images:
            # Collect all occurrences of this image_id
            image_occurrences = [
                item for item in common_images_location if item[0] == image_id
            ]

            # Separate into training and test.
            train_items = image_occurrences[:1]
            test_items = image_occurrences[1:2]

            # Store with image_id as key
            train_set[subj][image_id] = [(session, trial) for _, session, trial in train_items]
            test_set[subj][image_id] = [(session, trial) for _, session, trial in test_items]

    return train_set, test_set


def extract_data(train_set, test_set, nifti_folder, subjects, output_folder, resolution=5): 
    """
    Extracts data from NIfTI files based on the provided training and test sets.
    Checks if all subjects have the same image IDs in their training and test sets.
    Combines the extracted data along the trial dimension for each subject.
    """
    train_data = {}
    test_data = {}

    for subj in subjects:
        train_data[subj] = {}
        test_data[subj] = {}
        
        # TRAIN DATA
        trial_data_list_train = []
        example_affine = None

        for _, sessions_trials in train_set[subj].items():
            for session, trial in sessions_trials:
                nifti_files = [
                    os.path.join(
                        nifti_folder,
                        f"subj{subj:02d}_betas_session{session:02d}_run{run:02d}_{resolution}mm.nii.gz"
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
                        f"subj{subj:02d}_betas_session{session:02d}_run{run:02d}_{resolution}mm.nii.gz"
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


def compute_gcor(nifti_path, mask_threshold=0):
    """
    Compute GCOR from a 4D fMRI NIfTI file using:
        GCOR = (1/N) * g_u.T @ g_u
    where g_u is the average of all unit-variance voxel time series.
    
    Parameters:
        nifti_path (str): Path to 4D NIfTI image (x, y, z, t)
        mask_threshold (float): Minimum std threshold to keep a voxel (default = 0)
    
    Returns:
        float: GCOR value
    """
    # Load image
    img = nib.load(nifti_path)
    data = img.get_fdata()
    
    # Reshape to (T, N)
    T = data.shape[3]
    voxel_time_series = data.reshape(-1, T).T  # shape: (T, N)

    # Remove constant or low-variance voxels
    voxel_std = np.std(voxel_time_series, axis=0)
    valid_voxels = voxel_std > mask_threshold
    X = voxel_time_series[:, valid_voxels]

    # Z-score each voxel's time series (column-wise)
    X_z = (X - np.mean(X, axis=0)) / np.std(X, axis=0)

    # Compute average time series
    g_u = np.mean(X_z, axis=1)  # shape: (T,)

    # Compute GCOR
    gcor = (1 / X_z.shape[1]) * np.dot(g_u, g_u)

    return gcor

def calculate_tSNR(input_path):
    """
    Calculate the temporal Signal-to-Noise Ratio (tSNR) from a 4D NIfTI file.

    Parameters:
    -----------
    input_path : str
        Path to the input 4D BOLD NIfTI (.nii or .nii.gz) file.

    output_path : str, optional
        Path to save the output 3D tSNR NIfTI file. If None, returns the Nifti1Image.

    Returns:
    --------
    nib.Nifti1Image or str:
        If output_path is None, returns the tSNR Nifti1Image object.
        If output_path is given, saves the image and returns the file path.
    """
    # Load the 4D BOLD data
    img = nib.load(input_path)
    data = img.get_fdata()

    if data.ndim != 4:
        raise ValueError("Input NIfTI file must be 4D (x, y, z, time).")

    # Compute mean and std across time
    mean_signal = np.mean(data, axis=-1)
    std_signal = np.std(data, axis=-1)

    # Avoid division by zero
    with np.errstate(divide='ignore', invalid='ignore'):
        tsnr = np.true_divide(mean_signal, std_signal)
        tsnr[~np.isfinite(tsnr)] = 0  # Set NaN/Inf to zero

    # Create a new NIfTI image for the tSNR map
    # tsnr_img = nib.Nifti1Image(tsnr, affine=img.affine, header=img.header)

    return tsnr

def compute_dvars(fmri_file, mask_file):
    """
    Compute DVARS for a 4D fMRI dataset given a brain mask.

    Parameters:
    - fmri_file: str, path to the 4D fMRI NIfTI file
    - mask_file: str, path to the brain mask NIfTI file (binary mask)

    Returns:
    - dvars: 1D numpy array of DVARS values (length = timepoints - 1)
    """
    # Load data
    fmri_img = nib.load(fmri_file)
    fmri_data = fmri_img.get_fdata()  # (X, Y, Z, Time)

    mask_img = nib.load(mask_file)
    mask_data = mask_img.get_fdata()

    # Binarize mask
    mask_bin = mask_data > 0

    # Extract masked voxel time series (voxels x time)
    masked_data = fmri_data[mask_bin, :]
    del fmri_data

    # Check for NaN or Inf in data
    if np.isnan(masked_data).any() or np.isinf(masked_data).any():
        raise ValueError("Input data contains NaN or Inf values.")

    # Remove zero-variance voxels (optional, but recommended)
    voxel_var = np.var(masked_data, axis=1)
    valid_voxels = voxel_var > 0
    masked_data = masked_data[valid_voxels, :]

    # Compute temporal differences
    diffs = np.diff(masked_data, axis=1)

    # Square differences and average over voxels
    mean_diffs_sq = np.mean(diffs ** 2, axis=0)

    # Take square root for DVARS
    dvars = np.sqrt(mean_diffs_sq)

    return dvars

#%%
# test
# base_path = "D:/nsd_tram/natural-scenes-dataset" #if use WindowPC
# base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset" #if use LaptopLinux

# exp_des = scipy.io.loadmat(os.path.join(base_path, 'nsddata', 'experiments', 'nsd', 'nsd_expdesign.mat'))
# session_range = range(1, 41)
# subjects = range(1, 9)

# stimulus_indices_dict, common_images = extract_session_stimuli(
#     exp_des, session_range, subjects, min_occurrences=2)

# assert len(common_images) == 1000, f"Expected 1000 common images, got {len(common_images)}"

# print("Test passed: common_images has length 1000")


# for session in session_range:
#     shape = stimulus_indices_dict[1][session][0].shape
#     assert shape == (750,), f"Session {session} has shape {shape}, expected (750,)"
    
# print("Test passed: common_images has length 1000 and all sessions have shape (750,)")