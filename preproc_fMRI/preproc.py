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

TASK DATA - pick 2 random runs per session to clean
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
import time

base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset" #if use LaptopLinux
# base_path = "/home/tram/Desktop/alignment/nsd_tram/natural-scenes-dataset"

subjects = [1]
sessions = [23]       # include session 21 to 25 where all participants have resting-state data
run_rest = [1, 14]
run_task = range(2, 14)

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
            normalized_img = nib.load(os.path.join(base_path, 
            "nsddata_preproc", "quality_control", "nsddata_timeseries_MNI", f"subj{subject:02d}_timeseries_session{session:02d}_run{run:02d}.nii.gz"))

            # Step 2: Denoise            
            print("Denoising...")
            # denoise by regress out motion and physiological signal
            denoised_img = denoise(subject, session, run, trim=False,
                                    output_type="cleaned_data",
                                    low_pass=0.25, high_pass=0.01,
                                    # preferably upperbound of 0.5 but Nyquist for original TR=1.6 would be 0.3125 Hz, so choose 0.25 for stability
                                    base_path=base_path,
                                    fmri_img=normalized_img, 
                                    save=True, add_mean_back=False)
            
            # Step 3: Downsampling
            print("Downsampling...")
            ds_img = downsampling(subject, session, run,
                base_path=base_path,
                fmri_img=denoised_img,
                data_type="timeseries",
                mni_template=mni_template, 
                mni_brain_mask=mni_brain_mask,
                save=True,
                interpmethod=interpmethod,
                qc_check=False) #save somewhere else if run qc check - e.g. version with mean added back after denoise image
            
            time.sleep(2 * 60)

        time.sleep(10*60)

#%%
##### PRERPOCESS TASK DATA #####
################################
for subject in subjects:
    for session in sessions:

        # pick two runs from task run to clean
        random_runs_for_task_fc = random.sample(run_task, 2)
        print(random_runs_for_task_fc)

        for run in run_task:
            print('Subject: ', subject)
            print('Session: ', session)
            print("Run: ", run)

            # Step 1: MNI1mm normalization
            print("Normalizing...")
            mni_normalize_NSD(subject, session, run, base_path=base_path)
            normalized_img = nib.load(os.path.join(base_path, 
            "nsddata_preproc", "quality_control", "nsddata_timeseries_MNI", f"subj{subject:02d}_timeseries_session{session:02d}_run{run:02d}.nii.gz"))

            # Step 2: GLM         
            confounds = denoise(subject, session, run, trim=True, #trim last row since task data has 1 redundant volume
                                output_type="confounds",
                                low_pass=None, high_pass=None, 
                                base_path=base_path,
                                fmri_img=normalized_img, 
                                save=False)
                              
            print("GLM running...")
            beta = glm(subject, session, run, 
                        base_path=base_path, 
                        fmri_img=normalized_img, 
                        confounds=confounds, 
                        high_pass=0.01,
                        plot_designmat=False, 
                        save_beta = True)
                
            # Step 3: Downsample
            print("Downsampling betas...")
            ds_img = downsampling(subject, session, run,
                            base_path=base_path,
                            fmri_img=beta,
                            data_type="betas",
                            mni_template=mni_template, 
                            mni_brain_mask=mni_brain_mask,
                            save=True,
                            interpmethod=interpmethod,
                            qc_check=False) #save somewhere else if run qc check - e.g. version with mean added back after denoise image
            del ds_img
            del beta
            del confounds

            # Step 2 for 2 chosen runs: Denoise
            if run in random_runs_for_task_fc:
                print("Denoising...")
                denoised_img = denoise(subject, session, run, trim=False,
                    output_type="cleaned_data",
                    low_pass=None, high_pass=0.01,
                    base_path=base_path,
                    fmri_img=normalized_img,
                    save=True, add_mean_back=False)
                
                # Step 3 for 2 chosen runs: Downsample
                print("Downsampling...")
                ds_img = downsampling(subject, session, run,
                    base_path=base_path,
                    fmri_img=denoised_img,
                    data_type="timeseries",
                    mni_template=mni_template, 
                    mni_brain_mask=mni_brain_mask,
                    save=True,
                    interpmethod=interpmethod,
                    qc_check=False) #save somewhere else if run qc check - e.g. version with mean added back after denoise image
            
                del ds_img
                del denoised_img

            del normalized_img
            time.sleep(2 * 60)

        time.sleep(10*60)
    
#%%
# %reset -f
# import gc
# gc.collect()

#%%
###### STEP 5 (only for task): EXTRACT NEURAL RESPONSE TO COMMON IMAGES ######
##############################################################################

# Code run based on assumption that task runs are always from 2 to 13 (true for session 21 to 25)
subjects = range(1,9)
sessions = range(21, 26)
runs = range(2, 14)

# Load experiment design 
exp_des = scipy.io.loadmat(os.path.join(base_path, 'nsddata', 'experiments', 'nsd', 'nsd_expdesign.mat'))

# Extract stimulus and common images
stimulus_indices_dict, common_images = extract_session_stimuli(
    exp_des, sessions, subjects, min_occurrences=2)

# Create training and test image dictionary
train_set, test_set = create_train_test_dict(
    stimulus_indices_dict, common_images, subjects)

# Create train and test sets
nifti_folder = os.path.join(base_path, "nsddata_preproc")
train_data, test_data = extract_data(train_set, test_set, nifti_folder, subjects, output_folder=nifti_folder)
