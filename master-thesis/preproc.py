"""
This script preprocess resting-state and task fMRI data 

RESTING STATE:
1. MNI normalized in 1mm template 
2. Clean data for motion signal, cardiac and respiratory signal, detrend, band-pass filter
3. Dowmsample to MNI5mm 

TASK DATA
1. MNI normalized in 1mm template 
2. GLM + clean data for motion signal, cardiac and respiratory signal, detrend, band-pass filter
3. Dowmsample to MNI5mm 
4. Betas of common images seen by all participants are extract and organized in train and test set
"""


#%%
##### LOAD PACKAGES and DEFINE PATHS + OTHER PARAMETERS #####
#############################################################
import os
from nilearn import datasets
from preproc_utils import * 

# base_path = "D:/nsd_tram/natural-scenes-dataset" #if use WindowPC
base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset" #if use LaptopLinux
# output_path = os.path.join(base_path, "nsddata_preproc")

# general:
subjects = range(1, 4)
sessions = range(22, 24)       # include session 21 to 30 where all participants have resting-state data
data_type = "resting-state" # "task" for task data or "resting-state" for resting state data

# for downsampling
resolution = 5 # desired reoslution for downsampling 
interpmethod = "nearest"
mni_template = datasets.load_mni152_template(resolution=resolution)
mni_brain_mask = datasets.load_mni152_brain_mask(resolution=resolution)


#%%
##### PRERPOCESS #####
######################

if data_type == "resting-state":
    runs = [1, 14]       # 1 and 14 are resting state, the others are task
elif data_type == "task":
    runs = range(2, 14)

for subject in subjects:
    for session in sessions:
        
        # store all betas of one session for task data 
        session_betas_list = []

        for run in runs:
            print('Subject: ', subject)
            print('Session: ', session)
            print("Run: ", run)

            # Step 1: MNI1mm normalization
            print("Normalizing...")
            mni_normalize_NSD(subject, session, run, base_path=base_path)
            normalized_img = nib.load(os.path.join(base_path, "nsddata_preproc", "quality_control", "nsddata_timeseries_MNI", F"subj{subject:02d}_timeseries_session{session:02d}_run{run:02d}.nii.gz"))

            # Step 2: Denoise + GLM 
            if data_type == "resting-state":
                print("Denoising...")
                # denoise by regress out motion and physiological signal
                denoised_img = denoise(subject, session, run, trim=False,
                                       output_type="cleaned_data",
                                       base_path=base_path,
                                       fmri_img=normalized_img, 
                                       save=False, add_mean_back=False)
            
            elif data_type == "task":
                # create confound
                confounds = denoise(subject, session, run, trim=True, #trim last row since task data has 1 redundant volume
                                    output_type="confounds",
                                    base_path=base_path,
                                    fmri_img=normalized_img, 
                                    save=False)
                              
                # GLM
                print("GLM running...")
                beta = glm(subject, session, run, 
                            base_path=base_path, 
                            fmri_img=normalized_img, 
                            confounds=confounds, 
                            plot_design_matrix=False, 
                            save_beta = False)
                # beta = nib.load(os.path.join(base_path, "nsddata_preproc", "quality_control", "nsddata_betas", F"subj{subject:02d}_betas_session{session:02d}_run{run:02d}_1mm.nii.gz"))
                print("Run", run, ": ", beta.shape)            
            
            # Step 3: Downsampling
            print("Downsampling...")
            ds_img = downsampling(subject, session, run,
                             base_path=base_path,
                             fmri_img=denoised_img if data_type=="resting-state" else beta,
                             data_type=data_type,
                             mni_template=mni_template, 
                             mni_brain_mask=mni_brain_mask,
                             save=True if data_type=="resting-state" else False, #task data from multiple runs within session will be concatenated later
                             interpmethod=interpmethod,
                             qc_check=False) #save somewhere else if run qc check - version with mean added back after denoise image
                                             #for resting only
            
            if data_type == "task":
                session_betas_list.append(ds_img)

    # Step 4 (only for task): Concatenate data in session for further steps
    if data_type == "task":
        session_img = nib.concat_images(session_betas_list, check_affines=True, axis=3)
        print(session_img.shape)
        nib.save(session_img, os.path.join(base_path, "nsddata_preproc", f"subj{subject:02d}_betas_session{session:02d}_run{runs[0]}-{runs[-1]}.nii.gz"))
        
#%%
###### STEP 5 (only for task): EXTRACT NEURAL RESPONSE TO COMMON IMAGES ######
##############################################################################

exp_des = scipy.io.loadmat(os.path.join(base_path, 'nsddata', 'experiments', 'nsd', 'nsd_expdesign.mat'))

# Extract stimulus exp_des and common images
stimulus_indices_dict, common_images = extract_session_stimuli(
    exp_des, sessions, subjects, min_occurrences=2)

# Create training and test exp_des dictionary
train_set, test_set = create_train_test_dict(
    stimulus_indices_dict, common_images, subjects)