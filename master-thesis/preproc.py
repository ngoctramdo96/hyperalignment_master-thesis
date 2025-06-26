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
subjects = range(3, 4)
sessions = range(24, 25)       # include session 21 to 30 where all participants have resting-state data
data_type = "resting-state" # "task" for task data or "resting-state" for resting state data

# for downsampling
resolution = 5 # desired reoslution for downsampling 
interpmethod = "nearest"
mni_template = datasets.load_mni152_template(resolution=resolution)
mni_brain_mask = datasets.load_mni152_brain_mask(resolution=resolution)

#%%
##### PRERPOCESS #####
######################

beta_test = []
event_test = []

if data_type == "resting-state":
    runs = [1]       # 1 and 14 are resting state, the others are task
elif data_type == "task":
    runs = range(2, 3)

for subject in subjects:
    for session in sessions:
        
        # if data_type == "task":
        #     beta_runs = []
        #     affine = None

        for run in runs:
            print('Subject: ', subject)
            print('Session: ', session)
            print("Run: ", run)

            # # Step 1: MNI1mm normalization
            print("Normalizing...")
            normalized_img = mni_normalize_NSD(subject, session, run, 
                                               base_path=base_path, save=False)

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
                                    save=True, add_mean_back=False)
                              
                # GLM
                beta, event = glm(subject, session, run, 
                            base_path=base_path, 
                            fmri_img=normalized_img, 
                            confounds=confounds, 
                            plot_design_matrix=False, 
                            save_beta = True)
                
                beta_test.append(beta)
                
        
            # Step 3: Downsampling
            print("Downsampling...")
            if data_type == "resting-state":
                downsampling(subject, session, run,
                             base_path=base_path,
                             fmri_img=denoised_img, 
                             data_type=data_type,
                             mni_template=mni_template, 
                             mni_brain_mask=mni_brain_mask,
                             save=True, resolution=resolution,
                             interpmethod=interpmethod)
                
                del denoised_img

            elif data_type == "task":
                # maybe save session then run extraction on session level already 
                # downsample
                # downsampled_img = 0
                # add to list of run
                # beta_runs.append(downsampled_img)
                # concat them all and export as nifti 
                pass

        # concat task data runs and export as nifti
        # beta_session = np.stack(beta_runs, axis=3) # Combine along the last axis (trials with images)
