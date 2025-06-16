"""
This script is used to regress out the physiological signal, motion, and filter resting state fMRI
Please refer to the following link for more information regarding the recording of the physiological signals:
https://cvnlab.slite.page/p/vjWTghPTb3/Time-series-data

The number of data points in the physiological data ranges from 15,030 to 15,041—a minimal difference, 
so the regressor should remain valid."""

#%%
import numpy as np
import neurokit2 as nk
import pandas as pd
import os
from nilearn.image import clean_img
import nibabel as nib

# base_path = "D:/nsd_tram/natural-scenes-dataset" #if use WindowPC
base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset" #if use LaptopLinux
nsd_timeseries_MNI = os.path.join(base_path, "nsddata_timeseries_MNI")
nsd_timeseries_nuisance = os.path.join(base_path, "nsddata_timeseries","ppdata")

subjects = range(1, 2)
runs = range(1, 2)            # 1 and  14 are resting state, the others are task 
sessions = range(21, 22) # include session 21 to 30 where all participants have resting-state data

total_duration = 300.8 #seconds
sampling_rate = 50 #of physiological signals

#%%
for subject in subjects:
    for session in sessions:
        for run in runs:

            ###############################
            ### PHYSIOLOGICAL REGRESSOR ###
            ###############################

            # Step 1: Load raw physiological signals:
            puls = np.loadtxt(os.path.join(nsd_timeseries_nuisance, f'subj{subject:02d}', "physio", f"physio_session{session:02d}_run{run:02d}_puls.tsv"))
            resp = np.loadtxt(os.path.join(nsd_timeseries_nuisance, f'subj{subject:02d}', "physio", f"physio_session{session:02d}_run{run:02d}_resp.tsv"))

            #check sample length
            # print(len(puls))
            # print(len(resp))

            puls_times = np.linspace(0, total_duration, len(puls)) #start, stop, number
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
            fmri_times_func1mm = np.arange(301) * 0.999878  # for fMRI volume upsampled func1mm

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



            # print(regs.head(5))

            ###############################
            ### MOTION REGRESSOR ##########
            ###############################

            motion_regs = np.loadtxt(os.path.join(nsd_timeseries_nuisance, 
                                                 f'subj{subject:02d}',
                                                 'func1mm', 'motion', 
                                                 f'motion_session{session:02d}_run{run:02d}.tsv'))

            ###############################
            ### CLEAN DATA ################
            ###############################
            fmri_data = nib.load(f'{nsd_timeseries_MNI}/subj{subject:02d}_timeseries_session{session:02d}_run{run:02d}-func1pt0-to-MNI-cubic.nii.gz' )
            cleaned_data = clean_img(fmri_data, 
                            confounds=np.hstack([motion_regs, physio_regs]),
                            low_pass=0.25, high_pass=0.01, t_r=1, #preferably upperbound of 0.5 but Nyquist for original TR=1.6 would be 0.3125 Hz, so choose 0.25 for stability 
                            detrend=True, standardize=False)
            
            # test.append(cleaned_data)



#%%
##### TEST #####
from nilearn import image, plotting
import nibabel as nib

subject = 1
session = 21
run = 1
# Load 4D fMRI data
fmri_img = nib.load(f'{nsd_timeseries_MNI}/subj{subject:02d}_timeseries_session{session:02d}_run{run:02d}-func1pt0-to-MNI-cubic.nii.gz')
cleaned_img = nib.load("test_denoise_motion.nii.gz")

# PLOT A TIME POINT
timepoint = 60
volume_before = image.index_img(fmri_img, timepoint)
volume_after = image.index_img(cleaned_img, timepoint)

# Plot axial slice
slice_z = 40
# Compute shared color scale range
vmin = min(np.min(volume_before.get_fdata()), np.min(volume_after.get_fdata()))
vmax = max(np.max(volume_before.get_fdata()), np.max(volume_after.get_fdata()))

# Plot using shared colormap scale
plotting.plot_img(
    volume_before,
    display_mode='z',
    cut_coords=[slice_z],
    title=f'Timepoint {timepoint} Before Cleaning',
    cmap='gray',
    # vmin=vmin,
    # vmax=vmax
)

plotting.plot_img(
    volume_after,
    display_mode='z',
    cut_coords=[slice_z],
    title=f'Timepoint {timepoint} After Cleaning',
    cmap='gray',
    # vmin=vmin,
    # vmax=vmax
)

# PLOT A VOXEL
import matplotlib.pyplot as plt
print(fmri_img.shape)
voxel_bef = fmri_img.slicer[100:101, 150:151, 150:151, :].get_fdata()
voxel_aft = cleaned_img.slicer[100:101, 150:151, 150:151, :].get_fdata()

plt.plot(voxel_bef.flatten())
plt.plot(voxel_aft.flatten())


#%%
# CHECK GLOBAL SIGNAL
from nilearn.maskers import NiftiMasker
from nilearn import datasets

# Optional: use a template mask
mask = datasets.load_mni152_brain_mask()
masker = NiftiMasker(mask_img=mask, standardize=False)

mean_ts_before = masker.fit_transform(fmri_img).mean(axis=1)
mean_ts_after = masker.transform(cleaned_img).mean(axis=1)

std_ts_before = masker.fit_transform(fmri_img).std(axis=1)
std_ts_after = masker.transform(cleaned_img).std(axis=1)

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 4))
plt.plot(mean_ts_before[:100], label='Before Cleaning')
plt.plot(mean_ts_after[:100], label='After Cleaning')
plt.title("Global Signal")
plt.legend()
plt.show()
