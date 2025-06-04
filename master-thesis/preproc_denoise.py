"""
This script is used to regress out the physiological signal, motion, and filter resting state fMRI
Please refer to the following link for more information regarding the recording of the physiological signals:
https://cvnlab.slite.page/p/dC~rBTjqjb/How-to-get-the-data
"""

#%%
import numpy as np
import neurokit2 as nk
import pandas as pd
import os
from nilearn import signal
import nibabel as nib

# base_path = "D:/nsd_tram/natural-scenes-dataset" #if use WindowPC
base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset" #if use LaptopLinux
nsd_timeseries = os.path.join(base_path, "nsd_data_timeseries", "ppdata")

subjects = range(1)
runs = [1]            # 1 and  14 are resting state, the others are task 
sessions = range(21) # include session 21 to 30 where all participants have resting-state data

total_duration = 300.8 #seconds
sampling_rate = 50 #of physiological signals

for subject in subjects:
    for session in sessions:
        for run in runs:

            ###############################
            ### PHYSIOLOGICAL REGRESSOR ###
            ###############################

            # Step 1: Load raw physiological signals:
            puls = np.loadtxt(os.path.join(nsd_timeseries, f'subj{subject:02d}', "physio", f"physio_session{session:02d}_run{run:02d}_puls.tsv"))
            resp = np.loadtxt(os.path.join(nsd_timeseries, f'subj{subject:02d}', "physio", f"physio_session{session:02d}_run{run:02d}_resp.tsv"))

            #check sample length # FIX ME: check this and continue 
            print(len(puls))
            print(len(resp))

            # puls_times = np.linspace(0, total_duration, len(puls)) #start, stop, number
            # resp_times = np.linspace(0, total_duration, len(resp))

            # # Step 2: Process signal to get phase:
            # """
            # The fMRI blood flow signal fluctuates in sync with the phase of 
            # physiological cycles—like heartbeat and breathing—not just with 
            # the raw amplitude of those signals. So modeling physiological noise 
            # using phase captures when during the cycle these fluctuations happen, 
            # allowing better removal of these effects from the fMRI data.
            # """
            # puls_phase = nk.signal_phase(puls, method="hilbert")
            # resp_phase = nk.signal_phase(resp, method="hilbert")

            # # Step 3: Downsample phases to fMRI TR:
            # raw_fmri_times = np.arange(188) * 1.6  # for raw fMRI volumes
            # fmri_times_func1mm = np.arange(301) * 0.999878  # for 301 volumes

            # puls_phase_at_tr = np.interp(fmri_times_func1mm, puls_times, puls_phase)
            # resp_phase_at_tr = np.interp(fmri_times_func1mm,resp_times, resp_phase)

            # # Step 5: Build regressors:
            # physio_regs = pd.DataFrame({
            #     'cardiac_sin': np.sin(puls_phase_at_tr),
            #     'cardiac_cos': np.cos(puls_phase_at_tr),
            #     'resp_sin': np.sin(resp_phase_at_tr),
            #     'resp_cos': np.cos(resp_phase_at_tr),
            #     'interaction_sin': np.sin((puls_phase_at_tr + resp_phase_at_tr)),
            #     'interaction_cos': np.cos((puls_phase_at_tr + resp_phase_at_tr)),
            # })

            # print(regs.head(5))

            ###############################
            ### MOTION REGRESSOR ##########
            ###############################

            motion_reg = np.loadtxt(os.path.join(nsd_timeseries, 
                                                 f'subj{subject:02d}',
                                                 'func1mm', 'motion', 
                                                 f'motion_session{session:02d}_run{run:02d}.tsv'))

            ###############################
            ### CLEAN DATA ################
            ###############################
            fmri_data = nib.load(f'{nsd_timeseries}/subj{subject:02d}/func1mm/timeseries/timeseries_session{session:02d}_run{run:02d}.nii.gz' )
            cleaned_data = signal.clean(fmri_data, 
                            confounds=np.hstack([motion_reg, physio_reg]),
                            low_pass=0.1, high_pass=0.5, t_r=1, 
                            detrend=True, standardize=False)
            
            ###############################
            ### CLEAN DATA ################
            ###############################
            


#%%

