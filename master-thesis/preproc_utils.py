#%%
# LOAD PACKAGES
import numpy as np
import neurokit2 as nk
import pandas as pd
import os
from nilearn.image import clean_img
import nibabel as nib

#%%
def denoise(subject, session, run, nuisance_path, fmri_path):
    """
    This function is used to regress out the physiological signal, motion, and filter resting state fMRI
    Please refer to the following link for more information regarding the recording of the physiological signals:
    https://cvnlab.slite.page/p/vjWTghPTb3/Time-series-data

    The number of data points in the physiological data ranges from 15,030 to 15,041—a minimal difference, so the regressor should remain valid.
    """

    ###############################
    ### PHYSIOLOGICAL REGRESSOR ###
    ###############################

    # Step 1: Load raw physiological signals:
    puls = np.loadtxt(os.path.join(nuisance_path, f'subj{subject:02d}', "physio", f"physio_session{session:02d}_run{run:02d}_puls.tsv"))
    resp = np.loadtxt(os.path.join(nuisance_path, f'subj{subject:02d}', "physio", f"physio_session{session:02d}_run{run:02d}_resp.tsv"))

    #check sample length
    # print(len(puls))
    # print(len(resp))

    total_duration = 300.8 #seconds
    sampling_rate = 50 #of physiological signals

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

    ###############################
    ### MOTION REGRESSOR ##########
    ###############################

    motion_regs = np.loadtxt(os.path.join(nuisance_path, 
                                        f'subj{subject:02d}',
                                        'func1mm', 'motion', 
                                        f'motion_session{session:02d}_run{run:02d}.tsv'))

    ##################
    ### CLEAN DATA ###
    ##################
    fmri_data = nib.load(f'{fmri_path}/subj{subject:02d}_timeseries_session{session:02d}_run{run:02d}-func1pt0-to-MNI-cubic.nii.gz' )
    cleaned_data = clean_img(fmri_data, 
                confounds=np.hstack([motion_regs, physio_regs]),
                low_pass=0.25, high_pass=0.01, t_r=1, #preferably upperbound of 0.5 but Nyquist for original TR=1.6 would be 0.3125 Hz, so choose 0.25 for stability 
                detrend=True, standardize=False)
    
    return cleaned_data





