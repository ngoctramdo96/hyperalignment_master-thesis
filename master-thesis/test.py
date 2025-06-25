#%%
##### LOAD PACKAGES and DEFINE PATHS + OTHER PARAMETERS #####
#############################################################
import os
from nilearn import datasets
from preproc_utils import * 

# base_path = "D:/nsd_tram/natural-scenes-dataset" #if use WindowPC
base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset" #if use LaptopLinux
nsd_timeseries_nuisance = os.path.join(base_path, "nsddata_timeseries","ppdata")
output_path = os.path.join(base_path, "nsddata_preproc")

# general:
subjects = range(1,2)
sessions = range(24,25)       # include session 21 to 30 where all participants have resting-state data
data_type = "resting-state" # "betas" for betas data or "resting-state" for resting state data

# for downsampling
resolution = 5 # desired reoslution for downsampling 
interpmethod = "nearest"
mni_template = datasets.load_mni152_template(resolution=resolution)
mni_brain_mask = datasets.load_mni152_brain_mask(resolution=resolution)

#%%
def denoise(subject, session, run, nuisance_path, fmri_img, output_type="cleaned_data", save=False, save_path=None):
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
    print(physio_regs)

    ###############################
    ### MOTION REGRESSOR ##########
    ###############################

    motion_regs = np.loadtxt(os.path.join(nuisance_path, 
                                        f'subj{subject:02d}',
                                        'func1mm', 'motion', 
                                        f'motion_session{session:02d}_run{run:02d}.tsv'))

    print(motion_regs)
    
    print(np.hstack([motion_regs, physio_regs]))

#%%
##### PRERPOCESS #####
######################

if data_type == "resting-state":
    runs = [1]       # 1 and 14 are resting state, the others are task
elif data_type == "betas":
    runs = range(2, 14)       # 1 and 14 are resting state, the others are task

for subject in subjects:
    for session in sessions:
        for run in runs:

            print('Subject: ', subject)
            print('Session: ', session)
            print("Run: ", run)

            # Step 2: Denoise + GLM 
            if data_type == "resting-state":
                print("Denoising...")
                # denoise by regress out motion and physiological signal
                denoised_img = denoise(subject, session, run, nuisance_path=nsd_timeseries_nuisance,
                                        fmri_img=None, save=True,
                                        save_path=os.path.join(output_path, "nsddata_timeseries_denoised"))
            elif data_type == "betas":
                pass