#%%
# LOAD PACKAGES
import numpy as np
import neurokit2 as nk
import pandas as pd
import os
import nibabel as nib
from nibabel.orientations import io_orientation, axcodes2ornt, ornt_transform, apply_orientation
from nilearn import image, masking
import gc
np.float = float 
from nilearn.glm.first_level import make_first_level_design_matrix, FirstLevelModel
from nilearn.plotting import plot_design_matrix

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
    NOTE BY ME:
    Since normalized_data is in LPI as original image, I turned it into Nifti image with the same affine and header as the original image
    This will not disturb the workflow since the downsampling process later will downsample everything to a proper MNI template provided by nilearn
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

#############################
####### REORIENTATION #######
#############################

def reorient_to_ras(img):
    orig_ornt = io_orientation(img.affine)               # current orientation
    target_ornt = axcodes2ornt(('R', 'A', 'S'))          # desired orientation RAS
    transform = ornt_transform(orig_ornt, target_ornt)   # transform from current to RAS
    
    data = img.get_fdata()
    reoriented_data = apply_orientation(data, transform) # reorder + flip data array
    
    new_affine = nib.orientations.inv_ornt_aff(transform, img.shape)
    new_affine = new_affine @ img.affine                   # adjust affine accordingly
    
    return nib.Nifti1Image(reoriented_data, new_affine)

#######################
####### DENOISE #######
#######################

def denoise(subject, session, run, base_path, fmri_img, output_type="cleaned_data", 
            save=False, add_mean_back=False, trim=False):
    """
    This function is used to regress out the physiological signal, motion, and filter resting state fMRI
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

    ### MOTION REGRESSOR ##########
    motion_file = os.path.join(nuisance_path, f'subj{subject:02d}','func1mm', 'motion', f'motion_session{session:02d}_run{run:02d}.tsv')
    motion_regs = np.loadtxt(motion_file)

    ### CLEAN DATA ###
    confounds = np.hstack([motion_regs, physio_regs])
    if trim:
        confounds = confounds[:-1, :]

    if output_type == "cleaned_data":
        cleaned_img = image.clean_img(fmri_img, confounds=confounds, low_pass=0.25, high_pass=0.01, t_r=1, 
                    #preferably upperbound of 0.5 but Nyquist for original TR=1.6 would be 0.3125 Hz, so choose 0.25 for stability
                    # note from nsd author
                    # The final result of pre-processing was volumetric fMRI time-series data in subject-native space. Two versions were
                    # generated: the standard-resolution version was prepared at a spatial resolution of 1.8 mm and a temporal resolution of
                    # 1.333 s, whereas the high-resolution version was prepared at a spatial resolution of 1 mm and a temporal resolution of
                    # 1.000 s - which is the version in used now, so t_r=1 
                    detrend=True, standardize=False)
        
        # add mean back to be able to calculate tSNR if you wish to check for it
        if add_mean_back:
            voxel_mean_img = image.math_img("img.mean(-1, keepdims=True)", img=fmri_img)
            cleaned_img = image.math_img("cleaned + mean_img", cleaned=cleaned_img, mean_img=voxel_mean_img)
    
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
    
def glm(subject, session, run, base_path, fmri_img, confounds, 
        plot_design_matrix=False, save_beta=False):
    
    design_path = os.path.join(base_path, "nsddata_timeseries","ppdata")

    # Load design vector (volumes with stimulus IDs, 0 = no stimulus)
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
    glm = FirstLevelModel(t_r=1, hrf_model="glover", high_pass=0.01, drift_model="cosine")
    glm = glm.fit(fmri_img, events=events_df, confounds=confounds)

    # Compute betas
    def clip_img_percentile(img, lower=1, upper=99):
        data = img.get_fdata()
        vmin, vmax = np.percentile(data, [lower, upper])
        clipped_data = np.clip(data, vmin, vmax)
        return image.new_img_like(img, clipped_data)

    # Compute and clip beta maps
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

    if plot_design_matrix:        
        plot_design_matrix(glm.design_matrices_)
    
    return beta_img, events_df


############################
####### DOWNSAMPLING #######
############################

def downsampling(subject, session, run, base_path,
                 fmri_img, data_type, 
                 mni_template, mni_brain_mask, 
                 save=True, interpmethod="nearest",qc_check=False):

    save_path = os.path.join(base_path, "nsddata_preproc")
    if qc_check:
        save_path = os.path.join(base_path, "nsddata_preproc", "quality_control")

    os.makedirs(save_path, exist_ok=True)


    if data_type == "resting-state":
        output_filename = os.path.join(save_path, f"subj{subject:02d}_timeseries_session{session:02d}_run{run:02d}_prep.nii.gz")

    elif data_type == "task":
        output_filename = os.path.join(save_path, f"subj{subject:02d}_betas_session{session:02d}_run{run:02d}_5mm.nii.gz")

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