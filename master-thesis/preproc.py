"""
This script downsample and mask data based on MNI 5mm template provided by nilearn and export data in nii.gz
--- FIX For betas, it additionally changes betas to original version (percentage of change) since NSD author multiplied data by 300 and convert to int16 
--- FIX Finally, betas of common images seen by all participants are extract and orgnaized in train and test set
Check: https://cvnlab.slite.page/p/6CusMRYfk0/Functional-data-NSD)
Note: screening betas show that there are suspicous values after transformation
e.g percentage of change in signal of 109% (suggested clipping issue for int16 - range: [-32,768, 32,767])
"""


#%%
##### LOAD PACKAGES and DEFINE PATHS + OTHER PARAMETERS #####
#############################################
import os
from nilearn import datasets
from preproc_utils import * 

# base_path = "D:/nsd_tram/natural-scenes-dataset" #if use WindowPC
base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset" #if use LaptopLinux
nsd_timeseries_nuisance = os.path.join(base_path, "nsddata_timeseries","ppdata")
output_path = os.path.join(base_path, "nsddata_preproc")

# general:
subjects = range(1,4)
sessions = range(21, 22)       # include session 21 to 30 where all participants have resting-state data
data_type = "resting-state" # "betas" for betas data or "resting-state" for resting state data

# for downsampling
resolution = 5 # desired reoslution for downsampling 
interpmethod = "linear"
mni_template = datasets.load_mni152_template(resolution=resolution)
mni_brain_mask = datasets.load_mni152_brain_mask(resolution=resolution)
#%%
##### PRERPOCESS #####
######################

if data_type == "resting-state":
    runs = [14]       # 1 and 14 are resting state, the others are task
elif data_type == "betas":
    runs = range(2, 14)       # 1 and 14 are resting state, the others are task

for subject in subjects:
    for session in sessions:
        for run in runs:

            print('Subject: ', subject)
            print('Session: ', session)
            print("Run: ", run)

            # Step 1: MNI1mm normalization - provided by NSD authors
            print("Normalizing...")
            normalized_data = mni_normalize_NSD(subject, session, run, data_path=base_path)

            # Step 2:
            if data_type == "resting-state":
                print("Denoising...")
                # denoise by regress out motion and physiological signal
                denoised_data = denoise(subject, session, run, nuisance_path=nsd_timeseries_nuisance, fmri_data=normalized_data)
                del normalized_data
            
            elif data_type == "betas":
                pass
            
            # Step 3: Downsampling
            print("Downsampling...")
            if data_type == "resting-state":
                downsampling(subject, session, run, denoised_data, data_type,
                              output_path, mni_template, mni_brain_mask,
                              save_output=True, resolution=resolution, 
                              interpmethod=interpmethod)
                del denoised_data

            elif data_type == "betas":
                pass

############################################################################################

#%%
### SANITY CHECK ###
####################

subject = 1
session = 21
run = 1

#%%
# CHECK STD 
import nibabel as nib
cleaned_img = nib.load(f'{output_path}/subj{subject:02d}_timeseries_session{session:02d}_run{run:02d}_MNI5mm_masked.nii.gz')
data = cleaned_img.get_fdata()

from nilearn import plotting
plotting.plot_img(image.slicer[:, :,:, 100])

std = data.std(axis=3)
import matplotlib.pyplot as plt
for i in range(10):
    plt.imshow(std[:, :, i])
    plt.colorbar()
    plt.show()

#%%
# CHECK WITH PCA AND ICA, expect to find uncorrelated and independant components

from sklearn.decomposition import PCA, FastICA
data_reshaped = data.reshape(-1, data.shape[-1])
pca = PCA(n_components=50)
data_reduced = pca.fit_transform(data_reshaped.T)
correlation_matrix = np.corrcoef(data_reduced)

corr_flatten = correlation_matrix.flatten()
bins = np.linspace(min(corr_flatten), max(corr_flatten), 20)  # 5 bins, adjust as needed
counts, edges = np.histogram(corr_flatten, bins=bins)

total = len(corr_flatten)
percentages = (counts / total) * 100

# Create bar plot
plt.figure(figsize=(8, 6))
plt.bar(edges[:-1], percentages, width=np.diff(edges), color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'], align='edge')
plt.xlabel('Value Range')
plt.xticks(edges, rotation=60)
plt.show()


ica = FastICA(n_components=50, random_state=42)  # random_state for reproducibility
data_reduced = ica.fit_transform(data_reshaped.T)
correlation_matrix = np.corrcoef(data_reduced)

corr_flatten = correlation_matrix.flatten()
bins = np.linspace(min(corr_flatten), max(corr_flatten), 20)  # 5 bins, adjust as needed
counts, edges = np.histogram(corr_flatten, bins=bins)

total = len(corr_flatten)
percentages = (counts / total) * 100

# Create bar plot
plt.figure(figsize=(8, 6))
plt.bar(edges[:-1], percentages, width=np.diff(edges), color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'], align='edge')
plt.xlabel('Value Range')
plt.xticks(edges, rotation=60)
plt.show()

#%%
# CHECK GLOBAL SIGNAL
from nilearn.maskers import NiftiMasker
from nilearn import datasets
import matplotlib.pyplot as plt

fmri_img = nib.load(f'{base_path}/nsddata_timeseries/ppdata/subj{subject:02d}/func1mm/timeseries/timeseries_session{session:02d}_run{run:02d}.nii.gz')

# Optional: use a template mask
mask = datasets.load_mni152_brain_mask()
masker = NiftiMasker(mask_img=mask, standardize=False)

mean_ts_before = masker.fit_transform(fmri_img).mean(axis=1)
mean_ts_after = masker.transform(cleaned_img).mean(axis=1)

plt.figure(figsize=(10, 4))
plt.plot(mean_ts_before[:100], label='Before Cleaning')
plt.plot(mean_ts_after[:100], label='After Cleaning')
plt.title("Global Signal")
plt.legend()
plt.show()

std_ts_before = masker.fit_transform(fmri_img).std(axis=1)
std_ts_after = masker.transform(cleaned_img).std(axis=1)

plt.figure(figsize=(10, 4))
plt.plot(std_ts_before[:100], label='Before Cleaning')
plt.plot(std_ts_after[:100], label='After Cleaning')
plt.title("Global Signal")
plt.legend()
plt.show()

#%%
### DVARS ###

"""
DVARS essentially captures how much the intensity of a brain image changes from one time point to the next. 
It is calculated by taking the temporal derivative of each voxel's timecourse (the change in signal over time), 
and then computing the root mean square (RMS) of these changes across all voxels in the brain for each time point.
"""

import nipype.pipeline.engine as pe
from nipype.algorithms.confounds import ComputeDVARS
import os


cleaned_img = nib.load(f'{output_path}/subj{subject:02d}_timeseries_session{session:02d}_run{run:02d}_MNI5mm_masked.nii.gz')
mni_brain_mask = datasets.load_mni152_brain_mask(resolution=resolution)


fmri_img = nib.load(f'{base_path}/nsddata_timeseries/ppdata/subj{subject:02d}/func1mm/timeseries/timeseries_session{session:02d}_run{run:02d}.nii.gz')                                                    
brain_mask_ori_path = os.path.join(base_path, "nsddata", "template", "MNI152_T1_1mm_brain.nii.gz")
output_dir = os.getcwd()

print("Calculating DVARS BEFORE cleaning...")
dvars_node_bef = pe.Node(ComputeDVARS(
    in_file=fmri_img,
    in_mask=brain_mask_ori_path,
    save_all=True,   # Saves the raw DVARS time series
    save_nstd=True,  # Saves the non-standardized DVARS
    save_std=True    # Saves the standardized DVARS
), name='calculate_dvars_bef')

dvars_node_bef.base_dir = output_dir
result_bef = dvars_node_bef.run()

nstd_dvars_file_bef = result_bef.outputs.out_nstd
print(f"DVARS (non-standardized) BEFORE cleaning saved to: {nstd_dvars_file_bef}")

dvars_values_bef = np.loadtxt(nstd_dvars_file_bef)
print("First 10 DVARS values (BEFORE cleaning):", dvars_values_bef[:10])


print("\nCalculating DVARS AFTER cleaning...")
dvars_node_aft = pe.Node(ComputeDVARS(
    in_file=cleaned_img,
    in_mask=mni_brain_mask, # Use the mask appropriate for your cleaned data's space
    save_all=True,
    save_nstd=True,
    save_std=True
), name='calculate_dvars_aft')

dvars_node_aft.base_dir = output_dir
result_aft = dvars_node_aft.run()

nstd_dvars_file_aft = result_aft.outputs.out_nstd
print(f"DVARS (non-standardized) AFTER cleaning saved to: {nstd_dvars_file_aft}")

dvars_values_aft = np.loadtxt(nstd_dvars_file_aft)
print("First 10 DVARS values (AFTER cleaning):", dvars_values_aft[:10])

#%%




