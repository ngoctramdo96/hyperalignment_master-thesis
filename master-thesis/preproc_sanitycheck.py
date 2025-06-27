#%%
### SANITY CHECK ###
####################

#NOTE: For report for master thesis, run pipeline again for the test subject, with every between results exported + add mean back
#CAVEAT: Set qc=true to prevent overwrite file with add mean back

import nibabel as nib
from nilearn import plotting, image, datasets
import matplotlib.pyplot as plt
import os
import numpy as np

subject = 1
session = 21
run = 14
resolution=5

# base_path = "D:/nsd_tram/natural-scenes-dataset" #if use WindowPC
base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset" #if use LaptopLinux
output_path = os.path.join(base_path, "nsddata_preproc")

#%%
### BETA MAPS ###

# ONE TRIAL PLOT 

beta_img_bef = nib.load(f'{output_path}/quality_control/nsddata_betas/subj{subject:02d}_betas_session{session:02d}_run{run:02d}_1mm.nii.gz')
beta_img_aft = nib.load(f'{output_path}/subj{subject:02d}_betas_session{session:02d}_run{run:02d}_5mm.nii.gz')

template1mm = datasets.load_mni152_template(resolution=1)
template_lower_res = datasets.load_mni152_template(resolution=resolution)

# Fix affine: copy MNI affine onto beta image (dangerous for analysis, fine for plotting)
# fixed_beta_img_bef = nib.Nifti1Image(beta_img_bef.get_fdata(), affine=template1mm.affine)
# fixed_beta_img_aft = nib.Nifti1Image(beta_img_aft.get_fdata(), affine=template_lower_res.affine)

# trial_img_bef = image.index_img(fixed_beta_img_bef, 0)
# trial_img_aft = image.index_img(fixed_beta_img_aft, 0)

trial_img_bef = image.index_img(beta_img_bef, 0)
trial_img_aft = image.index_img(beta_img_aft, 0)

plotting.plot_stat_map(trial_img_bef, bg_img=template1mm, threshold=2.0,
                       display_mode='ortho', cut_coords=(0, 0, 0),
                       colorbar=True, black_bg=False)
plotting.show()

plotting.plot_stat_map(trial_img_aft, bg_img=template_lower_res, threshold=2.0,
                       display_mode='ortho', cut_coords=(0, 0, 0),
                       colorbar=True, black_bg=False)
plotting.show()

# MEAN
mean_beta_bef = image.mean_img(beta_img_bef)
mean_beta_aft = image.mean_img(beta_img_aft)


data_bef = mean_beta_bef.get_fdata()
vmin_bef, vmax_bef = np.percentile(data_bef, [1, 99]) 

plotting.plot_stat_map(mean_beta_bef, bg_img=template1mm, threshold=None,
                       display_mode='ortho', colorbar=True,
                       title="Mean Beta",
                       black_bg=False, cut_coords=(0, 0, 0), alpha=0.7)#, vmax=vmax, vmin=vmin)
plt.show()

data_aft = mean_beta_aft.get_fdata()
vmin_aft, vmax_aft = np.percentile(data_aft, [1, 99]) 

plotting.plot_stat_map(mean_beta_aft, bg_img=template_lower_res, threshold=None,
                       display_mode='ortho', colorbar=True,
                       title="Mean Beta",
                       black_bg=False, cut_coords=(0, 0, 0), cmap="cold_hot", alpha=0.7) #, vmax=vmax, vmin=vmin)
plt.show()

# VARIANCE
beta_data_bef = beta_img_bef.get_fdata()
beta_var_bef = np.var(beta_data_bef, axis=3)

from nibabel import Nifti1Image
var_img = Nifti1Image(beta_var_bef, beta_img_bef.affine)
vmin, vmax = np.percentile(beta_var_bef, [1, 99]) 

plotting.plot_stat_map(var_img, bg_img=None, display_mode='ortho',
                       colorbar=True, title='Voxel-wise Beta Variance',
                       black_bg=False, alpha=0.7)#, vmin=vmin, vmax=vmax)
plt.show()

beta_data_aft = beta_img_aft.get_fdata()
beta_var_aft = np.var(beta_data_aft, axis=3)

from nibabel import Nifti1Image
var_img = Nifti1Image(beta_var_aft, beta_img_aft.affine)
vmin, vmax = np.percentile(beta_var_aft, [1, 99]) 

plotting.plot_stat_map(var_img, bg_img=None, display_mode='ortho',
                       colorbar=True, title='Voxel-wise Beta Variance',
                       black_bg=False, alpha=0.7)#, vmin=vmin, vmax=vmax)
plt.show()

# OUTLIER DETECTION

trial_means_bef = beta_data_bef.mean(axis=(0, 1, 2))  # shape: (n_trials,)

plt.figure(figsize=(10, 4))
plt.plot(trial_means_bef, marker='o')
plt.axhline(np.mean(trial_means_bef), color='gray', linestyle='--')
plt.title("Mean Beta per Trial")
plt.xlabel("Trial")
plt.ylabel("Mean Beta")
plt.grid(True)
plt.show()


trial_means_aft = beta_data_aft.mean(axis=(0, 1, 2))  # shape: (n_trials,)

plt.figure(figsize=(10, 4))
plt.plot(trial_means_aft, marker='o')
plt.axhline(np.mean(trial_means_aft), color='gray', linestyle='--')
plt.title("Mean Beta per Trial")
plt.xlabel("Trial")
plt.ylabel("Mean Beta")
plt.grid(True)
plt.show()

#%%
# CHECK STD OF PREPROCESSED IMAGE 
cleaned_img = nib.load(f'{output_path}/quality_control/subj{subject:02d}_timeseries_session{session:02d}_run{run:02d}_prep.nii.gz')
data = cleaned_img.get_fdata()

from nilearn import plotting
plotting.plot_img(cleaned_img.slicer[:, :,:, 100])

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

fmri_img = nib.load(f'{base_path}/nsddata_timeseries/ppdata/subj{subject:02d}/func1mm/timeseries/timeseries_session{session:02d}_run{run:02d}.nii.gz')

# Optional: use a template mask
mask = datasets.load_mni152_brain_mask()
masker = NiftiMasker(mask_img=mask, standardize=False)

mean_ts_before = masker.fit_transform(fmri_img).mean(axis=1)
mean_ts_after = masker.transform(cleaned_img).mean(axis=1)

plt.figure(figsize=(10, 4))
plt.plot(mean_ts_before, label='Before Cleaning')
plt.plot(mean_ts_after, label='After Cleaning')
plt.title("Global Signal")
plt.legend()
plt.show()

std_ts_before = masker.fit_transform(fmri_img).std(axis=1)
std_ts_after = masker.transform(cleaned_img).std(axis=1)

plt.figure(figsize=(10, 4))
plt.plot(std_ts_before, label='Before Cleaning')
plt.plot(std_ts_after, label='After Cleaning')
plt.legend()
plt.show()

#%%
### MORE QC METRICS ###
from nilearn import datasets

MNI1mm_img_path = os.path.join(output_path, "quality_control", "nsddata_timeseries_MNI", f'subj{subject:02d}_timeseries_session{session:02d}_run{run:02d}.nii.gz')                                               
denoised_img_path = os.path.join(output_path, "quality_control", "nsddata_timeseries_denoised", f'subj{subject:02d}_timeseries_session{session:02d}_run{run:02d}.nii.gz')
ds_img_path = os.path.join(output_path, "quality_control", f'subj{subject:02d}_timeseries_session{session:02d}_run{run:02d}_prep.nii.gz')

brain_mask_MNI1mm_path = os.path.join(base_path, "nsddata", "templates", "MNI152_T1_1mm_brain_mask.nii.gz")
brain_mask_lower_res = datasets.load_mni152_brain_mask(resolution=resolution)
brain_mask_lower_res_path = os.path.join(base_path, "nsddata", "templates", f"MNI152_T1_{resolution}mm_brain_mask.nii.gz")
nib.save(brain_mask_lower_res, brain_mask_lower_res_path)

#%%
### DVARS ###
"""
DVARS essentially captures how much the intensity of a brain image changes from one time point to the next. 
It is calculated by taking the temporal derivative of each voxel's timecourse (the change in signal over time), 
and then computing the root mean square (RMS) of these changes across all voxels in the brain for each time point.
It is suitable for checking effect of the cleaning of motion signal.
"""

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

dvars_values_mni = compute_dvars(MNI1mm_img_path, brain_mask_MNI1mm_path)
dvars_values_denoised = compute_dvars(denoised_img_path, brain_mask_MNI1mm_path)
dvars_values_ds = compute_dvars(ds_img_path, brain_mask_lower_res_path)


from scipy.stats import zscore
plt.figure(figsize=(15, 5))
plt.plot(dvars_values_mni, label="mni")
plt.plot(dvars_values_denoised, label="denoise")
plt.plot(dvars_values_ds, label="ds")
plt.legend()
plt.show()

#%%
### Global Correlation ###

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

gcor_mni = compute_gcor(MNI1mm_img_path)
gcor_denoised = compute_gcor(denoised_img_path)
gcor_ds = compute_gcor(ds_img_path)

print(gcor_mni)
print(gcor_denoised)
print(gcor_ds)

#%%
### tSNR ###
"""
Since cleaning using nilearn with detrend = True and default filter is Butterworth, mean values are removed (in detrend) or attenuated (in Butterworth)
To be able to calulate tSNR, please add mean back to the data after cleaning  - see preproc_utils.py
"""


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

tsnr_mni = calculate_tSNR(MNI1mm_img_path)
tsnr_denoised = calculate_tSNR(denoised_img_path)
tsnr_ds = calculate_tSNR(ds_img_path)

plt.plot(tsnr_mni.flatten(), label="mni")
plt.plot(tsnr_denoised.flatten(), label="denoised")
plt.plot(tsnr_ds.flatten(), label="ds")
plt.legend()

print(np.mean(tsnr_mni))
print(np.mean(tsnr_denoised))
print(np.mean(tsnr_ds))

# all positive tSNR after cleaning is expected because of masking out non-brain voxels
#%%
tsnr_mni_img = nib.Nifti1Image(tsnr_mni, affine=nib.load(brain_mask_MNI1mm_path).affine)
tsnr_denoised_img = nib.Nifti1Image(tsnr_denoised, affine=nib.load(brain_mask_MNI1mm_path).affine)
tsnr_ds_img = nib.Nifti1Image(tsnr_ds, affine=nib.load(brain_mask_lower_res_path).affine)

#%%
plotting.plot_stat_map(tsnr_mni_img,
                      title='tSNR Map MNI',
                      colorbar=True,
                      cmap='viridis')

plotting.show()


plotting.plot_stat_map(tsnr_denoised_img,
                      title='tSNR Map Denoised',
                      colorbar=True,
                      cmap='viridis')

plotting.show()

plotting.plot_stat_map(tsnr_ds_img,
                      title='tSNR Map DS',
                      colorbar=True,
                      cmap='viridis')

plotting.show()