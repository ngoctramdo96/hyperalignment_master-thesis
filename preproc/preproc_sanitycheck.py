

#%%
# LOAD PACKAGES AND DEFINE PATH #
################################

import numpy as np
import matplotlib.pyplot as plt
import nibabel as nib
from nilearn import plotting, image, datasets
from nilearn.maskers import NiftiMasker
import os
from sklearn.decomposition import PCA, FastICA
from preproc_utils import * 


base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset"

ori_dir = os.path.join(base_path, "nsddata_timeseries", "ppdata") # original 1mm data
prep_dir = os.path.join(base_path, "nsddata_preproc") # preprocessed data

template_dir = os.path.join(base_path, "nsddata", "templates")
mni_nsd = nib.load(os.path.join(template_dir, "MNI152_T1_1mm.nii.gz"))

resolution = 5 # downsampling resolution used in preprocessing 
mni_nilearn = datasets.load_mni152_template(resolution=resolution)

#%%
# LOAD DATA #
#############
sub = "03"
sess = "23" 
run = "14" #from session 21 to 30, run 1 and 14 are resting state 
data_type = "timeseries" #timeseries or betas 

ori = nib.load(os.path.join(ori_dir, 
                             f"subj{sub}", 
                             "func1mm", "timeseries", 
                             f"timeseries_session{sess}_run{run}.nii.gz"
                             ))


prep = nib.load(os.path.join(
    prep_dir, f"subj{sub}_{data_type}_session{sess}_run{run}_{resolution}mm.nii.gz"
    ))

print(ori.shape)
print(ori.header.get_zooms())
print(ori.header.get_xyzt_units())

print(prep.shape)
print(prep.header.get_zooms())
print(prep.header.get_xyzt_units())


#%%
# PLOT SOME SLICES
print(ori.shape)
slice = ori.slicer[:, :, :, 150:151]
plotting.plot_img(slice, display_mode="ortho")

print(prep.shape)
slice = prep.slicer[:, :, :, 20:21]
if data_type == "betas":
    plotting.plot_stat_map(slice)
else:
    plotting.plot_img(slice, display_mode="ortho")

#%%
# CHECK META DATA
print(ori.shape)
print(ori.header.get_zooms())
print(ori.header.get_xyzt_units())
print(ori.affine)
print(mni_nsd.affine)

print(prep.shape)
print(prep.header.get_zooms())
print(prep.header.get_xyzt_units())
print(prep.affine)
print(mni_nilearn.affine)


#%%
### SANITY CHECK ###  
####################

#NOTE: For report for master thesis, run pipeline again for the test subject, with every between results exported + add mean back
#CAVEAT: Set qc=true to prevent overwrite file with add mean back


#%%
### BETA MAPS ###

if data_type == "betas":

    # ONE TRIAL PLOT 
    ori_beta = nib.load(f'{prep_dir}/quality_control/nsddata_betas/subj{sub}_betas_session{sess}_run{run}_1mm.nii.gz')
    prep_beta = prep

    template_ori = datasets.load_mni152_template(resolution=1)
    template_prep = datasets.load_mni152_template(resolution=resolution)

    trial_img_bef = image.index_img(ori_beta, 0)
    trial_img_aft = image.index_img(prep_beta, 0)

    plotting.plot_stat_map(trial_img_bef, bg_img=template_ori, threshold=2.0,
                        display_mode='ortho', cut_coords=(0, 0, 0),
                        colorbar=True, black_bg=False)
    plotting.show()

    plotting.plot_stat_map(trial_img_aft, bg_img=template_prep, threshold=2.0,
                        display_mode='ortho', cut_coords=(0, 0, 0),
                        colorbar=True, black_bg=False)
    plotting.show()

    # MEAN
    mean_beta_bef = image.mean_img(ori_beta)
    mean_beta_aft = image.mean_img(prep_beta)


    data_bef = mean_beta_bef.get_fdata()
    vmin_bef, vmax_bef = np.percentile(data_bef, [1, 99]) 

    plotting.plot_stat_map(mean_beta_bef, bg_img=template_ori, threshold=None,
                        display_mode='ortho', colorbar=True,
                        title="Mean Beta Before",
                        black_bg=False, cut_coords=(0, 0, 0), alpha=0.7)#, vmax=vmax, vmin=vmin)
    plt.show()

    data_aft = mean_beta_aft.get_fdata()
    vmin_aft, vmax_aft = np.percentile(data_aft, [1, 99]) 

    plotting.plot_stat_map(mean_beta_aft, bg_img=template_prep, threshold=None,
                        display_mode='ortho', colorbar=True,
                        title="Mean Beta After",
                        black_bg=False, cut_coords=(0, 0, 0), cmap="cold_hot", alpha=0.7) #, vmax=vmax, vmin=vmin)
    plt.show()

    # VARIANCE
    beta_data_bef = ori_beta.get_fdata()
    beta_var_bef = np.var(beta_data_bef, axis=3)

    from nibabel import Nifti1Image
    var_img = Nifti1Image(beta_var_bef, ori_beta.affine)
    vmin, vmax = np.percentile(beta_var_bef, [1, 99]) 

    plotting.plot_stat_map(var_img, bg_img=None, display_mode='ortho',
                        colorbar=True, title='Voxel-wise Beta Variance - Before',
                        black_bg=False, alpha=0.7)#, vmin=vmin, vmax=vmax)
    plt.show()

    beta_data_aft = prep_beta.get_fdata()
    beta_var_aft = np.var(beta_data_aft, axis=3)

    from nibabel import Nifti1Image
    var_img = Nifti1Image(beta_var_aft, prep_beta.affine)
    vmin, vmax = np.percentile(beta_var_aft, [1, 99]) 

    plotting.plot_stat_map(var_img, bg_img=None, display_mode='ortho',
                        colorbar=True, title='Voxel-wise Beta Variance - After',
                        black_bg=False, alpha=0.7)#, vmin=vmin, vmax=vmax)
    plt.show()

    # OUTLIER DETECTION - MEAN BETA PER TRIAL 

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
# FOR TIMESERIES
if data_type == "timeseries":

    ori_timeseries = ori
    prep_timeseries = prep

    # PLOT SOME SLICES
    # slice = ori_timeseries.slicer[:, :, :, 150:151]
    # plotting.plot_img(slice, display_mode="ortho")

    # slice = prep_timeseries.slicer[:, :, :, 40:41]
    # plotting.plot_img(slice, display_mode="ortho")

    # CHECK STD OF PREPROCESSED IMAGE 
    # print("Standard deviation")
    # std = prep_timeseries.get_fdata().std(axis=3)
    # for i in range(10):
    #     plt.imshow(std[:, :, i])
    #     plt.colorbar()
    #     plt.show()

    # CHECK WITH PCA, expect to find uncorrelated components
    # print("PCA")
    # pca = PCA(n_components=50)
    # prep_data = prep_timeseries.get_fdata()
    # data_reduced = pca.fit_transform(prep_data.reshape(-1, prep_timeseries.shape[-1]).T)
    # correlation_matrix = np.corrcoef(data_reduced)

    # corr_flatten = correlation_matrix.flatten()
    # bins = np.linspace(min(corr_flatten), max(corr_flatten), 20)  # 5 bins, adjust as needed
    # counts, edges = np.histogram(corr_flatten, bins=bins)

    # total = len(corr_flatten)
    # percentages = (counts / total) * 100

    # Create bar plot
    # plt.figure(figsize=(8, 6))
    # plt.bar(edges[:-1], percentages, width=np.diff(edges), color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'], align='edge')
    # plt.xlabel('Value Range')
    # plt.xticks(edges, rotation=60)
    # plt.show()

    # # CHECK WITH iCA, expect to find uncorrelated and independant components
    # print("ICA")
    # ica = FastICA(n_components=50, random_state=42)  # random_state for reproducibility
    # data_reduced = ica.fit_transform(prep_data.reshape(-1, prep_timeseries.shape[-1]).T)
    # correlation_matrix = np.corrcoef(data_reduced)

    # corr_flatten = correlation_matrix.flatten()
    # bins = np.linspace(min(corr_flatten), max(corr_flatten), 20)  # 5 bins, adjust as needed
    # counts, edges = np.histogram(corr_flatten, bins=bins)

    # total = len(corr_flatten)
    # percentages = (counts / total) * 100

    # Create bar plot
    # plt.figure(figsize=(8, 6))
    # plt.bar(edges[:-1], percentages, width=np.diff(edges), color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'], align='edge')
    # plt.xlabel('Value Range')
    # plt.xticks(edges, rotation=60)
    # plt.show()

    # CHECK GLOBAL SIGNAL
    # print("Global Signal")
    # mask = datasets.load_mni152_brain_mask()
    # masker = NiftiMasker(mask_img=mask, standardize=False)

    # mean_ts_before = masker.fit_transform(ori_timeseries).mean(axis=1)
    # mean_ts_after = masker.transform(prep_timeseries).mean(axis=1)

    # mean_ts_before -= mean_ts_before.mean()
    # plt.figure(figsize=(10, 4))
    # plt.plot(mean_ts_before, label='Before Cleaning')
    # plt.plot(mean_ts_after, label='After Cleaning')
    # plt.title("Global Signal")
    # plt.legend()
    # plt.show()

    # std_ts_before = masker.fit_transform(ori_timeseries).std(axis=1)
    # std_ts_after = masker.transform(prep_timeseries).std(axis=1)

    # std_ts_before -= std_ts_before.mean()
    # plt.figure(figsize=(10, 4))
    # plt.plot(std_ts_before, label='Before Cleaning')
    # plt.plot(std_ts_after, label='After Cleaning')
    # plt.legend()
    # plt.show()

    ### MORE QC METRICS ###
    print("Quality metrics")
    mni_1mm_img_path = os.path.join(prep_dir, "quality_control", "nsddata_timeseries_MNI", f'subj{sub}_timeseries_session{sess}_run{run}.nii.gz')                                               
    denoised_img_path = os.path.join(prep_dir, "quality_control", "nsddata_timeseries_denoised", f'subj{sub}_timeseries_session{sess}_run{run}.nii.gz')
    ds_img_path = os.path.join(prep_dir, f'subj{sub}_timeseries_session{sess}_run{run}_5mm.nii.gz')

    mask_1mm_path = os.path.join(base_path, "nsddata", "templates", "MNI152_T1_1mm_brain_mask.nii.gz")
    mask_prep_path = os.path.join(base_path, "nsddata", "templates", f"MNI152_T1_{resolution}mm_brain_mask.nii.gz")

    ### DVARS ###
    """
    DVARS essentially captures how much the intensity of a brain image changes from one time point to the next. 
    It is calculated by taking the temporal derivative of each voxel's timecourse (the change in signal over time), 
    and then computing the root mean square (RMS) of these changes across all voxels in the brain for each time point.
    It is suitable for checking effect of the cleaning of motion signal.
    """
    # print("DAVARS")
    # dvars_values_mni = compute_dvars(mni_1mm_img_path, mask_1mm_path)
    # dvars_values_denoised = compute_dvars(denoised_img_path, mask_1mm_path)
    # dvars_values_ds = compute_dvars(ds_img_path, mask_prep_path)

    # from scipy.stats import zscore
    # plt.figure(figsize=(15, 5))
    # plt.plot(dvars_values_mni, label="mni")
    # plt.plot(dvars_values_denoised, label="denoise")
    # plt.plot(dvars_values_ds, label="ds")
    # plt.legend()
    # plt.show()

    ### GLOBAL CORRELATION ###
    print("Global correlation")
    gcor_mni = compute_gcor(mni_1mm_img_path)
    gcor_denoised = compute_gcor(denoised_img_path)
    gcor_ds = compute_gcor(ds_img_path)

    print(gcor_mni)
    print(gcor_denoised)
    print(gcor_ds)

    ### tSNR ###
    """
    Since cleaning using nilearn with detrend = True and default filter is Butterworth, mean values are removed (in detrend) or attenuated (in Butterworth)
    To be able to calulate tSNR, please add mean back to the data after cleaning  - see preproc_utils.py
    """

    print("tSNR")

    tsnr_mni = calculate_tSNR(mni_1mm_img_path)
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
    tsnr_mni_img = nib.Nifti1Image(tsnr_mni, affine=nib.load(mask_1mm_path).affine)
    tsnr_denoised_img = nib.Nifti1Image(tsnr_denoised, affine=nib.load(mask_1mm_path).affine)
    tsnr_ds_img = nib.Nifti1Image(tsnr_ds, affine=nib.load(mask_prep_path).affine)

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

#%%