#%%
# IMPORT PACKAGES #
################### 
import os 
from gpu_HyperAlign import * 
from gpu_hyperalign_utils import *
from nilearn import datasets
import matplotlib.pyplot as plt
import nibabel as nib

#%%
# DEFINE PATHS #
################

base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset"
# base_path =r"C:\Users\Tram\Desktop\data"

input_path = os.path.join(base_path, "nsddata_preproc")
template_dir = os.path.join(base_path, "nsddata", "templates" )

#%%
# LOAD DATA #
#############
sess = 21
subject_list = range(3)

train_data = [nib.load(
        os.path.join(input_path, 
                     f"subj{subject+1:02d}_task_train.nii.gz")
                     ).get_fdata() for subject in subject_list]
train_data = cp.stack(cp.array(train_data))
brain_mask = cp.array(datasets.load_mni152_brain_mask(resolution=5).get_fdata())

#%% 
### ALIGNMENT ###
reference = "common"
hyp_mode = "spatial"
stride = 4000
radius = 20
normalize_method = "zscore"
svd_mode = "truncated"
svd_components = 10
svd_variance_threshold = None

aligner = HyperAlign(train_data,
                    reference=reference, 
                    hyp_mode=hyp_mode,
                    brain_mask=brain_mask)

gpu = aligner.preprocess_inputs_RHA(normalize_method=normalize_method, save=False).get()
gpu_results = aligner.align(cal_perf_metrics=True, 
              svd_mode=svd_mode, 
              svd_components=svd_components, 
              svd_variance_threshold=svd_variance_threshold)


#%%
from HyperAlign import * 
from hyperalign_utils import *

# load resting data in numpy format
train_data = [nib.load(
        os.path.join(input_path, 
                     f"subj{subject+1:02d}_task_train.nii.gz")
                     ).get_fdata() for subject in subject_list]

brain_mask = datasets.load_mni152_brain_mask(resolution=5).get_fdata()
aligner = HyperAlign(train_data,
                    reference=reference, 
                    hyp_mode=hyp_mode,
                    brain_mask=brain_mask)

cpu = np.array(aligner.preprocess_inputs_RHA(normalize_method=normalize_method, save=False))

cpu_results = aligner.align(cal_perf_metrics=True, 
              svd_mode=svd_mode, 
              svd_components=svd_components, 
              svd_variance_threshold=svd_variance_threshold)

#%%
np.allclose(gpu, cpu)
diff = cpu - gpu 
plt.plot(diff.flatten())
print(diff.min())
print(diff.max())

#%%
aligned_gpu = gpu_results['aligned_data'].get()
aligned_cpu = np.stack(cpu_results['aligned_data_list'])

assert np.allclose (aligned_cpu, aligned_gpu, "different results")

#%%
R_gpu = gpu_results['transformation_matrices'].get()
R_cpu = np.stack(cpu_results['transformation_matrices'])

assert np.allclose (R_cpu, R_gpu, "different results")

#%%
assert np.allclose(gpu_results['common_model'].get(), cpu_results['common_model'], "different results")

#%%
# perf metric
for key in gpu_results['perf_metrics'].keys():
    print(key)
    assert np.allclose(gpu_results['perf_metrics'][key].get(), cpu_results['perf_metrics'][key], "different results")

#%%


#%%
