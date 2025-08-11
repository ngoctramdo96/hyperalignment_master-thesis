#%%
# IMPORT PACKAGES #
################### 
import os 
from gpu_HyperAlign import * 
from gpu_hyperalign_utils import *
from nilearn import datasets
import matplotlib.pyplot as plt
import nibabel as nib
from scipy.stats import pearsonr


#%%
# DEFINE PATHS #
################

base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset"
# base_path =r"C:\Users\Tram\Desktop\data"

input_path = os.path.join(base_path, "nsddata_preproc")
template_dir = os.path.join(base_path, "nsddata", "templates" )

data_type = "task"

#%%
# LOAD DATA #
#############

sess = 24
subject_list = range(5)

if data_type == "task":
    file_names = [f"subj{subject+1:02d}_task_train.nii.gz" for subject in subject_list]
elif data_type == "rest":
    file_names = [f"subj{subject+1:02d}_timeseries_session{sess:02d}_run01_5mm.nii.gz" for subject in subject_list]

train_data = []
for file in file_names:
    # train_data.append(nib.load(os.path.join(input_path, file)).get_fdata())
    train_data.append(nib.load(os.path.join(input_path, file)).slicer[20:35, 20:35, 20:35, :].get_fdata())

train_data = cp.stack(cp.array(train_data))
brain_mask = cp.array(datasets.load_mni152_brain_mask(resolution=5).get_fdata()[20:35, 20:35, 20:35])
atlas = cp.load(os.path.join(template_dir,"harvard_oxford_atlas_5mm.npy"))[20:35, 20:35, 20:35]


#%% 
### ALIGNMENT ###

reference = "common"
hyp_mode = "spatial" #options: spatial, voxel_correlation, parcellation
stride = 50
radius = 2
normalize_method = "zscore"
svd_mode = "truncated"
svd_components = cp.array([10])
svd_variance_threshold = cp.array([0.8])

#%%

# ALIGNMENT - GPU #
# aligner = HyperAlign(train_data,
#                     reference=reference, 
#                     hyp_mode=hyp_mode,
#                     brain_mask=brain_mask,
#                     atlas=atlas)


# gpu = aligner.preprocess_inputs_RHA(normalize_method=normalize_method, save=False).get()
# gpu = aligner.preprocess_inputs_CHA(normalize_method="fisher_z", save=False)


# gpu_results = aligner.align(cal_perf_metrics=True, 
#               svd_mode=svd_mode, 
#               svd_components=svd_components, 
#               svd_variance_threshold=svd_variance_threshold)


# SEARCHLIGHT ALIGNMENT 
if svd_variance_threshold is not None:
    output_dir_name = f'test_gpu_hyp-{hyp_mode}_stride{stride}_radius{radius}_{normalize_method}_{svd_mode}svd-{svd_variance_threshold}'
else:
    output_dir_name = f'test_gpu_hyp-{hyp_mode}_stride{stride}_radius{radius}_{normalize_method}_{svd_mode}svd-{svd_components}'

aligner = SL_HyperAlign(train_data,
                    reference=reference, 
                    hyp_mode=hyp_mode,
                    brain_mask=brain_mask,
                    atlas=atlas,
                    stride=stride,
                    radius=radius,
                    output_dir = output_dir_name)

gpu = aligner.preprocess_inputs_RHA(normalize_method=normalize_method, save=False)
# gpu = aligner.preprocess_inputs_CHA(normalize_method="fisher_z", save=False)

gpu_results = aligner.sl_align(cal_perf_metrics=True, 
              svd_mode=svd_mode, 
              svd_components=svd_components, 
              svd_variance_threshold=svd_variance_threshold)

#%%
### ALIGNMENT - CPU  ###

from HyperAlign import * 
from hyperalign_utils import *

# load resting data in numpy format
train_data = train_data.get()
train_data = [train_data[i, :, :, :] for i in range(train_data.shape[0])]
# aligner_cpu = HyperAlign(train_data,
#                     reference=reference, 
#                     hyp_mode=hyp_mode,
#                     brain_mask=brain_mask,
#                     atlas=atlas)



# cpu = aligner_cpu.preprocess_inputs_RHA(normalize_method=normalize_method, save=False)
# cpu = aligner_cpu.preprocess_inputs_CHA(normalize_method="fisher_z", save=False)

# cpu_results = aligner_cpu.align(cal_perf_metrics=True, 
#               svd_mode=svd_mode, 
#               svd_components=svd_components, 
#               svd_variance_threshold=svd_variance_threshold.get())


# SEARCHLIGHT ALIGNMENT
if svd_variance_threshold is not None:
    output_dir_name_cpu = f'test_cpu_hyp-{hyp_mode}_stride{stride}_radius{radius}_{normalize_method}_{svd_mode}svd-{svd_variance_threshold}'
else:
    output_dir_name_cpu = f'test_cpu_hyp-{hyp_mode}_stride{stride}_radius{radius}_{normalize_method}_{svd_mode}svd-{svd_components}'


aligner_cpu = SL_HyperAlign(train_data,
                    reference=reference, 
                    hyp_mode=hyp_mode,
                    brain_mask=brain_mask.get(),
                    atlas=atlas.get(),
                    stride=stride,
                    radius=radius,
                    output_dir=output_dir_name_cpu)

cpu = aligner_cpu.preprocess_inputs_RHA(normalize_method=normalize_method, save=False)
# cpu = aligner_cpu.preprocess_inputs_CHA(normalize_method="fisher_z", save=False)

cpu_results = aligner_cpu.sl_align(cal_perf_metrics=True, 
              svd_mode=svd_mode, 
              svd_components=svd_components.get(), 
              svd_variance_threshold=svd_variance_threshold.get())

#%%
# TEST NEW COMMON MODEL #
print("with common model")
for i in subject_list:
    print(pearsonr(cpu_results['common_model'][0].flatten(), 
    cpu_results['aligned_data_list'][i].flatten())[0])

print("with each other")
for i in subject_list:
    print(pearsonr(cpu_results['aligned_data_list'][i].flatten(), 
    cpu_results['aligned_data_list'][i+1].flatten())[0])

for i in subject_list:
    print(pearsonr(aligner_cpu.preprocessed_data_list[i].flatten(), 
    aligner_cpu.preprocessed_data_list[i+1].flatten())[0])


#%%
# COMPARE PREP RHA and CHA #
for i in subject_list:
    diff = cpu[i] - gpu[i]
    plt.hist(diff.flatten(), bins=500)  # 30 bins, you can adjust this number
    plt.show()

    plt.imshow(cpu[i])
    plt.show()
    plt.imshow(gpu[i])
    plt.show()

    pearson_corr, p_value = pearsonr(cpu[i].flatten(), 
                                     gpu[i].flatten())
    print(pearson_corr)
    print(p_value)

print(np.allclose(gpu, cpu))

#%%
# TEST SAVING PREP - CPU #
prep_cpu = []
for subj in subject_list:
    subj_str = f'{subj+1:02d}'

    file_path = os.path.join(output_dir_name_cpu, 
                            f"prep_subj{subj_str}_{hyp_mode}.h5")
    prep_cpu.append(load_h5py_data(file_path))

np.all(prep_cpu[0] == aligner_cpu.preprocessed_data_list[0])

#%%
# TEST SAVING PREP - GPU # 
prep_gpu = []
for subj in subject_list:
    subj_str = f'{subj+1:02d}'

    file_path = os.path.join(output_dir_name, 
                            f"prep_subj{subj_str}_{hyp_mode}.h5")
    prep_gpu.append(load_h5py_data(file_path))

np.all(prep_gpu[0] == aligner.preprocessed_data[0, :, :])

#%%
# COMPARE ALIGNED DATA # 

# aligned_gpu = gpu_results['aligned_data'].get()
# aligned_gpu = cp.stack(gpu_results['aligned_data']).get()

aligned_gpu = []
for subj in subject_list:
    subj_str = f'{subj+1:02d}'
    ref_str = f'{reference+1:02d}' if reference != "common" else "common_model"

    file_path = os.path.join(output_dir_name, 
                            f"aligned_subj{subj_str}_{hyp_mode}_refsubj-{ref_str}.h5")
    aligned_gpu.append(load_h5py_data(file_path))

aligned_gpu = np.stack(aligned_gpu)
aligned_cpu = np.stack(cpu_results['aligned_data_list'])

for i in subject_list:
    # diff = aligned_cpu[i] - aligned_gpu[i]
    # print(np.percentile(diff, 2.5))
    # print(np.percentile(diff, 97.5))

    # diff = diff.flatten()
    # print(max(diff))
    # print(min(diff))

    # plt.hist(diff, bins=50) 
    # plt.show()

    # plt.imshow(aligned_cpu[i])
    # plt.show()
    # plt.imshow(aligned_gpu[i])
    # plt.show()

    pearson_corr, p_value = pearsonr(aligned_cpu[i].flatten(), 
                                     aligned_gpu[i].flatten())
    print(pearson_corr)
    # print(p_value)

#%%
# COMPARE R # 
# R_gpu = gpu_results['Rs'].get()
R_gpu = []
for subj in subject_list:
    subj_str = f'{subj+1:02d}'
    ref_str = f'{reference+1:02d}' if reference != "common" else "common_model"

    file_path = os.path.join(output_dir_name, 
                            f"R_subj{subj_str}_{hyp_mode}_ref{ref_str}.h5")

    R_gpu.append(load_h5py_data(file_path))

R_gpu = np.stack(R_gpu)
R_cpu = np.stack(cpu_results['transformation_matrices'])

for i in subject_list:
    diff = R_cpu[i] - R_gpu[i]

    print(np.percentile(diff, 2.5))
    print(np.percentile(diff, 97.5))

    diff = diff.flatten()
    # print(min(diff))
    # print(max(diff))

    # plt.plot(diff, "bo", markersize=0.1)
    # plt.show()

    # plt.hist(diff, bins=100) 
    # plt.show()

    pearson_corr, p_value = pearsonr(R_cpu[i].flatten(), 
                                     R_gpu[i].flatten())
    print(pearson_corr)
    # print(p_value)

#%%
# COMPARE COMMON MODEL # 
file_path = os.path.join(output_dir_name, f"commonmodel_{hyp_mode}.h5")
common_model_gpu = load_h5py_data(file_path)

common_model_cpu = cpu_results['common_model'][0]

diff = common_model_cpu - common_model_gpu
plt.hist(diff.flatten(), bins=50) 
plt.show()

plt.imshow(common_model_gpu)
plt.show()
plt.imshow(common_model_cpu)
plt.show()

pearson_corr, p_value = pearsonr(common_model_cpu.flatten(), 
                                 common_model_gpu.flatten())
print(pearson_corr)
print(p_value)

# TEST NEW COMMON MODEL FOR GPU #
print("with common model")
for i in subject_list:
    print(pearsonr(common_model_gpu.flatten(), 
    aligned_gpu[i, :, :].flatten())[0])

print("with each other")
for i in subject_list:
    print(pearsonr(aligned_gpu[i, :, :].flatten(), 
    aligned_gpu[i+1, :, :].flatten())[0])

for i in subject_list:
    print(pearsonr(aligner.preprocessed_data[i, :, :].flatten(), 
    aligner.preprocessed_data[i+1, :, :].flatten())[0])

#%%
# perf metric
from gpu_hyperalign_utils import load_h5py_data
file_path = os.path.join(output_dir_name, f"perf_metrics_{hyp_mode}.h5")
gpu_perf_metrics = load_h5py_data(file_path)

for key in gpu_perf_metrics:
    print(key)
    diff = gpu_perf_metrics[key] - cpu_results['perf_metrics'][key]
    # plt.plot(diff)
    # plt.show()
    print(np.nanmean(diff))

#%%
import psutil
from pynvml import *

def print_cpu_memory():
    mem = psutil.virtual_memory()
    print("=== CPU Memory (RAM) ===")
    print(f"Total RAM:     {mem.total / 1024**3:.2f} GB")
    print(f"Available RAM: {mem.available / 1024**3:.2f} GB")
    print(f"Used RAM:      {mem.used / 1024**3:.2f} GB")
    print(f"RAM Usage:     {mem.percent:.2f}%")
    print()

def print_gpu_memory():
    nvmlInit()
    handle = nvmlDeviceGetHandleByIndex(0)
    mem_info = nvmlDeviceGetMemoryInfo(handle)
    print("=== GPU Memory ===")
    print(f"Total GPU memory: {mem_info.total / 1024**3:.2f} GB")
    print(f"Free GPU memory:  {mem_info.free / 1024**3:.2f} GB")
    print(f"Used GPU memory:  {mem_info.used / 1024**3:.2f} GB")

if __name__ == "__main__":
    print_cpu_memory()
    print_gpu_memory()