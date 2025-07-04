#%%
# IMPORT PACKAGES #
################### 
import os 
from HyperAlign import * 
from hyperalign_utils import *
from nilearn import datasets
import matplotlib.pyplot as plt
import nibabel as nib

#%%
# DEFINE PATHS #
################

base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset"
# base_path =r"C:\Users\Tram\Desktop\data"

data_path = os.path.join(base_path, "nsddata_preproc")
template_dir = os.path.join(base_path, "nsddata", "templates" )


#%%
# LOAD DATA #
#############
sess = 21
subject_list = range(3)

reference = "common"
hyp_mode_rest = "parcellation"
hyp_mode_task = "spatial"
stride = 4000
radius = 20
normalize_method_rest= "fisher_z"
normalize_method_task= "zscore"

svd_mode = "truncated"
svd_components = 10
svd_variance_threshold = None

brain_mask = datasets.load_mni152_brain_mask(resolution=5).get_fdata()
atlas = np.load(os.path.join(template_dir,"harvard_oxford_atlas_5mm.npy"))

# load original task 
task_ori = [nib.load(
        os.path.join(data_path, 
                     f"subj{subject+1:02d}_task_train.nii.gz")
                     ).get_fdata() for subject in subject_list]


# normalized original task data
aligner = SL_HyperAlign(task_ori,
                        reference=reference, 
                        hyp_mode=hyp_mode_task,
                        stride=stride,
                        radius=radius,
                        brain_mask=brain_mask, 
                        atlas=atlas)

aligner.preprocess_inputs_RHA(normalize_method=normalize_method_task)
task_ori_preprocessed = aligner.preprocessed_data_list

# load task aligned by task (training version) 
if svd_variance_threshold is not None:
    task_output_dir = os.path.join(base_path, 
                                   f'test_task_hyp-{hyp_mode_task}_stride{stride}_radius{radius}_{normalize_method_task}_{svd_mode}svd-{svd_variance_threshold}')
else:
    task_output_dir = os.path.join(base_path, 
                                   f'test_task_hyp-{hyp_mode_task}_stride{stride}_radius{radius}_{normalize_method_task}_{svd_mode}svd-{svd_components}')

task_aligned_by_task = []
for i in subject_list:
    if reference == "common":
        reference_str = reference
    else:
        reference = f'{reference+1:02d}'
    
    file_path = os.path.join(task_output_dir, f'aligned_subj{i+1:02d}_{hyp_mode_task}_refsubj{reference_str}.h5')
    task_aligned_by_task.append(load_h5py_data(file_path))

# load transmat by resting state data
if svd_variance_threshold is not None:
    rs_output_dir = os.path.join(base_path, 
                                 f'test_resting_hyp-{hyp_mode_rest}_stride{stride}_radius{radius}_{normalize_method_rest}_{svd_mode}svd-{svd_variance_threshold}')
else:
    rs_output_dir = os.path.join(base_path,
                                 f'test_resting_hyp-{hyp_mode_rest}_stride{stride}_radius{radius}_{normalize_method_rest}_{svd_mode}svd-{svd_components}')


transmat = []
for i in subject_list:
    if reference == "common":
        reference_str = reference
    else:
        reference = f'{reference+1:02d}'

    file_path = os.path.join(rs_output_dir, f'transmat_subj{i+1:02d}_{hyp_mode_rest}_refsubj{reference_str}.h5')
    with h5py.File(file_path, 'r') as f:
        # print("Keys: %s" % f.keys())
        transmat.append(f['transmat'][:])


#%%
# alignment done by resting state 
task_aligned_by_rest = [task_ori_preprocessed[subj] @ transmat[subj] for subj in range(len(transmat))]

#%%
# calculate correlation between aligned data by rest and task 
for subject in subject_list:
    print(subject)
    corr = calculate_matrix_correlation(task_aligned_by_task[subject], 
                                        task_aligned_by_rest[subject], 
                                        mode="row")
    # print(corr)
    print(np.mean(corr))
    
#%%
for subject in subject_list:
    print(subject)
    corr = calculate_matrix_correlation(task_ori_preprocessed[subject], 
                                        task_aligned_by_rest[subject], 
                                        mode="row")
    # print(corr)
    print(np.mean(corr))