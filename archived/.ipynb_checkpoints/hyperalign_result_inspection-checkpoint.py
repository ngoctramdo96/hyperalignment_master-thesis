#%%
#LOAD DATA AND PACKAGES#
#########################################################

import os 
import nibabel as nib
from hyperalign_searchlight import *
from hyperalign_procrustes import *
from hyperalign_visualization import *
from hyperalign_perfmetrics import *
from hyperalign_result_inspection import *
# Check where warnings are coming from, if from conn_mat, it's ok since the nan or inf values are set to 0 later 
# import warnings
# warnings.filterwarnings("error")

base_path = "D:/nsd_tram/natural-scenes-dataset"
nsd_MNInorm_dir = os.path.join(base_path, "nsddata_timeseries_MNInormalized")

test_dir = os.path.join(base_path, "test")
os.makedirs(test_dir, exist_ok=True)
os.makedirs(os.path.join(test_dir, "task_derived"), exist_ok=True)
os.makedirs(os.path.join(test_dir, "resting_derived"), exist_ok=True)

#####################
##### LOAD DATA #####
#####################

res = 5 
sess = 21
run_resting = 1
run_task = 2
subj_list = [1, 2]
fr = 20
to = 35

resting_list = []
for subj in subj_list:
    resting_list.append(nib.load(
            os.path.join(nsd_MNInorm_dir, f"subj{subj:02d}_timeseries_session{sess:02d}_run{run_resting:02d}-MNI{res}mm-masked.nii.gz")
        ).slicer[fr:to, fr:to, fr:to, :])

task_list = []
for subj in subj_list:
    task_list.append(nib.load(
            os.path.join(nsd_MNInorm_dir, f"subj{subj:02d}_timeseries_session{sess:02d}_run{run_task:02d}-MNI{res}mm-masked.nii.gz")
        ).slicer[fr:to, fr:to, fr:to, :])
    
normalize_method = "zscore"
correction_method = "zscorecorrection"

n_subjects = len(subj_list)

with h5py.File(os.path.join(test_dir, "resting_derived", f"transmat_subj{subj}_CHA_{normalize_method}_commonmodel_{correction_method}.h5"), 'r') as f:
    resting_derived_transmat = {subj: f['matrix'][()] for subj in range(n_subjects)}

with h5py.File(os.path.join(test_dir, "task_derived", f"transmat_subj{subj}_RHA_{normalize_method}_commonmodel_{correction_method}.h5"), 'r') as f:
    task_derived_transmat = {subj: f['matrix'][()] for subj in range(n_subjects)}

# load count matrix 
with h5py.File(os.path.join(test_dir, "resting_derived", f"transmat_subj{subj}_CHA_{normalize_method}_commonmodel_{correction_method}.h5"), 'r') as f:
    resting_derived_countmat = {subj: f['count'][()] for subj in range(n_subjects)}

with h5py.File(os.path.join(test_dir, "task_derived", f"transmat_subj{subj}_RHA_{normalize_method}_commonmodel_{correction_method}.h5"), 'r') as f:
    task_derived_countmat = {subj: f['count'][()] for subj in range(n_subjects)}


#%%
# INSPECT RHA ON TASK DATA

#original image_shape:
image_shape = (41, 48, 39)

normalized_task = [] #zscore
for img in task_list:
    data_mat = create_data_matrix(img)
    data_mat_normalized = zscore(data_mat, axis=0)
    normalized_task.append(data_mat_normalized)
    
aligned_task = []
for i, img in enumerate(task_list):
    img_aligned = normalized_task[i] @ task_derived_transmat[i]
    aligned_task.append(img_aligned)

common_model_task = np.mean(aligned_task, axis=0)

plot_aligned_signals(normalized_task, aligned_task, image_shape=task_list[0].shape, input_type="timexvoxel")
plot_aligned_matrices(normalized_task, aligned_task, input_type="timexvoxel")

#%%
# INSPECT CHA ON TASK RESTING DATA
normalized_resting = [] #zscore
for img in resting_list:
    data_mat = create_data_matrix(img)
    data_conn_mat = create_conn_mat(data_mat)
    data_conn_mat_normalized = zscore(data_conn_mat, axis=0)
    normalized_resting.append(data_conn_mat_normalized)
    
aligned_resting = []
for i, img in enumerate(resting_list):
    img_aligned = normalized_resting[i] @ resting_derived_transmat[i]
    aligned_resting.append(img_aligned)

common_model_resting = np.mean(aligned_resting, axis=0)

plot_aligned_signals(normalized_resting, aligned_resting, common_model=common_model_resting, input_type="voxelxvoxel")
plot_aligned_matrices(normalized_resting, aligned_resting, common_model=common_model_resting, input_type="voxelxvoxel")

#%%

#%%
# COMPARE RESULTS BETWEEN METHODS

normalized_data = []
for img in [img0, img1]:
    data_mat = create_data_matrix(img)
    data_mat_normalized = euclidean_normalize(data_mat)
    normalized_data.append(data_mat_normalized)

aligned_data = []
for i, img in enumerate([img0, img1]):
    img_aligned = normalized_data[i] @ results['transformation_matrices'][i]
    aligned_data.append(img_aligned)
    
common_model = np.mean(aligned_data, axis=0)
    
plot_aligned_signals(normalized_data, aligned_data, common_model=common_model, input_type="voxelxvoxel")
plot_aligned_matrices(normalized_data, aligned_data, common_model=common_model, input_type="voxelxvoxel")

# plot initial and final local ISC
# plt.figure(figsize=(10, 5))
# plt.plot(results['initial_local_isc'], label="initial")
# plt.plot(results['final_local_isc'], label="final")
# plt.title("Local ISC")
# plt.legend()
# plt.show()

# # plot initial and final local disparity
# plt.figure(figsize=(10, 5))
# plt.plot(results['initial_local_disparity'], label="initial")
# plt.plot(results['final_local_disparity'], label="final")
# plt.title("Local Disparity")
# plt.legend()
# plt.show()

# print('Initial mean of all local disparity: ', np.mean(results['initial_local_disparity']))
# print('Final mean of all local disparity: ', np.mean(results['final_local_disparity']))

# print('Initial mean of all local ISC: ', np.mean(results['initial_local_isc']))
# print('Final mean of all local ISC: ', np.mean(results['final_local_isc']))

# whole brain ISC and disparity

disparity_matrix_before = calculate_disparity_matrix(normalized_data)
disparity_matrix_after = calculate_disparity_matrix(aligned_data)
isc_matrix_before = calculate_isc_matrix(normalized_data)
isc_matrix_after = calculate_isc_matrix(aligned_data)

print("Disparity before: ", disparity_matrix_before[0, 1])
print("Disparity after: ", disparity_matrix_after[0, 1])
print("ISC before: ", isc_matrix_before[0, 1])
print("ISC after: ", isc_matrix_after[0, 1])

plot_disparity_matrices(disparity_matrix_before, disparity_matrix_after)
plot_isc_matrices(isc_matrix_before, isc_matrix_after)

