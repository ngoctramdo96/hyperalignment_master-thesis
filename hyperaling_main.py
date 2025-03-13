#%%
import os 
import nibabel as nib
from hyperalign_searchlight import *
from hyperalign_procrustes import *
from hyperalign_visualization import *
from hyperalign_perfmetrics import *
# Check where warnings are coming from, if from conn_mat, it's ok since the nan or inf values are set to 0 later 
# import warnings
# warnings.filterwarnings("error")


#%%
##### PATH AND SETUP #####
#########################

base_path = "D:/nsd_tram/natural-scenes-dataset"
nds_MNInorm_dir = os.path.join(base_path, "nsddata_timeseries_MNInormalized")

output_dir = os.path.join(base_path, "output")
os.makedirs(output_dir, exist_ok=True)

#%%
##### LOAD DATA #####
#####################

res = 5 
sess = 21
run = 1
subj0 = 1
subj1 = 2 

img0 = nib.load(
        os.path.join(nds_MNInorm_dir, f"subj{subj0:02d}_timeseries_session{sess:02d}_run{run:02d}-MNI{res}mm-masked.nii.gz")
    )

img1 = nib.load(
        os.path.join(nds_MNInorm_dir, f"subj{subj1:02d}_timeseries_session{sess:02d}_run{run:02d}-MNI{res}mm-masked.nii.gz")
    )

#%%
##### HYPERALIGNMENT 2 SUBJECTS #####
#################################################################

# fr = 15
# to = 25
# img0 = img0.slicer[fr:to, fr:to, fr:to, :]
# img1 = img1.slicer[fr:to, fr:to, fr:to, :]

results = searchlight_hyperalign(
    [img0, img1],
    image_shape=img0.shape, 
    radius=2,
    stride=3,
    hyp_method="CHA",
    iterations=3,
    normalize_method="euclidean",
    ref_subject=None, # common model
    output_dir=output_dir
)
#%%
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

#%%

#test for applying resting-transmat to task data#
######################################################

import os 
import nibabel as nib
from hyperalign_searchlight import *
from hyperalign_procrustes import *
from hyperalign_visualization import *
from hyperalign_perfmetrics import *
# Check where warnings are coming from, if from conn_mat, it's ok since the nan or inf values are set to 0 later 
# import warnings
# warnings.filterwarnings("error")

base_path = "D:/nsd_tram/natural-scenes-dataset"
nds_MNInorm_dir = os.path.join(base_path, "nsddata_timeseries_MNInormalized")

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
subj0 = 1
subj1 = 2 

fr = 20
to = 25


resting0 = nib.load(
        os.path.join(nds_MNInorm_dir, f"subj{subj0:02d}_timeseries_session{sess:02d}_run{run_resting:02d}-MNI{res}mm-masked.nii.gz")
    ).slicer[fr:to, fr:to, fr:to, :]

resting1= nib.load(
        os.path.join(nds_MNInorm_dir, f"subj{subj1:02d}_timeseries_session{sess:02d}_run{run_resting:02d}-MNI{res}mm-masked.nii.gz")
    ).slicer[fr:to, fr:to, fr:to, :]

task0 = nib.load(
        os.path.join(nds_MNInorm_dir, f"subj{subj0:02d}_timeseries_session{sess:02d}_run{run_task:02d}-MNI{res}mm-masked.nii.gz")
    ).slicer[fr:to, fr:to, fr:to, :]

task1= nib.load(
        os.path.join(nds_MNInorm_dir, f"subj{subj1:02d}_timeseries_session{sess:02d}_run{run_task:02d}-MNI{res}mm-masked.nii.gz")
    ).slicer[fr:to, fr:to, fr:to, :]


#########################
##### HYPERALIGNMENT #####
#########################

# hyperalign task data using task-derived transmat
task_derived_results = searchlight_hyperalign(
    [task0, task1],
    image_shape=task0.shape, 
    radius=2,
    stride=3,
    hyp_method="RHA",
    iterations=3,
    normalize_method="euclidean",
    ref_subject=None, # common model
    output_dir=os.path.join(test_dir, "task_derived")
)

# hyperalign task data using resting-derived transmat
resting_derived_results = searchlight_hyperalign(
    [resting0, resting1],
    image_shape=resting0.shape, 
    radius=2,
    stride=3,
    hyp_method="CHA",
    iterations=3,
    normalize_method="euclidean",
    ref_subject=None, # common model
    output_dir=os.path.join(test_dir, "resting_derived")
)

#%%
# CHECK RESULTS
import os 
import nibabel as nib
from hyperalign_searchlight import *
from hyperalign_procrustes import *
from hyperalign_visualization import *
from hyperalign_perfmetrics import *
import h5py
base_path = "D:/nsd_tram/natural-scenes-dataset"
nds_MNInorm_dir = os.path.join(base_path, "nsddata_timeseries_MNInormalized")

test_dir = os.path.join(base_path, "test")
n_subjects = 2

res = 5 
sess = 21
run_resting = 1
run_task = 2
subj0 = 1
subj1 = 2 

fr = 20
to = 25

resting0 = nib.load(
        os.path.join(nds_MNInorm_dir, f"subj{subj0:02d}_timeseries_session{sess:02d}_run{run_resting:02d}-MNI{res}mm-masked.nii.gz")
    ).slicer[fr:to, fr:to, fr:to, :]

resting1= nib.load(
        os.path.join(nds_MNInorm_dir, f"subj{subj1:02d}_timeseries_session{sess:02d}_run{run_resting:02d}-MNI{res}mm-masked.nii.gz")
    ).slicer[fr:to, fr:to, fr:to, :]

task0 = nib.load(
        os.path.join(nds_MNInorm_dir, f"subj{subj0:02d}_timeseries_session{sess:02d}_run{run_task:02d}-MNI{res}mm-masked.nii.gz")
    ).slicer[fr:to, fr:to, fr:to, :]

task1= nib.load(
        os.path.join(nds_MNInorm_dir, f"subj{subj1:02d}_timeseries_session{sess:02d}_run{run_task:02d}-MNI{res}mm-masked.nii.gz")
    ).slicer[fr:to, fr:to, fr:to, :]

resting_derived_path = os.path.join(test_dir, "resting_derived", "trans_matrices_CHA_euclidean_commonmodel.h5")
with h5py.File(resting_derived_path, 'r') as f:
    resting_derived_transmat = {subj: f[f'{subj}/matrix'][()] for subj in range(n_subjects)}

task_derived_path = os.path.join(test_dir, "task_derived", "trans_matrices_RHA_euclidean_commonmodel.h5")
with h5py.File(task_derived_path, 'r') as f:
    task_derived_transmat = {subj: f[f'{subj}/matrix'][()] for subj in range(n_subjects)}

#%%

#normalize data
# normalized_data_resting = []
normalized_data_task = []

# for i, img in enumerate([resting0, resting1]):
#     data_mat = create_data_matrix(img)
#     corr_mat = create_conn_mat(data_mat)
#     corr_mat_normalized = euclidean_normalize(corr_mat)
#     normalized_data_resting.append(corr_mat_normalized)
    
for i, img in enumerate([task0, task1]):
    data_mat = create_data_matrix(img)
    data_mat_normalized = euclidean_normalize(data_mat)
    normalized_data_task.append(data_mat_normalized)

# aligned data - comparison

# derive target = mean of aligned data in task-derived
aligned_data_task_derived_all = []
for i, img in enumerate([task0, task1]):
    aligned = img.get_fdata() @ task_derived_transmat[i]
    aligned_data_task_derived_all.append(aligned)
    
target =  np.mean(aligned_data_task_derived_all, axis=0) # common model in task-derived

# take sub0 as example 
source_subj_data = normalized_data_task[0]
source_subj_num = 0

aligned_data_task_derived = source_subj_data @ task_derived_transmat[source_subj_num]
aligned_data_resting_derived = source_subj_data @ resting_derived_transmat[source_subj_num]

plot_aligned_signals(normalized_data_task, aligned_data_task_derived, target)
plot_aligned_matrices(normalized_data_task, aligned_data_resting_derived, target)























