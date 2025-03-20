#TEST FOR APPLYING RESTING-DERIVED TRANSMAT TO TASK DATA#
#########################################################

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
subj0 = 1
subj1 = 2 

fr = 20
to = 35


resting0 = nib.load(
        os.path.join(nsd_MNInorm_dir, f"subj{subj0:02d}_timeseries_session{sess:02d}_run{run_resting:02d}-MNI{res}mm-masked.nii.gz")
    ).slicer[fr:to, fr:to, fr:to, :]

resting1= nib.load(
        os.path.join(nsd_MNInorm_dir, f"subj{subj1:02d}_timeseries_session{sess:02d}_run{run_resting:02d}-MNI{res}mm-masked.nii.gz")
    ).slicer[fr:to, fr:to, fr:to, :]

task0 = nib.load(
    os.path.join(nsd_MNInorm_dir, f"subj{subj0:02d}_timeseries_session{sess:02d}_run{run_task:02d}-MNI{res}mm-masked.nii.gz")
    ).slicer[fr:to, fr:to, fr:to, :]

task1= nib.load(
        os.path.join(nsd_MNInorm_dir, f"subj{subj1:02d}_timeseries_session{sess:02d}_run{run_task:02d}-MNI{res}mm-masked.nii.gz")
    ).slicer[fr:to, fr:to, fr:to, :]

#%%
# Plot signal from one random voxel for resting0 and task0
# x, y, z = np.random.randint(0, resting0.shape[0]), np.random.randint(0, resting0.shape[1]), np.random.randint(0, resting0.shape[2])

# fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4), sharex=True, sharey=True)

# ax1.plot(resting0.get_fdata()[x,y,z,:], label=f'Voxel ({x},{y},{z})')
# ax1.set_title(f'Resting State Signal - Subject {subj0}')
# ax1.set_xlabel('Time')
# ax1.set_ylabel('Signal')
# ax1.legend()

# ax2.plot(task0.get_fdata()[x,y,z,:], label=f'Voxel ({x},{y},{z})')
# ax2.set_title(f'Task Signal - Subject {subj0}')
# ax2.set_xlabel('Time')
# ax2.set_ylabel('Signal')
# ax2.legend()

# plt.tight_layout()
# plt.show()

#%%
#########################
##### HYPERALIGNMENT #####
#########################

normalize_method = "zscore"


# hyperalign task data using task-derived transmat
task_derived_results = searchlight_hyperalign(
    [task0, task1],
    image_shape=task0.shape, 
    radius=2,
    stride=3,
    hyp_method="RHA",
    iterations=3,
    normalize_method=normalize_method,   
    ref_subject=None, # common model
    output_dir=os.path.join(test_dir, "task_derived"),
    save_mem=True
)

# hyperalign task data using resting-derived transmat
resting_derived_results = searchlight_hyperalign(
    [resting0, resting1],
    image_shape=resting0.shape, 
    radius=2,
    stride=3,
    hyp_method="CHA",
    iterations=3,
    normalize_method=normalize_method,
    ref_subject=None, # common model
    output_dir=os.path.join(test_dir, "resting_derived"),
    correct_transmat="z-score",
    save_mem=True
)

#%%
#################### CHECK RESULTS ####################
#######################################################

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
to = 35

# load fmri data 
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

# load transmat
# with h5py.File(os.path.join(test_dir, "resting_derived", "trans_matrices_CHA_euclidean_commonmodel_z-scoretransmat.h5"), 'r') as f:
#     resting_derived_transmat = {subj: f[f'{subj}/matrix'][()] for subj in range(n_subjects)}

# with h5py.File(os.path.join(test_dir, "task_derived", "trans_matrices_RHA_euclidean_commonmodel_z-scoretransmat.h5"), 'r') as f:
#     task_derived_transmat = {subj: f[f'{subj}/matrix'][()] for subj in range(n_subjects)}

# # load count matrix 
# with h5py.File(os.path.join(test_dir, "resting_derived", "trans_matrices_CHA_euclidean_commonmodel_z-scoretransmat.h5"), 'r') as f:
#     resting_derived_countmat = {subj: f[f'{subj}/count'][()] for subj in range(n_subjects)}

# with h5py.File(os.path.join(test_dir, "task_derived", "trans_matrices_RHA_euclidean_commonmodel_z-scoretransmat.h5"), 'r') as f:
#     task_derived_countmat = {subj: f[f'{subj}/count'][()] for subj in range(n_subjects)}

with h5py.File(os.path.join(test_dir, "resting_derived", "trans_matrices_CHA_euclidean_commonmodel_z-scoretransmat.h5"), 'r') as f:
    resting_derived_transmat = {subj: f[f'{subj}/matrix'][()] for subj in range(n_subjects)}

with h5py.File(os.path.join(test_dir, "task_derived", "trans_matrices_RHA_euclidean_commonmodel_z-scoretransmat.h5"), 'r') as f:
    task_derived_transmat = {subj: f[f'{subj}/matrix'][()] for subj in range(n_subjects)}

# load count matrix 
with h5py.File(os.path.join(test_dir, "resting_derived", "trans_matrices_CHA_euclidean_commonmodel_z-scoretransmat.h5"), 'r') as f:
    resting_derived_countmat = {subj: f[f'{subj}/count'][()] for subj in range(n_subjects)}

with h5py.File(os.path.join(test_dir, "task_derived", "trans_matrices_RHA_euclidean_commonmodel_z-scoretransmat.h5"), 'r') as f:
    task_derived_countmat = {subj: f[f'{subj}/count'][()] for subj in range(n_subjects)}

#%%

#################### COMPARISON #######################
#######################################################

# normalize original task data
normalized_data_task = []
for i, img in enumerate([task0, task1]):
    data_mat = create_data_matrix(img)
    data_mat_normalized = euclidean_normalize(data_mat)
    normalized_data_task.append(data_mat_normalized)


# derive target = mean of aligned data in task-derived
aligned_data_task_derived_all = []
for i, img in enumerate([task0, task1]):
    aligned = normalized_data_task[i] @ task_derived_transmat[i]
    aligned_data_task_derived_all.append(aligned)
    
common_model_task_derived =  np.mean(aligned_data_task_derived_all, axis=0)
aligned_data_task_derived_all = None # remove to save memory

# take sub0 as example 
source_subj_data = normalized_data_task[0]
source_subj_num = 0

aligned_data_task_derived = source_subj_data @ task_derived_transmat[source_subj_num]
aligned_data_resting_derived = source_subj_data @ resting_derived_transmat[source_subj_num]

 #%%
# PLOT COMMON MODEL AGAINST 2 TRANSFORMED DATA#
###############################################
n_voxels = 5
voxel_indices = np.random.choice(source_subj_data.shape[1], n_voxels, replace=False)

# Create figure with subplots side by side
fig, axes = plt.subplots(n_voxels, 2, figsize=(20, 6*n_voxels))

time = np.arange(source_subj_data.shape[0])

for i, voxel_idx in enumerate(voxel_indices):
    # Plot task-derived alignment
    axes[i,0].plot(time, source_subj_data[:, voxel_idx], label=f'Source Data', alpha=0.7)
    axes[i,0].plot(time, aligned_data_task_derived[:, voxel_idx], label=f'Task-derived Aligned', alpha=0.7)
    axes[i,0].plot(time, common_model_task_derived[:, voxel_idx], label=f'Common Model', alpha=0.7)
    axes[i,0].set_xlabel('Time')
    axes[i,0].set_ylabel('Signal')
    axes[i,0].set_title(f'Task-derived Alignment - Voxel {voxel_idx}')
    axes[i,0].legend()

    # Plot resting-derived alignment
    axes[i,1].plot(time, source_subj_data[:, voxel_idx], label=f'Source Data', alpha=0.7)
    axes[i,1].plot(time, aligned_data_resting_derived[:, voxel_idx], label=f'Rest-derived Aligned', alpha=0.7)
    axes[i,1].plot(time, common_model_task_derived[:, voxel_idx], label=f'Common Model', alpha=0.7)
    axes[i,1].set_xlabel('Time')
    axes[i,1].set_ylabel('Signal')
    axes[i,1].set_title(f'Rest-derived Alignment - Voxel {voxel_idx}')
    axes[i,1].legend()

plt.tight_layout()
plt.show()


#%%
# PLOT ALIGNED SIGNALS#
######################
n_voxels = 5
voxel_indices = np.random.choice(source_subj_data.shape[1], n_voxels, replace=False)

fig, axes = plt.subplots(n_voxels, 1, figsize=(15, 4*n_voxels))
time = np.arange(source_subj_data.shape[0])

for i, voxel_idx in enumerate(voxel_indices):
    voxel_coord = voxel_tracking(voxel_idx, resting0.shape, type="index_to_coord")
    voxel_coord = [(coord + 20) for coord in voxel_coord[0]]
    
    axes[i].plot(time, aligned_data_task_derived[:, voxel_idx], 
                 label='Task-derived Aligned', alpha=0.7)
    axes[i].plot(time, aligned_data_resting_derived[:, voxel_idx], 
                 label='Rest-derived Aligned', alpha=0.7)
    axes[i].set_xlabel('Time')
    axes[i].set_ylabel('Signal')
    axes[i].set_title(f'Aligned Signals Comparison - Voxel {voxel_idx} - Coord {voxel_coord}')
    axes[i].legend()

plt.tight_layout()
plt.show()

#%%
# PLOT TRANSFORMATION MATRICES#
#############################

source_subj_num = 0
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Plot task-derived transformation matrix
im1 = ax1.imshow(task_derived_transmat[source_subj_num], cmap='autumn')
ax1.set_title(f'Task-derived Transformation Matrix\nSubject {source_subj_num}')
ax1.set_xlabel('Voxel')
ax1.set_ylabel('Voxel')
fig.colorbar(im1, ax=ax1)

# Plot rest-derived transformation matrix  
im2 = ax2.imshow(resting_derived_transmat[source_subj_num], cmap='autumn')
ax2.set_title(f'Rest-derived Transformation Matrix\nSubject {source_subj_num}')
ax2.set_xlabel('Voxel')
ax2.set_ylabel('Voxel')
fig.colorbar(im2, ax=ax2)

plt.tight_layout()
plt.show()

#%%
# check if task-derived and resting-derived transmat are the same
# Calculate boolean array of identical elements
identical_elements = task_derived_transmat[source_subj_num] == resting_derived_transmat[source_subj_num]

# Get indices where elements are identical
identical_indices = np.where(identical_elements)


# Plot the identical elements
plt.figure(figsize=(8, 6))
# Only plot first 100x100 elements
plt.imshow(identical_elements[:100, :100])
plt.colorbar()
plt.xlabel('Voxel')
plt.ylabel('Voxel')
plt.tight_layout()
plt.show()

# Check if there are any identical elements
print(f"Number of identical elements: {np.sum(identical_elements)}")
print(f"Number of non-identical elements: {np.sum(~identical_elements)}")

# Get values from both matrices where they are identical
task_identical_values = task_derived_transmat[source_subj_num][identical_elements]
rest_identical_values = resting_derived_transmat[source_subj_num][identical_elements]

# Check if those identical values are 0
print(f"All identical elements are 0: {np.all(task_identical_values == 0)}")
print(f"Number of non-zero identical elements: {np.sum(task_identical_values != 0)}")


#%% 
#PLOT COUNT MATRICES#
####################

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Plot task-derived count matrix
im1 = ax1.imshow(task_derived_countmat[source_subj_num], cmap='viridis')
ax1.set_title('Task-derived Count Matrix\nSubject 1')
ax1.set_xlabel('Voxel')
ax1.set_ylabel('Voxel') 
fig.colorbar(im1, ax=ax1)

# Plot rest-derived count matrix
im2 = ax2.imshow(resting_derived_countmat[source_subj_num], cmap='viridis')
ax2.set_title('Rest-derived Count Matrix\nSubject 1')
ax2.set_xlabel('Voxel')
ax2.set_ylabel('Voxel')
fig.colorbar(im2, ax=ax2)

plt.tight_layout()
plt.show()

print("Task data shape:", task0.shape)
print("Resting data shape:", resting0.shape)