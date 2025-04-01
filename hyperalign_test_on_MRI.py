#TEST FOR RUNNING HYPERALIGNMENT ON MRI DATA #
##############################################

#%%
# IMPORT PACKAGES #
################### 

import os 
import nibabel as nib
from hyperalign_searchlight import *
from hyperalign_procrustes import *
from hyperalign_visualization import *
from hyperalign_perfmetrics import *
from nilearn import datasets
# Check where warnings are coming from, if from conn_mat, it's ok since the nan or inf values are set to 0 later 
# import warnings
# warnings.filterwarnings("error")

#%%
# DEFINE PATHS #
################

base_path = "D:/nsd_tram/natural-scenes-dataset"
nsd_MNInorm_dir = os.path.join(base_path, "nsddata_timeseries_MNInormalized")
nsd_numpy_dir = os.path.join(base_path, "nsddata_timeseries_numpy")

test_dir = os.path.join(base_path, "test")
os.makedirs(test_dir, exist_ok=True)
os.makedirs(os.path.join(test_dir, "task_derived"), exist_ok=True)
os.makedirs(os.path.join(test_dir, "resting_derived"), exist_ok=True)

#%%
# LOAD DATA #
#############

res = 5 
sess = 21
run_resting = 1
run_task = 2
subj0 = 1
subj1 = 2

# define part of the data to load
# fr = 0
# to = 15

# # load resting data
# resting0_nib = nib.load(
#         os.path.join(nsd_MNInorm_dir, f"subj{subj0:02d}_timeseries_session{sess:02d}_run{run_resting:02d}-MNI{res}mm-masked.nii.gz")
#     ).slicer[fr:to, fr:to, fr:to, :]

# resting1_nib = nib.load(
#         os.path.join(nsd_MNInorm_dir, f"subj{subj1:02d}_timeseries_session{sess:02d}_run{run_resting:02d}-MNI{res}mm-masked.nii.gz")
#     ).slicer[fr:to, fr:to, fr:to, :]

# # load task data
# task0_nib = nib.load(
#     os.path.join(nsd_MNInorm_dir, f"subj{subj0:02d}_timeseries_session{sess:02d}_run{run_task:02d}-MNI{res}mm-masked.nii.gz")
#     ).slicer[fr:to, fr:to, fr:to, :]

# load resting data in numpy format
resting0 = np.load(
        os.path.join(nsd_numpy_dir, f"subj{subj0:02d}_timeseries_session{sess:02d}_run{run_resting:02d}_MNI{res}mm_masked.npy")
    )#[fr:to, fr:to, fr:to, :]

resting1 = np.load(
        os.path.join(nsd_numpy_dir, f"subj{subj1:02d}_timeseries_session{sess:02d}_run{run_resting:02d}_MNI{res}mm_masked.npy")
    )#[fr:to, fr:to, fr:to, :]

# load task data in numpy format
task0 = np.load(
    os.path.join(nsd_numpy_dir, f"subj{subj0:02d}_timeseries_session{sess:02d}_run{run_task:02d}_MNI{res}mm_masked.npy")
    )#[fr:to, fr:to, fr:to, :]

task1 = np.load(
        os.path.join(nsd_numpy_dir, f"subj{subj1:02d}_timeseries_session{sess:02d}_run{run_task:02d}_MNI{res}mm_masked.npy")
    )#[fr:to, fr:to, fr:to, :]

#%%
# from math import prod
# proportion_zeros_resting0 = np.sum(resting0.get_fdata() == 0) / prod(resting0.shape)
# proportion_zeros_resting1 = np.sum(resting1.get_fdata() == 0) / prod(resting1.shape)
# proportion_zeros_task0 = np.sum(task0.get_fdata() == 0) / prod(task0.shape)
# proportion_zeros_task1 = np.sum(task1.get_fdata() == 0) / prod(task1.shape)

# print(f'Proportion of zeros in resting0: {proportion_zeros_resting0:.4f}')
# print(f'Proportion of zeros in resting1: {proportion_zeros_resting1:.4f}')
# print(f'Proportion of zeros in task0: {proportion_zeros_task0:.4f}')
# print(f'Proportion of zeros in task1: {proportion_zeros_task1:.4f}')


#%%
# PLOT SIGNAL FROM ONE RANDOM VOXEL FOR RESTING0 AND TASK0 #
############################################################

x, y, z = np.random.randint(0, resting0.shape[0]), np.random.randint(0, resting0.shape[1]), np.random.randint(0, resting0.shape[2])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4), sharex=True, sharey=True)

# ax1.plot(resting0.get_fdata()[x,y,z,:], label=f'Voxel ({x},{y},{z})')
ax1.plot(resting0[x,y,z,:], label=f'Voxel ({x},{y},{z})')
ax1.set_title(f'Resting State Signal - Subject {subj0}')
ax1.set_xlabel('Time')
ax1.set_ylabel('Signal')
ax1.legend()

# ax2.plot(task0.get_fdata()[x,y,z,:], label=f'Voxel ({x},{y},{z})')
ax2.plot(task0[x,y,z,:], label=f'Voxel ({x},{y},{z})')
ax2.set_title(f'Task Signal - Subject {subj0}')
ax2.set_xlabel('Time')
ax2.set_ylabel('Signal')
ax2.legend()

plt.tight_layout()
plt.show()

#%%

normalize_method = "zscore"
correct_transmat ="zscore"

ref_subject = 0
mni_5mm_template = datasets.load_mni152_brain_mask(resolution=res).get_fdata()#[fr:to, fr:to, fr:to]
stride = 100
radius = 5

#%%
# HYPERALIGNMENT #
##################


# hyperalign task data using task-derived transmat
searchlight_hyperalign(
    [task0, task1],
    radius=radius,
    stride=stride,
    hyp_method="RHA",
    normalize_method=normalize_method,   
    ref_subject=ref_subject,
    output_dir=os.path.join(test_dir, "task_derived"),
    correct_transmat=correct_transmat,
    rem_nonbrain=True,
    brain_mask=mni_5mm_template
)

# hyperalign task data using resting-derived transmat
searchlight_hyperalign(
    [resting0, resting1],
    radius=radius,
    stride=stride,
    hyp_method="CHA",
    normalize_method=normalize_method,
    ref_subject=ref_subject,
    output_dir=os.path.join(test_dir, "resting_derived"),
    correct_transmat=correct_transmat,    
    rem_nonbrain=True,
    brain_mask=mni_5mm_template
)

#%%
#################### CHECK RESULTS ####################
#######################################################

n_subjects = 2
subj_list = [1]
ref_subject

resting_derived_transmat = {}
task_derived_transmat = {}

# resting_derived_countmat = {}
# task_derived_countmat = {}

# Load transformation matrices and count matrices
for subj in subj_list:
    # Load resting-derived transformation matrix
    resting_transmat_path = os.path.join(test_dir, "resting_derived", f"transmat_subj{subj+1:02d}_CHA_refsubj{ref_subject+1:02d}.h5")
    with h5py.File(resting_transmat_path, 'r') as f:
        resting_derived_transmat[subj] = f['matrix'][()]

    # Load task-derived transformation matrix
    task_transmat_path = os.path.join(test_dir, "task_derived", f"transmat_subj{subj+1:02d}_RHA_refsubj{ref_subject+1:02d}.h5")
    with h5py.File(task_transmat_path, 'r') as f:
        task_derived_transmat[subj] = f['matrix'][()]

    # # Load resting-derived count matrix
    # with h5py.File(resting_transmat_path, 'r') as f:
    #     resting_derived_countmat[subj] = f['count'][()]

    # # Load task-derived count matrix
    # with h5py.File(task_transmat_path, 'r') as f:
    #     task_derived_countmat[subj] = f['count'][()]

#%%

# COMPARISON BETWEEN TASK-DERIVED AND RESTING-DERIVED TRANSFORMATION MATRICES #
###############################################################################

normalized_data_task, _, common_model_task_derived = hyperalign_whole_brain([task0, task1], 
                                                                         task_derived_transmat, 
                                                                         brain_mask=mni_5mm_template)


# test subject 1 
source_subj_num = 1 
source_subj_data = normalized_data_task[1]

aligned_data_task_derived = hyperalign_whole_brain(source_subj_data, task_derived_transmat[source_subj_num], brain_mask=mni_5mm_template)
aligned_data_resting_derived = hyperalign_whole_brain(source_subj_data, resting_derived_transmat[source_subj_num], brain_mask=mni_5mm_template)

# # normalize original task data
# normalized_data_task = []
# for i, img in enumerate([task0, task1]):
#     data_mat = create_data_matrix(img, brain_mask=mni_5mm_template)
#     data_mat_normalized = euclidean_normalize(data_mat)
#     normalized_data_task.append(data_mat_normalized)


# # derive target (common model) = mean of aligned data in task-derived
# aligned_data_task_derived_all = []
# for i, img in enumerate([task0, task1]):
#     aligned = normalized_data_task[i] @ task_derived_transmat[i]
#     aligned_data_task_derived_all.append(aligned)
    
# common_model_task_derived =  np.mean(aligned_data_task_derived, axis=0)
# aligned_data_task_derived = None # remove to save memory

# # apply transformation matrices to one subject's data
# source_subj_data = normalized_data_task[1]
# source_subj_num = 1

# # apply task-derived transformation matrix  
# aligned_data_task_derived = source_subj_data @ task_derived_transmat[source_subj_num] 

# # apply resting-derived transformation matrix
# aligned_data_resting_derived = source_subj_data @ resting_derived_transmat[source_subj_num]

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
    # axes[i,0].plot(time, source_subj_data[:, voxel_idx], label=f'Source Data', alpha=0.7, color='blue')
    axes[i,0].plot(time, aligned_data_task_derived[:, voxel_idx], label=f'Task-derived Aligned', alpha=0.7, color='orange')
    # axes[i,0].plot(time, common_model_task_derived[:, voxel_idx], label=f'Common Model', alpha=0.7, color='green')
    axes[i,0].set_xlabel('Time')
    axes[i,0].set_ylabel('Signal')
    axes[i,0].set_title(f'Task-derived Alignment - Voxel {voxel_idx}')
    axes[i,0].legend()

    # Plot resting-derived alignment
    # axes[i,1].plot(time, source_subj_data[:, voxel_idx], label=f'Source Data', alpha=0.7, color='blue')
    axes[i,1].plot(time, aligned_data_resting_derived[:, voxel_idx], label=f'Rest-derived Aligned', alpha=0.7, color='red')
    # axes[i,1].plot(time, common_model_task_derived[:, voxel_idx], label=f'Common Model', alpha=0.7, color='green')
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
    voxel_coord = voxel_tracking(voxel_idx, resting0.shape, conversion_type="index_to_coord")
    print(voxel_coord)
    voxel_coord = [(coord + fr) for coord in voxel_coord]
    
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

source_subj_num = 1
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Determine the vmin and vmax for consistent color scaling
vmin = min(np.min(task_derived_transmat[source_subj_num]), np.min(resting_derived_transmat[source_subj_num]))
vmax = max(np.max(task_derived_transmat[source_subj_num]), np.max(resting_derived_transmat[source_subj_num]))

# Plot task-derived transformation matrix
im1 = ax1.imshow(task_derived_transmat[source_subj_num], cmap='autumn', vmin=vmin, vmax=vmax)
ax1.set_title(f'Task-derived Transformation Matrix\nSubject {source_subj_num}')
ax1.set_xlabel('Voxel')
ax1.set_ylabel('Voxel')
fig.colorbar(im1, ax=ax1)

# Plot rest-derived transformation matrix  
im2 = ax2.imshow(resting_derived_transmat[source_subj_num], cmap='autumn', vmin=vmin, vmax=vmax)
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
print("Identical indices: ", identical_indices)

# Plot the identical elements
# plt.figure(figsize=(8, 6))

# # Only plot first 100x100 elements
# plt.imshow(identical_elements)
# plt.colorbar()
# plt.xlabel('Voxel')
# plt.ylabel('Voxel')
# plt.tight_layout()
# plt.show()

# Check if there are any identical elements
print(f"Number of identical elements: {np.sum(identical_elements)}")
print(f"Number of non-identical elements: {np.sum(~identical_elements)}")

# Get values from both matrices where they are identical
task_identical_values = task_derived_transmat[source_subj_num][identical_elements]
rest_identical_values = resting_derived_transmat[source_subj_num][identical_elements]

# Check if those identical values are 0
print(f"All identical elements are 0: {np.all(task_identical_values == 0)}")
print(f"Number of non-zero identical elements: {np.sum(task_identical_values != 0)}")

# Calculate the Frobenius distance as disparity between task_derived_transmat and resting_derived_transmat for each subject
for subj in task_derived_transmat.keys():
    disparity = np.linalg.norm(task_derived_transmat[subj] - resting_derived_transmat[subj], 'fro')

    # Print the Frobenius distance for the subject
    print(f"Frobenius distance (disparity) for Subject {subj}: {disparity}")

# Calculate correlation between task-derived and resting-derived transformation matrices for each subject
for subj in task_derived_transmat.keys():
    correlation = np.corrcoef(task_derived_transmat[subj].flatten(), resting_derived_transmat[subj].flatten())[0, 1]
    
    # Print the correlation for the subject
    print(f"Correlation between task and resting transformation matrices for Subject {subj}: {correlation}")

#%%
# Calculate correlation between aligned task-derived and resting-derived data for each subject
for subj in subj_list:
    aligned_task_data = normalized_data_task[subj] @ task_derived_transmat[subj]
    aligned_rest_data = normalized_data_task[subj] @ resting_derived_transmat[subj]
    
    correlations_row = []
    correlations_col = []
    
    # Calculate row-wise correlations
    for i in range(aligned_task_data.shape[0]):
        task_data_flat = aligned_task_data[i, :].flatten()
        rest_data_flat = aligned_rest_data[i, :].flatten()
        
        correlation = np.corrcoef(task_data_flat, rest_data_flat)[0, 1]
        correlations_row.append(correlation)
    
    # Calculate column-wise correlations
    for i in range(aligned_task_data.shape[1]):
        task_data_flat = aligned_task_data[:, i].flatten()
        rest_data_flat = aligned_rest_data[:, i].flatten()
        
        correlation = np.corrcoef(task_data_flat, rest_data_flat)[0, 1]
        correlations_col.append(correlation)
    
    # Combine both row-wise and column-wise correlations
    correlation = np.mean(correlations_row + correlations_col)
    # Print the correlation for the subject
    print(f"Correlation between aligned task-derived and resting-derived data for Subject {subj}: {correlation}")



#%% 
#PLOT COUNT MATRICES#
####################

# fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# # Plot task-derived count matrix
# im1 = ax1.imshow(task_derived_countmat[source_subj_num], cmap='viridis')
# ax1.set_title('Task-derived Count Matrix\nSubject 1')
# ax1.set_xlabel('Voxel')
# ax1.set_ylabel('Voxel') 
# fig.colorbar(im1, ax=ax1)

# # Plot rest-derived count matrix
# im2 = ax2.imshow(resting_derived_countmat[source_subj_num], cmap='viridis')
# ax2.set_title('Rest-derived Count Matrix\nSubject 1')
# ax2.set_xlabel('Voxel')
# ax2.set_ylabel('Voxel')
# fig.colorbar(im2, ax=ax2)

# plt.tight_layout()
# plt.show()

# print("Task data shape:", task0.shape)
# print("Resting data shape:", resting0.shape)

#%%