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

# base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset"
base_path = "C:/Users/Ngoc Tram Do/HESSENBOX/Shakiba_Hyperalignment"
nsd_numpy_dir = base_path
template_dir = os.path.join("C:/Users/Ngoc Tram Do/HESSENBOX/Tram project (Hamidreza Jamalabadi)", "test_atlas")
# nsd_numpy_dir = os.path.join(base_path, "nsddata_timeseries_numpy")

test_dir = os.path.join(base_path, "test_output")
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
fr = 0
to = 20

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

# x, y, z = np.random.randint(0, resting0.shape[0]), np.random.randint(0, resting0.shape[1]), np.random.randint(0, resting0.shape[2])

# fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4), sharex=True, sharey=True)

# # ax1.plot(resting0.get_fdata()[x,y,z,:], label=f'Voxel ({x},{y},{z})')
# ax1.plot(resting0[x,y,z,:], label=f'Voxel ({x},{y},{z})')
# ax1.set_title(f'Resting State Signal - Subject {subj0}')
# ax1.set_xlabel('Time')
# ax1.set_ylabel('Signal')
# ax1.legend()

# # ax2.plot(task0.get_fdata()[x,y,z,:], label=f'Voxel ({x},{y},{z})')
# ax2.plot(task0[x,y,z,:], label=f'Voxel ({x},{y},{z})')
# ax2.set_title(f'Task Signal - Subject {subj0}')
# ax2.set_xlabel('Time')
# ax2.set_ylabel('Signal')
# ax2.legend()

# plt.tight_layout()
# plt.show()

#%%
correct_transmat ="zscore"
ref_subject = 0
mni_5mm_mask = datasets.load_mni152_brain_mask(resolution=res).get_fdata()[fr:to, fr:to, fr:to]
stride = 1
radius = 3
atlas = np.load(os.path.join(template_dir,"harvard_oxford_atlas_5mm.npy"))[fr:to, fr:to, fr:to]

#%%
# HYPERALIGNMENT #
##################

# hyperalign task data using task-derived transmat
# searchlight_hyperalign(
#     [task0, task1],
#     radius=radius,
#     stride=stride,
#     hyp_method="CHA",
#     ref_subject=ref_subject,
#     output_dir=os.path.join(test_dir, "task_derived"),
#     correct_transmat=correct_transmat,
#     brain_mask=mni_5mm_mask
# )

# hyperalign task data using resting-derived transmat
searchlight_hyperalign(
    [resting0, resting1],
    radius=radius,
    stride=stride,
    hyp_method="CHA",
    ref_subject=ref_subject,
    output_dir=os.path.join(test_dir, "resting_derived"),
    correct_transmat=correct_transmat,    
    brain_mask=mni_5mm_mask, 
    CHA_targets_creation=True, 
    atlas=atlas
)

#%%
#################### CHECK RESULTS ####################
#######################################################

n_subjects = 2
subj_list = [0, 1]

# resting_derived_countmat = {}
# task_derived_countmat = {}

# Load transformation matrices and count matrices
resting_CHA_transmat = []
# task_CHA_transmat = []
# Load transformation matrices


for subj in subj_list:
    if ref_subject is not None:
        refsubj_str = ref_subject+1
        refsubj_str = f"{refsubj_str:02d}"
    else:
        refsubj_str = "common"
    # Load resting-derived transformation matrix
    resting_transmat_path = os.path.join(test_dir, "resting_derived", f"transmat_subj{subj+1:02d}_CHA_refsubj{refsubj_str}.h5")
    with h5py.File(resting_transmat_path, 'r') as f:
        resting_CHA_transmat.append(f['transmat'][()])
    
    # Load task-derived transformation matrix
    # task_transmat_path = os.path.join(test_dir, "task_derived", f"transmat_subj{subj+1:02d}_CHA_refsubj{refsubj_str}.h5")
    # with h5py.File(task_transmat_path, 'r') as f:
    #     task_CHA_transmat.append(f['transmat'][()])


#%%
## check results within each method
# normalized_data_task, aligned_data_task, common_model_task = hyperalign_whole_brain([task0, task1], 
#                                                                          task_CHA_transmat, 
#                                                                          brain_mask=mni_5mm_mask,
#                                                                          hyp_method = "CHA")

normalized_data_rest, aligned_data_rest, common_model_rest = hyperalign_whole_brain([resting0, resting1], 
                                                                         resting_CHA_transmat, 
                                                                         brain_mask=mni_5mm_mask,
                                                                         hyp_method = "CHA", 
                                                                         atlas=atlas)

#%%

# corr_feature_task_bef = []
# corr_feature_task_aft = []

# for i in np.arange(normalized_data_task[0].shape[1]):
#     corr_feature_task_bef.append(np.corrcoef(normalized_data_task[0][:, i], normalized_data_task[1][:, i])[0, 1])
#     corr_feature_task_aft.append(np.corrcoef(aligned_data_task[0][:, i], aligned_data_task[1][:, i])[0, 1])

# corr_tp_task_bef = []
# corr_tp_task_aft = []

# for i in np.arange(normalized_data_task[0].shape[0]):
#     corr_tp_task_bef.append(np.corrcoef(normalized_data_task[0][i, :], normalized_data_task[1][i, :])[0, 1])
#     corr_tp_task_aft.append(np.corrcoef(aligned_data_task[0][i, : ], aligned_data_task[1][i, : ])[0, 1])

# plt.plot(corr_feature_task_bef, label = "Task Before")
# plt.plot(corr_feature_task_aft, label = "Task After")
# plt.legend()
# plt.show()

# plt.plot(corr_tp_task_bef, label = "Task Before")
# plt.plot(corr_tp_task_aft, label = "Task After")
# plt.legend()
# plt.show()

# mean_corr_feature_task_bef = np.nanmean(corr_feature_task_bef)
# mean_corr_feature_task_aft = np.nanmean(corr_feature_task_aft)
# mean_corr_tp_task_bef = np.nanmean(corr_tp_task_bef)
# mean_corr_tp_task_aft = np.nanmean(corr_tp_task_aft)

# print("Mean feature correlation between task data before alignment: ", mean_corr_feature_task_bef)
# print("Mean feature correlation between task data after alignment: ", mean_corr_feature_task_aft)
# print("Mean timepoint correlation between task data before alignment: ", mean_corr_tp_task_bef)
# print("Mean timepoint correlation between task data after alignment: ", mean_corr_tp_task_aft)


#%%
# Resting data correlation
corr_feature_rest_bef = []
corr_feature_rest_aft = []
# 
for i in np.arange(normalized_data_rest[0].shape[1]):
    corr_feature_rest_bef.append(np.corrcoef(normalized_data_rest[0][:, i], normalized_data_rest[1][:, i])[0, 1])
    corr_feature_rest_aft.append(np.corrcoef(aligned_data_rest[0][:, i], aligned_data_rest[1][:, i])[0, 1])

corr_tp_rest_bef = []
corr_tp_rest_aft = []

for i in np.arange(normalized_data_rest[0].shape[0]):
    corr_tp_rest_bef.append(np.corrcoef(normalized_data_rest[0][i, :], normalized_data_rest[1][i, :])[0, 1])
    corr_tp_rest_aft.append(np.corrcoef(aligned_data_rest[0][i, : ], aligned_data_rest[1][i, : ])[0, 1])

plt.plot(corr_feature_rest_bef, label = "Resting Before")
plt.plot(corr_feature_rest_aft, label = "Resting After")
plt.legend()
plt.show()

plt.plot(corr_tp_rest_bef, label = "Resting Before")
plt.plot(corr_tp_rest_aft, label = "Resting After")
plt.legend()
plt.show()

#%% 
mean_corr_feature_rest_bef = cal_isc(normalized_data_rest, isc_type="feature")[0,1]
mean_corr_feature_rest_aft = cal_isc(aligned_data_rest, isc_type="feature")[0,1]
mean_corr_tp_rest_bef = cal_isc(normalized_data_rest, isc_type="timepoint")[0,1]
mean_corr_tp_rest_aft = cal_isc(aligned_data_rest, isc_type="timepoint")[0,1]


print("Mean feature correlation between resting data before alignment: ", mean_corr_feature_rest_bef)
print("Mean feature correlation between resting data after alignment: ", mean_corr_feature_rest_aft)
print("Mean timepoint correlation between resting data before alignment: ", mean_corr_tp_rest_bef)
print("Mean timepoint correlation between resting data after alignment: ", mean_corr_tp_rest_aft)

#%%
# Load perf metrics:
path = os.path.join(test_dir, "resting_derived", "performance_metrics_CHA.h5")
resting_CHA_metrics = {}
with h5py.File(path, 'r') as f:
    for key in f.keys():
        resting_CHA_metrics[key] = f[key][()]

# path = os.path.join(test_dir, "task_derived", "performance_metrics_CHA.h5")
# task_CHA_metrics = {}
# with h5py.File(path, 'r') as f:
#     for key in f.keys():
#         task_CHA_metrics[key] = f[key][()]

# plt.plot(task_CHA_metrics['initial_local_disparity'][:1000])
# plt.plot(task_CHA_metrics['final_local_disparity'][:1000])
# plt.show()

# plt.plot(task_CHA_metrics['initial_local_feature_isc'])
# plt.plot(task_CHA_metrics['final_local_feature_isc'])
# plt.show()

# plt.plot(task_CHA_metrics['initial_local_tp_isc'])
# plt.plot(task_CHA_metrics['final_local_tp_isc'])
# plt.show()

## local performance - CHA
plt.plot(resting_CHA_metrics['final_local_disparity'][:1000], label = "After", color="orange")
plt.plot(resting_CHA_metrics['initial_local_disparity'][:1000], label="Before")
plt.legend()
plt.show()

plt.plot(resting_CHA_metrics['final_local_feature_isc'], label = "After", color="orange")
plt.plot(resting_CHA_metrics['initial_local_feature_isc'], label="Before")
plt.legend()
plt.show()


plt.plot(resting_CHA_metrics['final_local_tp_isc'], label = "After", color="orange")
plt.plot(resting_CHA_metrics['initial_local_tp_isc'], label="Before")
plt.legend()
plt.show()

#%%
# Calculate Frobenius distance as disparity for task data
# disparity_task_bef = np.linalg.norm(np.array(normalized_data_task[0]) - np.array(normalized_data_task[1]))
# disparity_task_aft = np.linalg.norm(np.array(aligned_data_task[0]) - np.array(aligned_data_task[1]))

# Calculate Frobenius distance as disparity for resting data
disparity_rest_bef = np.linalg.norm(np.array(normalized_data_rest[0]) - np.array(normalized_data_rest[1]))
disparity_rest_aft = np.linalg.norm(np.array(aligned_data_rest[0]) - np.array(aligned_data_rest[1]))

# Print the disparities
# print("Frobenius distance for task data before: ", disparity_task_bef)
# print("Frobenius distance for task data after: ", disparity_task_aft)
print("Frobenius distance for rest data before: ", disparity_rest_bef)
print("Frobenius distance for rest data after: ", disparity_rest_aft)


#%%
### PLOT RESULT ###
# plot_aligned_signals_voxelwise(normalized_data_task, aligned_data_task, input_type="timexvoxel")


# IS IT PROBLEMATIC FOR CORRELATION TO SCALE UP TO LARGER THAN 1
fr = 0
to = 30
normalized_data_rest_test = [data[fr:to, fr:to] for data in normalized_data_rest]
aligned_data_rest_test = [data[fr:to, fr:to] for data in aligned_data_rest]

plot_aligned_signals_voxelwise(normalized_data_rest_test, aligned_data_rest_test, input_type="voxelxvoxel", n_voxels=5)

# #%%

# conn_matrices_normalized = [zscore(data, axis=0) for data in normalized_data_rest]
# conn_matrices_normalized_aft = [zscore(data, axis=0) for data in aligned_data_rest]

# #%%

# test = 50
# normalized_data_rest_test = [data[:test, :test] for data in conn_matrices_normalized]
# aligned_data_rest_test = [data[:test, :test] for data in conn_matrices_normalized_aft]

# plot_aligned_signals_voxelwise(normalized_data_rest_test, aligned_data_rest_test, input_type="voxelxvoxel", n_voxels=5)

#%%

#%%
# COMPARISON BETWEEN TASK-DERIVED AND RESTING-DERIVED TRANSFORMATION MATRICES #
###############################################################################

# test subject 1 
source_subj_num = 1 
_, aligned_data_resting_derived, _ = hyperalign_whole_brain([task1], [resting_CHA_transmat[source_subj_num]], brain_mask=mni_5mm_mask, hyp_method="RHA")
aligned_data_task_derived = aligned_data_task[source_subj_num]

 #%%
# PLOT ALIGHNED SIGNALS AGAINST EACH OTHER #
###############################################


n_voxels = 5
voxel_indices = np.random.choice(task1.shape[1], n_voxels, replace=False)

# Create figure with subplots for each voxel
fig, axes = plt.subplots(n_voxels, 1, figsize=(20, 6*n_voxels))

time = np.arange(task1.shape[3])

for i, voxel_idx in enumerate(voxel_indices):
    # Plot both task-derived and resting-derived alignment in the same plot
    axes[i].plot(time, aligned_data_task_derived[:, voxel_idx], label='Task-derived Aligned', alpha=0.7, color='blue')
    axes[i].plot(time, aligned_data_resting_derived[0][:, voxel_idx], label='Rest-derived Aligned', alpha=0.7, color='red')
    
    axes[i].set_xlabel('Time')
    axes[i].set_ylabel('Signal')
    axes[i].set_title(f'Alignment Comparison - Voxel {voxel_idx}')
    axes[i].legend()

plt.tight_layout()
plt.show()


#%%
# PLOT TRANSFORMATION MATRICES#
#############################

source_subj_num = 1
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Determine the vmin and vmax for consistent color scaling
vmin = min(np.min(task_RHA_transmat[source_subj_num]), np.min(resting_CHA_transmat[source_subj_num]))
vmax = max(np.max(task_RHA_transmat[source_subj_num]), np.max(resting_CHA_transmat[source_subj_num]))

# Plot task-derived transformation matrix
im1 = ax1.imshow(task_RHA_transmat[source_subj_num], cmap='autumn', vmin=vmin, vmax=vmax)
ax1.set_title(f'Task-derived Transformation Matrix\nSubject {source_subj_num}')
ax1.set_xlabel('Voxel')
ax1.set_ylabel('Voxel')
fig.colorbar(im1, ax=ax1)

# Plot rest-derived transformation matrix  
im2 = ax2.imshow(resting_CHA_transmat[source_subj_num], cmap='autumn', vmin=vmin, vmax=vmax)
ax2.set_title(f'Rest-derived Transformation Matrix\nSubject {source_subj_num}')
ax2.set_xlabel('Voxel')
ax2.set_ylabel('Voxel')
fig.colorbar(im2, ax=ax2)

plt.tight_layout()
plt.show()

#%%
# Calculate the Frobenius distance as disparity between task_RHA_transmat and resting_CHA_transmat for each subject
for subj in range(len(task_RHA_transmat)):
    disparity = np.linalg.norm(task_RHA_transmat[subj] - resting_CHA_transmat[subj], 'fro')
    print(f"Frobenius distance (disparity) for Subject {subj}: {disparity}")

# Calculate correlation between task-derived and resting-derived transformation matrices for each subject
for subj in range(len(task_RHA_transmat)):
    correlation = np.corrcoef(task_RHA_transmat[subj].flatten(), resting_CHA_transmat[subj].flatten())[0, 1]
    print(f"Correlation between task and resting transformation matrices for Subject {subj}: {correlation}")


#%%
# check if task-derived and resting-derived transmat are the same
# Calculate boolean array of identical elements
identical_elements = task_RHA_transmat[source_subj_num] == resting_CHA_transmat[source_subj_num]

# Get indices where elements are identical
identical_indices = np.where(identical_elements)
print("Identical indices: ", identical_indices)

# Plot the identical elements
plt.figure(figsize=(8, 6))

# Only plot first 100x100 elements
plt.imshow(identical_elements)
plt.colorbar()
plt.xlabel('Voxel')
plt.ylabel('Voxel')
plt.tight_layout()
plt.show()

# Check if there are any identical elements
print(f"Number of identical elements: {np.sum(identical_elements)}")
print(f"Number of non-identical elements: {np.sum(~identical_elements)}")

# Get values from both matrices where they are identical
task_identical_values = task_RHA_transmat[source_subj_num][identical_elements]
rest_identical_values = resting_CHA_transmat[source_subj_num][identical_elements]

# Check if those identical values are 0
print(f"All identical elements are 0: {np.all(task_identical_values == 0)}")
print(f"Number of non-zero identical elements: {np.sum(task_identical_values != 0)}")

# Calculate the Frobenius distance as disparity between task_RHA_transmat and resting_CHA_transmat for each subject
for subj in range(len(task_RHA_transmat)):
    disparity = np.linalg.norm(task_RHA_transmat[subj] - resting_CHA_transmat[subj], 'fro')

    # Print the Frobenius distance for the subject
    print(f"Frobenius distance (disparity) for Subject {subj}: {disparity}")

# Calculate correlation between task-derived and resting-derived transformation matrices for each subject
for subj in range(len(task_RHA_transmat)):
    correlation = np.corrcoef(task_RHA_transmat[subj].flatten(), resting_CHA_transmat[subj].flatten())[0, 1]
    
    # Print the correlation for the subject
    print(f"Correlation between task and resting transformation matrices for Subject {subj}: {correlation}")


#%% 
#PLOT COUNT MATRICES#
###################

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

#%%
# test identical data 

identical_elements = task0 == resting1

# Get indices where elements are identical
identical_indices = np.where(identical_elements)
print("Identical indices: ", identical_indices)

# Check if there are any identical elements
print(f"Number of identical elements: {np.sum(identical_elements)}")
print(f"Number of non-identical elements: {np.sum(~identical_elements)}")

# # Get values from both matrices where they are identical
# task_identical_values = task_RHA_transmat[source_subj_num][identical_elements]
# rest_identical_values = resting_CHA_transmat[source_subj_num][identical_elements]

# Check if those identical values are 0
print(f"All identical elements are 0: {np.all(task_identical_values == 0)}")
print(f"Number of non-zero identical elements: {np.sum(task_identical_values != 0)}")

# # Calculate the Frobenius distance as disparity between task_RHA_transmat and resting_CHA_transmat for each subject
# for subj in range(len(task_RHA_transmat)):
#     disparity = np.linalg.norm(task_RHA_transmat[subj] - resting_CHA_transmat[subj], 'fro')

#     # Print the Frobenius distance for the subject
#     print(f"Frobenius distance (disparity) for Subject {subj}: {disparity}")

# # Calculate correlation between task-derived and resting-derived transformation matrices for each subject
# for subj in range(len(task_RHA_transmat)):
#     correlation = np.corrcoef(task_RHA_transmat[subj].flatten(), resting_CHA_transmat[subj].flatten())[0, 1]
    
#     # Print the correlation for the subject
#     print(f"Correlation between task and resting transformation matrices for Subject {subj}: {correlation}")

