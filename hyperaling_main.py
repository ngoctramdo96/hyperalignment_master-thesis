#%%
# IMPORT PACKAGES #
################### 

import os 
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
#base_path = "D:/nsd_tram/natural-scenes-dataset"

base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset"
nsd_numpy_dir = os.path.join(base_path, "nsddata_timeseries_numpy")
template_dir = os.path.join(base_path, "nsddata", "templates")

output_dir = os.path.join(base_path, "output_sl_atlas")
os.makedirs(output_dir, exist_ok=True)
os.makedirs(os.path.join(output_dir, "task_derived"), exist_ok=True)
os.makedirs(os.path.join(output_dir, "resting_derived"), exist_ok=True)

#%%
# LOAD DATA #
#############

res = 5 
sess = 21
run_resting = 1
run_task = 2
subj_list = [0,1]

resting = []
for subj in subj_list:
    subj_str = subj+1
    data = np.load(
            os.path.join(nsd_numpy_dir, f"subj{subj_str:02d}_timeseries_session{sess:02d}_run{run_resting:02d}_MNI{res}mm_masked.npy")
        )
    resting.append(data)

task = []
for subj in subj_list:
    subj_str = subj+1
    data = np.load(
        os.path.join(nsd_numpy_dir, f"subj{subj_str:02d}_timeseries_session{sess:02d}_run{run_task:02d}_MNI{res}mm_masked.npy")
        )
    task.append(data)

mni_5mm_mask = datasets.load_mni152_brain_mask(resolution=res).get_fdata()
atlas = np.load(os.path.join(template_dir,"harvard_oxford_atlas_5mm.npy"))

#%%
ref_subject = 0
correct_transmat = "zscore"
stride = 1
radius = 3

#%%
# HYPERALIGNMENT #
##################

searchlight_hyperalign(
    task,
    radius=radius,
    stride=stride,
    hyp_method="RHA",  
    ref_subject=ref_subject,
    output_dir=os.path.join(output_dir, "task_derived"),
    correct_transmat=correct_transmat,
    brain_mask=mni_5mm_mask
)

# searchlight_hyperalign(
#     task,
#     radius=radius,
#     stride=stride,
#     hyp_method="CHA",  
#     ref_subject=ref_subject,
#     output_dir=os.path.join(output_dir, "task_derived"),
#     correct_transmat=correct_transmat,
#     brain_mask=mni_5mm_mask
# )

# searchlight_hyperalign(
#     resting,
#     radius=radius,
#     stride=stride,
#     hyp_method="CHA",
#     ref_subject=ref_subject,
#     output_dir=os.path.join(output_dir, "resting_derived"),
#     correct_transmat=correct_transmat,
#     brain_mask=mni_5mm_mask,
#     CHA_targets_creation=True, 
#     atlas=atlas
# )

# searchlight_hyperalign(
#     resting,
#     radius=radius,
#     stride=stride,
#     hyp_method="RHA",
#     ref_subject=ref_subject,
#     output_dir=os.path.join(output_dir, "resting_derived"),
#     correct_transmat=correct_transmat,
#     brain_mask=mni_5mm_mask, 
#     CHA_targets_creation=True,
#     atlas=atlas
# )

# #%%
# # TEST CROSS VALIDATION FOR RESTING STATE DATA 
# data_type = "resting"
# hyp_method = "RHA"

# if data_type == "resting":
#     train = [data[:, :, :, :150] for data in resting]
#     test = [data[:, :, :, 150:] for data in resting]
# else:
#     train = [data[:, :, :, :150] for data in task]
#     test = [data[:, :, :, 150:] for data in task]


# searchlight_hyperalign(
#     train,
#     radius=radius,
#     stride=stride,
#     hyp_method=hyp_method,
#     ref_subject=ref_subject,
#     output_dir=os.path.join(output_dir, f"{data_type}_derived"),
#     correct_transmat=correct_transmat,
#     brain_mask=mni_5mm_mask
# )

#%%
# # TEST CROSS VALIDATION

# #import results
# subj_list = [0, 1]
# ref_subject = 0

# transmat = []
# for subj in subj_list:
#     # Load transformation matrix
#     path = os.path.join(output_dir, f"{data_type}_derived", f"transmat_subj{subj+1:02d}_{hyp_method}_refsubj{ref_subject+1:02d}.h5")
#     with h5py.File(path, 'r') as f:
#         transmat.append(f['transmat'][()])

# #check results within train data
# train_data = [create_data_matrix(img, brain_mask=mni_5mm_mask) for img in train]
# train_data = [zscore(train) for train in train_data]
# isc_feat_bef = cal_isc(train_data, isc_type="feature")[0, 1]
# isc_tp_bef = cal_isc(train_data, isc_type="timepoint")[0, 1]

# print("Feature ISC before:", isc_feat_bef)
# print("Timepoint ISC before:", isc_tp_bef)


# aligned_train_data = [train_data[i] @ transmat[i] for i in subj_list]
# aligned_train_data = [zscore(data) for data in aligned_train_data]

# isc_feat_aft = cal_isc(aligned_train_data, isc_type="feature")[0, 1]
# isc_tp_aft = cal_isc(aligned_train_data, isc_type="timepoint")[0, 1]

# print("Feature ISC after:", isc_feat_aft)
# print("Timepoint ISC after:", isc_tp_aft)

# #check result with test data 
# test_data = [create_data_matrix(img, brain_mask=mni_5mm_mask) for img in test]
# test_data = [zscore(test) for test in test_data]
# isc_feat_bef = cal_isc(test_data, isc_type="feature")[0, 1]
# isc_tp_bef = cal_isc(test_data, isc_type="timepoint")[0, 1]

# print("Feature ISC before:", isc_feat_bef)
# print("Timepoint ISC before:", isc_tp_bef)

# aligned_test_data = [test_data[i] @ transmat[i] for i in subj_list]
# aligned_test_data = [zscore(data) for data  in aligned_test_data]
# isc_feat_aft = cal_isc(aligned_test_data, isc_type="feature")[0, 1]
# isc_tp_aft = cal_isc(aligned_test_data, isc_type="timepoint")[0, 1]

# print("Feature ISC after:", isc_feat_aft)
# print("Timepoint ISC after:", isc_tp_aft)

# #%%
# # TEST CROSS VALIDATION FOR RESTING STATE DATA - RHA - PLOT

# plot_aligned_signals_voxelwise(train_data, aligned_train_data)
# plot_aligned_signals_voxelwise(test_data, aligned_test_data)


#%%
#################### CHECK RESULTS ####################
#######################################################

subj_list = [0, 1]
ref_subject = 0

resting_CHA_transmat = []
# resting_RHA_transmat = []
# task_CHA_transmat = []
task_RHA_transmat = []

# Load transformation matrices
for subj in subj_list:
    # Load resting-derived transformation matrix
    resting_transmat_path = os.path.join(output_dir, "resting_derived", f"transmat_subj{subj+1:02d}_CHA_refsubj{ref_subject+1:02d}.h5")
    with h5py.File(resting_transmat_path, 'r') as f:
        resting_CHA_transmat.append(f['transmat'][()])

    # resting_transmat_path = os.path.join(output_dir, "resting_derived", f"transmat_subj{subj+1:02d}_RHA_refsubj{ref_subject+1:02d}.h5")
    # with h5py.File(resting_transmat_path, 'r') as f:
    #     resting_RHA_transmat.append(f['transmat'][()])
        

    # Load task-derived transformation matrix
    task_transmat_path = os.path.join(output_dir, "task_derived", f"transmat_subj{subj+1:02d}_RHA_refsubj{ref_subject+1:02d}.h5")
    with h5py.File(task_transmat_path, 'r') as f:
        task_RHA_transmat.append(f['transmat'][()])

    # task_transmat_path = os.path.join(output_dir, "task_derived", f"transmat_subj{subj+1:02d}_CHA_refsubj{ref_subject+1:02d}.h5")
    # with h5py.File(task_transmat_path, 'r') as f:
    #     task_CHA_transmat.append(f['transmat'][()])

# Load perf metrics:
path = os.path.join(output_dir, "resting_derived", "performance_metrics_CHA.h5")
resting_CHA_metrics = {}
with h5py.File(path, 'r') as f:
    for key in f.keys():
        resting_CHA_metrics[key] = f[key][()]

path = os.path.join(output_dir, "task_derived", "performance_metrics_RHA.h5")
task_RHA_metrics = {}
with h5py.File(path, 'r') as f:
    for key in f.keys():
        task_RHA_metrics[key] = f[key][()]

# path = os.path.join(output_dir, "resting_derived", "performance_metrics_RHA.h5")
# resting_RHA_metrics = {}
# with h5py.File(path, 'r') as f:
#     for key in f.keys():
#         resting_RHA_metrics[key] = f[key][()]

# path = os.path.join(output_dir, "task_derived", "performance_metrics_CHA.h5")
# task_CHA_metrics = {}
# with h5py.File(path, 'r') as f:
#     for key in f.keys():
#         task_CHA_metrics[key] = f[key][()]


#%%
## local performance - RHA
# plt.plot(resting_RHA_metrics['final_local_disparity'][:1000], label = "After", color="orange")
# plt.plot(resting_RHA_metrics['initial_local_disparity'][:1000], label="Before")
# plt.legend()
# plt.show()

# plt.plot(resting_RHA_metrics['final_local_feature_isc'], label = "After", color="orange")
# plt.plot(resting_RHA_metrics['initial_local_feature_isc'], label="Before")
# plt.legend()
# plt.show()

# plt.plot(resting_RHA_metrics['final_local_tp_isc'], label = "After", color="orange")
# plt.plot(resting_RHA_metrics['initial_local_tp_isc'], label="Before")
# plt.legend()
# plt.show()

plt.plot(task_RHA_metrics['initial_local_disparity'][:1000])
plt.plot(task_RHA_metrics['final_local_disparity'][:1000])
plt.show()

plt.plot(task_RHA_metrics['initial_local_feature_isc'])
plt.plot(task_RHA_metrics['final_local_feature_isc'])
plt.show()

plt.plot(task_RHA_metrics['initial_local_tp_isc'])
plt.plot(task_RHA_metrics['final_local_tp_isc'])
plt.show()

#%%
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

# plt.plot(task_CHA_metrics['initial_local_disparity'][:1000])
# plt.plot(task_CHA_metrics['final_local_disparity'][:1000])
# plt.show()

# plt.plot(task_CHA_metrics['initial_local_feature_isc'])
# plt.plot(task_CHA_metrics['final_local_feature_isc'])
# plt.show()

# plt.plot(task_CHA_metrics['initial_local_tp_isc'])
# plt.plot(task_CHA_metrics['final_local_tp_isc'])
# plt.show()


#%%
normalized_data_task, aligned_data_task, common_model_task = hyperalign_whole_brain(task,
                                                                         task_RHA_transmat, 
                                                                         brain_mask=mni_5mm_mask,
                                                                         hyp_method = "RHA")

normalized_data_rest, aligned_data_rest, common_model_rest = hyperalign_whole_brain(resting, 
                                                                         resting_CHA_transmat, 
                                                                         brain_mask=mni_5mm_mask,
                                                                         atlas=atlas,
                                                                         hyp_method = "CHA")

#%%
# Task data correlation

corr_feature_task_bef = [np.corrcoef(normalized_data_task[0][:, i], 
                                     normalized_data_task[1][:, i], 
                                     rowvar=False)[0,1] for i in range(normalized_data_task[0].shape[1])]

corr_feature_task_aft = [np.corrcoef(aligned_data_task[0][:, i], 
                                     aligned_data_task[1][:, i], 
                                     rowvar=False)[0,1] for i in range(aligned_data_task[0].shape[1])]

corr_tp_task_bef = [np.corrcoef(normalized_data_task[0][i,:], 
                                normalized_data_task[1][i, :], 
                                rowvar=True)[0,1] for i in range(normalized_data_task[0].shape[0])]

corr_tp_task_aft = [np.corrcoef(aligned_data_task[0][i, :], 
                                aligned_data_task[1][i, :], 
                                rowvar=True)[0,1] for i in range(aligned_data_task[0].shape[0])]

plt.plot(corr_feature_task_aft, label = "Task After", color="orange")                                 
plt.plot(corr_feature_task_bef, label = "Task Before", color="C0")

plt.legend()
plt.show()

plt.plot(corr_tp_task_aft, label = "Task After", color="orange")
plt.plot(corr_tp_task_bef, label = "Task Before", color="C0")
plt.legend()
plt.show()

print("Mean feature correlation between task data before alignment: ", np.mean(corr_feature_task_bef))
print("Mean feature correlation between task data after alignment: ", np.mean(corr_feature_task_aft))
print("Mean timepoint correlation between task data before alignment: ", np.mean(corr_tp_task_bef))
print("Mean timepoint correlation between task data after alignment: ", np.mean(corr_tp_task_aft))


#%%
# Resting data correlation - CHA 
corr_feature_rest_bef = [np.corrcoef(normalized_data_rest[0][:, i], 
                                     normalized_data_rest[1][:, i], 
                                     rowvar=False)[0,1] for i in range(normalized_data_rest[0].shape[1])]

corr_feature_rest_aft = [np.corrcoef(aligned_data_rest[0][:, i], 
                                     aligned_data_rest[1][:, i], 
                                     rowvar=False)[0,1] for i in range(aligned_data_rest[0].shape[1])]


corr_tp_rest_bef = [np.corrcoef(normalized_data_rest[0][i,:], 
                                normalized_data_rest[1][i, :], 
                                rowvar=True)[0,1] for i in range(normalized_data_rest[0].shape[0])]

corr_tp_rest_aft = [np.corrcoef(aligned_data_rest[0][i, :], 
                                aligned_data_rest[1][i, :], 
                                rowvar=True)[0,1] for i in range(aligned_data_rest[0].shape[0])]

#%%
plt.plot(corr_feature_rest_bef[:100], label = "Rest Before")
plt.plot(corr_feature_rest_aft[:100], label = "Rest After", color="orange")                                  

plt.legend()
plt.show()

plt.plot(corr_tp_rest_aft, label = "Rest After", color = "orange")
plt.plot(corr_tp_rest_bef, label = "Rest Before")
plt.legend()
plt.show()

print("Mean feature correlation between resting data before alignment: ", np.mean(corr_feature_rest_bef))
print("Mean feature correlation between resting data after alignment: ", np.mean(corr_feature_rest_aft))
print("Mean timepoint correlation between resting data before alignment: ", np.mean(corr_tp_rest_bef))
print("Mean timepoint correlation between resting data after alignment: ", np.mean(corr_tp_rest_aft))



#%%
# Calculate Frobenius distance as disparity for task data
# disparity_task_bef = np.linalg.norm(np.array(normalized_data_task[0]) - np.array(normalized_data_task[1]))
# disparity_task_aft = np.linalg.norm(np.array(aligned_data_task[0]) - np.array(aligned_data_task[1]))

# # Calculate Frobenius distance as disparity for resting data
# disparity_rest_bef = np.linalg.norm(np.array(normalized_data_rest[0]) - np.array(normalized_data_rest[1]))
# disparity_rest_aft = np.linalg.norm(np.array(aligned_data_rest[0]) - np.array(aligned_data_rest[1]))

# # Print the disparities
# print("Frobenius distance for task data before: ", disparity_task_bef)
# print("Frobenius distance for task data after: ", disparity_task_aft)
# print("Frobenius distance for rest data before: ", disparity_rest_bef)
# print("Frobenius distance for rest data after: ", disparity_rest_aft)


#%%
### PLOT RESULT ###
# plot_aligned_signals_timewise(normalized_data_task, aligned_data_task, input_type="timexvoxel")


fr = 250
to = 300
normalized_data_rest_test = [data[:, fr:to] for data in normalized_data_rest]
aligned_data_rest_test = [data[:, fr:to] for data in aligned_data_rest]

plot_aligned_signals_timewise(normalized_data_rest_test, aligned_data_rest_test, input_type="voxelxvoxel")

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
_, aligned_data_resting_derived, _ = hyperalign_whole_brain([task[source_subj_num]], [resting_CHA_transmat[source_subj_num]], brain_mask=mni_5mm_mask, hyp_method="RHA")

# aligned_data_resting_derived[0] *=-1
aligned_data_task_derived = aligned_data_task[source_subj_num]
# aligned_data_task_derived = create_conn_mat(aligned_data_task_derived)

 #%%
# PLOT ALIGHNED SIGNALS AGAINST EACH OTHER #
###############################################

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from math import prod

n_voxels_to_plot = 5
n_total_voxels = task_RHA_transmat[0].shape[0]


all_correlations = []


for voxel_idx in range(n_total_voxels):
    task_signal = aligned_data_task_derived[:, voxel_idx]
    # Assuming the [0] index for resting data is correct for your data structure
    rest_signal = aligned_data_resting_derived[0][:, voxel_idx]

    # Calculate Spearman rank correlation coefficient and p-value
    # We only keep the correlation coefficient (corr) and discard the p-value (_)
    corr, _ = spearmanr(task_signal, rest_signal)

    # Append the Spearman correlation coefficient to the list
    all_correlations.append(corr)

# Pick random voxels for plotting
voxel_indices_to_plot = np.random.choice(n_total_voxels, n_voxels_to_plot, replace=False)

# Create figure
fig, axes = plt.subplots(n_voxels_to_plot, 1, figsize=(20, 6 * n_voxels_to_plot))
time = np.arange(task[source_subj_num].shape[3])

for i, voxel_idx in enumerate(voxel_indices_to_plot):
    task_signal = aligned_data_task_derived[:, voxel_idx]
    rest_signal = aligned_data_resting_derived[0][:, voxel_idx]
    corr = all_correlations[voxel_idx]  # Already computed
    
    axes[i].plot(time, task_signal, label='Task-derived Aligned', alpha=0.7, color='blue')
    axes[i].plot(time, rest_signal, label='Rest-derived Aligned', alpha=0.7, color='red')
    
    axes[i].set_xlabel('Time')
    axes[i].set_ylabel('Signal')
    axes[i].set_title(f'Voxel {voxel_idx} | Corr = {corr:.3f}')
    axes[i].legend()

plt.tight_layout()
plt.show()

# Mean correlation across all voxels
mean_corr = np.mean(np.absolute(all_correlations))
print(f"Mean correlation across ALL voxels: {mean_corr:.3f}")

plt.plot(all_correlations, "bo", markersize=0.5)

positive = np.where(np.array(all_correlations)>0)[0]
negative = np.where(np.array(all_correlations)<0)[0]
all_correlations = np.array(all_correlations)



#%%
# all_correlations = np.array(np.absolute(all_correlations))


# Calculate mean and median
mean_corr = np.mean(all_correlations)
median_corr = np.median(all_correlations)

# Define the bin edges from -1 to 1 with a width of 0.1
# bins = np.arange(-1, 1.1, 0.1)
bins = np.arange(-1, 1.1, 0.1)


# Create the histogram
plt.hist(all_correlations, bins=bins, edgecolor='black', alpha=0.7)

# Add mean and median lines
plt.axvline(mean_corr, color='red', linestyle='dashed', linewidth=1.5, label=f'Mean: {mean_corr:.2f}')
plt.axvline(median_corr, color='blue', linestyle='dashed', linewidth=1.5, label=f'Median: {median_corr:.2f}')

# Add labels, title, legend
plt.xlabel('Voxelwise Correlation between task data derived \n by task_transmat and rest_transmat')
plt.ylabel('Frequency')
plt.title('Histogram of Correlation Coefficients')
plt.legend()

# Show the grid and plot
plt.grid(True)
plt.show()

#%%
# Example thresholds (you can change these)
lower_threshold = -0.3
upper_threshold = 0.3

# Count values below lower_threshold or above upper_threshold
extreme_count = np.sum((all_correlations < lower_threshold) | (all_correlations > upper_threshold))

print(f'Number of correlations < {lower_threshold} or > {upper_threshold}: {extreme_count}')


#%%
part = negative[:100]
plt.plot(range(len(part)), part, "bo", markersize=0.3)

 #%%
# PLOT ALIGHNED SIGNALS - TIMEWISE#
###############################################

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from math import prod

n_tps_to_plot = 5
n_total_tp = normalized_data_task[0].shape[0]


all_correlations = []

for tp in range(n_total_tp):
    task_signal = aligned_data_task_derived[tp, :]
    # Assuming the [0] index for resting data is correct for your data structure
    rest_signal = aligned_data_resting_derived[0][tp, :]

    # Calculate Spearman rank correlation coefficient and p-value
    # We only keep the correlation coefficient (corr) and discard the p-value (_)
    corr, _ = spearmanr(task_signal, rest_signal)

    # Append the Spearman correlation coefficient to the list
    all_correlations.append(corr)

# Pick random voxels for plotting
tps_to_plot = np.random.choice(n_total_tp, n_tps_to_plot, replace=False)

# Create figure
fig, axes = plt.subplots(n_tps_to_plot, 1, figsize=(20, 6 * n_tps_to_plot))
n_voxels = normalized_data_task[0].shape[1]

fr = 2000
to = 2500

for i, tp in enumerate(tps_to_plot):
    task_signal = aligned_data_task_derived[tp, :][fr:to]
    rest_signal = aligned_data_resting_derived[0][tp, :][fr:to]
    corr = all_correlations[tp]  # Already computed
    
    axes[i].plot(task_signal, label='Task-derived Aligned', alpha=0.7, color='blue')
    axes[i].plot(rest_signal, label='Rest-derived Aligned', alpha=0.7, color='red')
    
    axes[i].set_xlabel('Voxel')
    axes[i].set_ylabel('Signal')
    axes[i].set_title(f'Timepoint {tp} | Corr = {corr:.3f}')
    axes[i].legend()

plt.tight_layout()
plt.show()

# Mean correlation across all voxels
mean_corr = np.mean(np.absolute(all_correlations))
print(f"Mean correlation across timepoints: {mean_corr:.3f}")

plt.plot(all_correlations, "bo", markersize=0.4)
#%%

#%%
# Calculate the Frobenius distance as disparity between task_derived_transmat and resting_derived_transmat for each subject
for subj in np.arange(2):
    disparity = np.linalg.norm(task_derived_transmat[subj] - resting_derived_transmat[subj], 'fro')
    print(f"Frobenius distance (disparity) for Subject {subj}: {disparity}")

# Calculate correlation between task-derived and resting-derived transformation matrices for each subject
for subj in np.arange(2):
    correlation = np.corrcoef(task_derived_transmat[subj].flatten(), resting_derived_transmat[subj].flatten())[0, 1]
    print(f"Correlation between task and resting transformation matrices for Subject {subj}: {correlation}")
