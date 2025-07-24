
#%%
########## RESTING ALIGNMENT #####


# IMPORT PACKAGES #
################### 
import os 
from HyperAlign import * 
from hyperalign_utils import *
from nilearn import datasets
import matplotlib.pyplot as plt

# DEFINE PATHS #
################

base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset"
# base_path = "C:/Users/Ngoc Tram Do/HESSENBOX/Shakiba_Hyperalignment"
# base_path = r"D:\nsd_tram\natural-scenes-dataset"
# nsd_numpy_dir = base_path
# template_dir = os.path.join(base_path, "nsddata", "templates" )
nsd_numpy_dir = os.path.join(base_path, "nsddata_timeseries_numpy")
template_dir = os.getcwd()

test_dir = os.path.join(base_path, "test_output_CMBB_connmat_new")
# os.makedirs(os.path.join(test_dir, "task_derived"), exist_ok=True)
# os.makedirs(os.path.join(test_dir, "resting_derived"), exist_ok=True)

#%%
# LOAD TRAINING DATA #
#############

res = 5
# sess_train = 21
# sess_test = 22
sess = 21
# run_resting_list = [1, 14]
run_train = 1 
run_test = 14

rest_list_train = []
rest_list_test = []

# Load data from both runs for each subject
# for subj in range(1, 3):  # Update range if you have more subjects
#     subject_data = []
#     for run in run_resting_list:
#         file_name = os.path.join(
#             nsd_numpy_dir, 
#             f"subj{subj:02d}_timeseries_session{sess_train:02d}_run{run:02d}_MNI{res}mm_masked.npy"
#         )
#         subject_data.append(np.load(file_name))  # shape: (x, z, z, t)
    
#     subject_concatenated_data = np.concatenate(subject_data, axis=-1)
#     rest_list_train.append(subject_concatenated_data)  
    
# for subj in range(1, 3):  # Update range if you have more subjects
#     subject_data = []
#     for run in run_resting_list:
#         file_name = os.path.join(
#             nsd_numpy_dir, 
#             f"subj{subj:02d}_timeseries_session{sess_test:02d}_run{run:02d}_MNI{res}mm_masked.npy"
#         )
#         print(file_name)
#         subject_data.append(np.load(file_name))  # shape: (x, z, z, t)
    
#     subject_concatenated_data = np.concatenate(subject_data, axis=-1)
#     rest_list_test.append(subject_concatenated_data)  

for subj in range(1, 3):  # Update range if you have more subjects
    file_name = os.path.join(
        nsd_numpy_dir, 
        f"subj{subj:02d}_timeseries_session{sess:02d}_run{run_train:02d}_MNI{res}mm_masked.npy"
    )
    rest_list_train.append(np.load(file_name))  
    
for subj in range(1, 3):  # Update range if you have more subjects
    file_name = os.path.join(
            nsd_numpy_dir, 
            f"subj{subj:02d}_timeseries_session{sess:02d}_run{run_test:02d}_MNI{res}mm_masked.npy"
        )
    rest_list_test.append(np.load(file_name))  


brain_mask = datasets.load_mni152_brain_mask(resolution=res).get_fdata()
atlas = np.load(os.path.join(template_dir,"harvard_oxford_atlas_5mm.npy"))

#%% 
# HYPERALIGNMENT - ALL AT ONCE ##
reference = 0
preprocess_mode="CHA"

# aligner = SL_HyperAlign(rest_list_train, reference=reference, stride=1, radius=2, hyp_mode="parcellation", brain_mask=brain_mask)
# aligner.preprocess_inputs_CHA(normalize_method="zscore", atlas=atlas)
# results = aligner.align(cal_perf_metric=True)

#%%
#### CHECK WITHIN TRAINING DATA #####
# data_bef = aligner.preprocessed_data_list
# data_aft = results['aligned_data_list']

# # ISC before and after alignment
# isc_before = [np.corrcoef(data_bef[0][i, :], data_bef[1][i, :])[0,1]
#               for i in range(data_bef[0].shape[0])]

# isc_after= [np.corrcoef(data_aft[0][i, :], data_aft[1][i, :])[0,1]
#               for i in range(data_aft[0].shape[0])]

# plt.figure(figsize=(10, 6))
# plt.scatter(isc_before, isc_after, label='Before vs After', color='purple', marker='o', s=1)
# # plt.plot([min(isc_before), max(isc_before)], [min(isc_before), max(isc_before)], color='red', linestyle='--')
# plt.title('ISC Before vs ISC After Alignment')
# plt.xlabel('ISC Before')
# plt.ylabel('ISC After')

# plt.legend()
# plt.show()

# print("Mean ISC before: ", np.mean(isc_before))
# print("Mean ISC after: ", np.mean(isc_after))

#%%

###### CROSS-VALIDATION ##### 
# preprocessed_test_data = HyperAlign(rest_list_test, reference=reference, hyp_mode="parcellation", brain_mask=brain_mask).preprocess_inputs_CHA(normalize_method="zscore", atlas=atlas)
# transmat = results['transformation_matrices']

# aligned_data_list_test = [preprocessed_test_data[subj] @ transmat[subj] for subj in range(len(transmat))]

# ############
# # ISC before and after alignment

# data_bef = preprocessed_test_data
# data_aft = aligned_data_list_test

# num_rows = preprocessed_test_data[0].shape[0]
# isc_before = [np.corrcoef(data_bef[0][i, :], data_bef[1][i, :])[0,1]
#               for i in range(num_rows)]

# isc_after= [np.corrcoef(data_aft[0][i, :], data_aft[1][i, :])[0,1]
#               for i in range(num_rows)]

# plt.figure(figsize=(10, 6))
# plt.scatter(isc_before, isc_after, label='Before vs After', color='purple', marker='o', s=1)
# plt.plot([min(isc_before), max(isc_before)], [min(isc_before), max(isc_before)], color='red', linestyle='--')
# plt.title('ISC Before vs ISC After Alignment')
# plt.xlabel('ISC Before')
# plt.ylabel('ISC After')

# plt.legend()
# plt.show()

# print("Mean ISC before", np.mean(isc_before))
# print("Mean ISC after", np.mean(isc_after))


#%%
##### SEARCHLIGHT ####

# results_sl = aligner.sl_align(cal_perf_metric=True, preprocess_mode="CHA", output_dir=test_dir) 

#%%

# Load searchlight results

results_sl = {}
results_sl['transformation_matrices'] = []
results_sl['aligned_data_list'] = []
# Open the HDF5 files for two subjects
for subj in range(2):

    subj_str = subj + 1  # Fix the subtraction of 1. You want '01', '02', etc.
    reference_str = reference +1 
    
    transmat_file = os.path.join(test_dir, f"transmat_subj{subj_str:02d}_parcellation_CHA_refsubj{reference_str:02d}.h5")
    with h5py.File(transmat_file, 'r') as f:
        # Assuming 'transmat' is the dataset name in the HDF5 file
        results_sl['transformation_matrices'].append(f['transmat'][:])  # Load the data fully into memory

    aligned_file = os.path.join(test_dir, f"aligned_subj{subj_str:02d}_parcellation_CHA_refsubj{reference_str:02d}.h5")
    with h5py.File(aligned_file, 'r') as f:
        results_sl['aligned_data_list'].append(f['aligned_data'][:])  # Load the data fully into memory


aligner = SL_HyperAlign(rest_list_train, reference=reference, stride=1, radius=2, hyp_mode="parcellation", brain_mask=brain_mask)
aligner.preprocess_inputs_CHA(normalize_method="zscore", atlas=atlas)

#%%
data_bef = aligner.preprocessed_data_list
data_aft = results_sl['aligned_data_list']

# ISC before and after alignment
isc_before = [np.corrcoef(data_bef[0][i, :], data_bef[1][i, :])[0,1]
              for i in range(data_bef[0].shape[0])]

isc_after= [np.corrcoef(data_aft[0][i, :], data_aft[1][i, :])[0,1]
              for i in range(data_aft[0].shape[0])]

plt.figure(figsize=(10, 6))
plt.scatter(isc_before, isc_after, label='Before vs After', color='purple', marker='o', s=2)
# plt.plot([min(isc_before), max(isc_before)], [min(isc_before), max(isc_before)], color='red', linestyle='--')
plt.title('ISC Before vs ISC After Alignment')
plt.xlabel('ISC Before')
plt.ylabel('ISC After')

plt.legend()
plt.show()

print("Mean ISC before: ", np.mean(isc_before))
print("Mean ISC after: ", np.mean(isc_after))

#%%
# Use seaborn style for better aesthetics
import seaborn as sns
sns.set(style="whitegrid")

data_bef = aligner.preprocessed_data_list
data_aft = results_sl['aligned_data_list']

# Compute ISC before and after alignment
isc_before = [np.corrcoef(data_bef[0][:, i], data_bef[1][:, i])[0, 1]
              for i in range(data_bef[0].shape[1])]
isc_after = [np.corrcoef(data_aft[0][:, i], data_aft[1][:, i])[0, 1]
             for i in range(data_aft[0].shape[1])]

mean_before = np.mean(isc_before)
mean_after = np.mean(isc_after)

# Create scatter plot
plt.figure(figsize=(10, 6))
plt.scatter(isc_before, isc_after, label='Correlation of voxel connectivity profiles', color='mediumslateblue', alpha=0.6, s=8)
plt.plot([-1, 1], [-1, 1], color='red', linestyle='--', label='No Change in Correlation')

# Annotate mean values
plt.axhline(mean_after, color='green', linestyle='--', linewidth=1, label=f'Mean ISC After = {mean_after:.2f}')
plt.axvline(mean_before, color='blue', linestyle='--', linewidth=1, label=f'Mean ISC Before = {mean_before:.2f}')

# Labels and title
# plt.title("Correlation of Voxel Connectivity Profiles Between 2 Subjects", fontsize=14)
plt.xlabel('ISC Before Hyperalignment', fontsize=12)
plt.ylabel('ISC After Hyperalignment', fontsize=12)

plt.xlim(-1, 1)
plt.ylim(-1, 1)
plt.legend()
plt.tight_layout()
# plt.show()
# Path to save the figure
file_path = '/home/tram/Desktop/alignment/hyperalignment_rfmri/CMBB/demo_results_CHA.png'

# Save the plot
plt.savefig(file_path, transparent=True)

# Print mean values
print("Mean ISC before: ", mean_before)
print("Mean ISC after: ", mean_after)




#%%
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Normalize data
data_bef = normalize(data_bef)
data_aft = normalize(data_aft)

# Set Seaborn style
sns.set(style="whitegrid")

# Randomly select two voxels from the 15,044 available
random_voxels = np.random.choice(data_bef[0].shape[1], size=2, replace=False)

# Extract the time series for the randomly selected voxels before and after alignment
data_before_subj1_voxel1 = data_bef[0][:, random_voxels[0]]
data_before_subj2_voxel1 = data_bef[1][:, random_voxels[0]]
data_after_subj1_voxel1 = data_aft[0][:, random_voxels[0]]
data_after_subj2_voxel1 = data_aft[1][:, random_voxels[0]]

data_before_subj1_voxel2 = data_bef[0][:, random_voxels[1]]
data_before_subj2_voxel2 = data_bef[1][:, random_voxels[1]]
data_after_subj1_voxel2 = data_aft[0][:, random_voxels[1]]
data_after_subj2_voxel2 = data_aft[1][:, random_voxels[1]]

# Assuming isc_bef and isc_aft are lists that contain ISC values for each voxel
isc_before_voxel1 = isc_before[random_voxels[0]]
isc_after_voxel1 = isc_after[random_voxels[0]]

isc_before_voxel2 = isc_before[random_voxels[1]]
isc_after_voxel2 = isc_after[random_voxels[1]]

# Plot the time series for the selected voxels
fig, axs = plt.subplots(2, 2, figsize=(12, 6), sharex=True, sharey=True)

# Plot for "Before" alignment for voxel 1
axs[0, 0].plot(data_before_subj1_voxel1, label=f'Subject 1 - Reference', color='orange', alpha=0.7)
axs[0, 0].plot(data_before_subj2_voxel1, label=f'Subject 2 - Before', color='blue', alpha=0.7)
axs[0, 0].text(0.5, 0.9, f'ISC: {isc_before_voxel1:.3f}', transform=axs[0, 0].transAxes, ha='center', fontsize=12, color='black', backgroundcolor='white')
axs[0, 0].set_title('Before Hyperalignment', fontsize=14)
axs[0, 0].legend(loc='lower right')

# Plot for "After" alignment for voxel 1
axs[0, 1].plot(data_after_subj1_voxel1, label=f'Subject 1 - Reference', color='orange', alpha=0.7)
axs[0, 1].plot(data_after_subj2_voxel1, label=f'Subject 2 - After', color='blue', alpha=0.7)
axs[0, 1].text(0.5, 0.9, f'ISC: {isc_after_voxel1:.3f}', transform=axs[0, 1].transAxes, ha='center', fontsize=12, color='black', backgroundcolor='white')
axs[0, 1].set_title('After Hyperalignment', fontsize=14)
axs[0, 1].legend(loc='lower right')

# Plot for "Before" alignment for voxel 2
axs[1, 0].plot(data_before_subj1_voxel2, color='orange', alpha=0.7)
axs[1, 0].plot(data_before_subj2_voxel2, color='blue', alpha=0.7)
axs[1, 0].set_xlabel("Targets", fontsize=12)
axs[1, 0].set_ylabel('Correlation (normalized)', fontsize=12)
axs[1, 0].text(0.5, 0.9, f'ISC: {isc_before_voxel2:.3f}', transform=axs[1, 0].transAxes, ha='center', fontsize=12, color='black', backgroundcolor='white')
axs[1, 0].legend()

# Plot for "After" alignment for voxel 2
axs[1, 1].plot(data_after_subj1_voxel2, color='orange', alpha=0.7)
axs[1, 1].plot(data_after_subj2_voxel2, color='blue', alpha=0.7)
axs[1, 1].set_xlabel("Targets", fontsize=12)
axs[1, 1].set_ylabel('')  # Remove y-axis label in this subplot
axs[1, 1].text(0.5, 0.9, f'ISC: {isc_after_voxel2:.3f}', transform=axs[1, 1].transAxes, ha='center', fontsize=12, color='black', backgroundcolor='white')
axs[1, 1].legend()

# Adjust layout for better readability
plt.tight_layout()

# Show the plot
# plt.show()


# Path to save the figure
file_path = '/home/tram/Desktop/alignment/hyperalignment_rfmri/CMBB/demo_results_CHA_randomvox.png'

# Save the plot
plt.savefig(file_path, transparent=True)




#%%



#%%
###### CROSS-VALIDATION ##### 
# transmat = results_sl['transformation_matrices']

# aligned_data_list_test = [preprocessed_test_data[subj] @ transmat[subj] for subj in range(len(transmat))]

# ############
# # ISC before and after alignment

# data_bef = preprocessed_test_data
# data_aft = aligned_data_list_test

# num_rows = preprocessed_test_data[0].shape[0]
# isc_before = [np.corrcoef(data_bef[0][i, :], data_bef[1][i, :])[0,1]
#               for i in range(num_rows)]

# isc_after= [np.corrcoef(data_aft[0][i, :], data_aft[1][i, :])[0,1]
#               for i in range(num_rows)]

# plt.figure(figsize=(10, 6))
# plt.scatter(isc_before, isc_after, label='Before vs After', color='purple', marker='o', s=1)
# plt.plot([min(isc_before), max(isc_before)], [min(isc_before), max(isc_before)], color='red', linestyle='--')
# plt.title('ISC Before vs ISC After Alignment')
# plt.xlabel('ISC Before')
# plt.ylabel('ISC After')

# plt.legend()
# plt.show()

# print("Mean ISC before", np.mean(isc_before))
# print("Mean ISC after", np.mean(isc_after))

#%%
# data_bef = normalize(data_bef) # FIX ME: sth is off, why only normalize give you somewhat meaningful, dat_before isnormalized alredy? 
data_aft = normalize(data_aft) # due to scaling effect of transmat 

voxel = np.random.randint(0, data_bef[0].shape[1])
target = np.random.randint(0, data_bef[0].shape[0])

fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharex=True, sharey=True)  # 1 row, 2 columns

# Plot before data
axs[0].plot(data_bef[0][:, voxel], label='data_bef[0]')
axs[0].plot(data_bef[1][:, voxel], label='data_bef[1]')
axs[0].set_title('Before')
axs[0].legend()

# Plot after data
axs[1].plot(data_aft[0][:, voxel], label='data_aft[0]')
axs[1].plot(data_aft[1][:, voxel], label='data_aft[1]')
axs[1].set_title('After')
axs[1].legend()

plt.tight_layout()
plt.show()

####################
print(isc_before[target])
print(isc_after[target])

fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharex=True, sharey=True)  # 1 row, 2 columns

# Plot before data
axs[0].plot(data_bef[0][target, : ][:100], label='data_bef[0]')
axs[0].plot(data_bef[1][target, : ][:100], label='data_bef[1]')
axs[0].set_title('Before')
axs[0].legend()

# Plot after data
axs[1].plot(data_aft[0][target, : ][:100], label='data_aft[0]')
axs[1].plot(data_aft[1][target, : ][:100], label='data_aft[1]')
axs[1].set_title('After')
axs[1].legend()

plt.tight_layout()
plt.show()