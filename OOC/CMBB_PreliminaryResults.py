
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

# base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset"
# base_path = "C:/Users/Ngoc Tram Do/HESSENBOX/Shakiba_Hyperalignment"
base_path = r"D:\nsd_tram\natural-scenes-dataset"
# nsd_numpy_dir = base_path
# template_dir = os.path.join(base_path, "nsddata", "templates" )
nsd_numpy_dir = os.path.join(base_path, "nsddata_timeseries_numpy")
template_dir = os.getcwd()

test_dir = os.path.join(base_path, "test_output_CMBB_10minutedata")
os.makedirs(os.path.join(test_dir, "task_derived"), exist_ok=True)
os.makedirs(os.path.join(test_dir, "resting_derived"), exist_ok=True)

#%%
# LOAD TRAINING DATA #
#############

res = 5
sess_train = 21
sess_test = 22
run_resting_list = [1, 14]
rest_list_train = []
rest_list_test = []

# Load data from both runs for each subject
for subj in range(1, 3):  # Update range if you have more subjects
    subject_data = []
    for run in run_resting_list:
        file_name = os.path.join(
            nsd_numpy_dir, 
            f"subj{subj:02d}_timeseries_session{sess_train:02d}_run{run:02d}_MNI{res}mm_masked.npy"
        )
        subject_data.append(np.load(file_name))  # shape: (x, z, z, t)
    
    subject_concatenated_data = np.concatenate(subject_data, axis=-1)
    rest_list_train.append(subject_concatenated_data)  
    
for subj in range(1, 3):  # Update range if you have more subjects
    subject_data = []
    for run in run_resting_list:
        file_name = os.path.join(
            nsd_numpy_dir, 
            f"subj{subj:02d}_timeseries_session{sess_test:02d}_run{run:02d}_MNI{res}mm_masked.npy"
        )
        print(file_name)
        subject_data.append(np.load(file_name))  # shape: (x, z, z, t)
    
    subject_concatenated_data = np.concatenate(subject_data, axis=-1)
    rest_list_test.append(subject_concatenated_data)  


brain_mask = datasets.load_mni152_brain_mask(resolution=res).get_fdata()
atlas = np.load(os.path.join(template_dir,"harvard_oxford_atlas_5mm.npy"))

#%% 
# HYPERALIGNMENT - ALL AT ONCE ##
reference = 0
preprocess_mode="CHA"

aligner = SL_HyperAlign(rest_list_train, reference=reference, stride=1, radius=2, hyp_mode="parcellation", brain_mask=brain_mask)
aligner.preprocess_inputs_CHA(normalize_method="zscore", atlas=atlas)
results = aligner.align(cal_perf_metric=True)

#%%
#### CHECK WITHIN TRAINING DATA #####
data_bef = aligner.preprocessed_data_list
data_aft = results['aligned_data_list']

# ISC before and after alignment
isc_before = [np.corrcoef(data_bef[0][i, :], data_bef[1][i, :])[0,1]
              for i in range(data_bef[0].shape[0])]

isc_after= [np.corrcoef(data_aft[0][i, :], data_aft[1][i, :])[0,1]
              for i in range(data_aft[0].shape[0])]

plt.figure(figsize=(10, 6))
plt.scatter(isc_before, isc_after, label='Before vs After', color='purple', marker='o', s=1)
# plt.plot([min(isc_before), max(isc_before)], [min(isc_before), max(isc_before)], color='red', linestyle='--')
plt.title('ISC Before vs ISC After Alignment')
plt.xlabel('ISC Before')
plt.ylabel('ISC After')

plt.legend()
plt.show()

print("Mean ISC before: ", np.mean(isc_before))
print("Mean ISC after: ", np.mean(isc_after))

#%%

###### CROSS-VALIDATION ##### 
preprocessed_test_data = HyperAlign(rest_list_test, reference=reference, hyp_mode="parcellation", brain_mask=brain_mask).preprocess_inputs_CHA(normalize_method="zscore", atlas=atlas)
transmat = results['transformation_matrices']

aligned_data_list_test = [preprocessed_test_data[subj] @ transmat[subj] for subj in range(len(transmat))]

############
# ISC before and after alignment

data_bef = preprocessed_test_data
data_aft = aligned_data_list_test

num_rows = preprocessed_test_data[0].shape[0]
isc_before = [np.corrcoef(data_bef[0][i, :], data_bef[1][i, :])[0,1]
              for i in range(num_rows)]

isc_after= [np.corrcoef(data_aft[0][i, :], data_aft[1][i, :])[0,1]
              for i in range(num_rows)]

plt.figure(figsize=(10, 6))
plt.scatter(isc_before, isc_after, label='Before vs After', color='purple', marker='o', s=1)
plt.plot([min(isc_before), max(isc_before)], [min(isc_before), max(isc_before)], color='red', linestyle='--')
plt.title('ISC Before vs ISC After Alignment')
plt.xlabel('ISC Before')
plt.ylabel('ISC After')

plt.legend()
plt.show()

print("Mean ISC before", np.mean(isc_before))
print("Mean ISC after", np.mean(isc_after))


#%%
##### SEARCHLIGHT ####

results_sl = aligner.sl_align(cal_perf_metric=True, preprocess_mode="CHA", output_dir=test_dir) 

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
###### CROSS-VALIDATION ##### 
transmat = results_sl['transformation_matrices']

aligned_data_list_test = [preprocessed_test_data[subj] @ transmat[subj] for subj in range(len(transmat))]

############
# ISC before and after alignment

data_bef = preprocessed_test_data
data_aft = aligned_data_list_test

num_rows = preprocessed_test_data[0].shape[0]
isc_before = [np.corrcoef(data_bef[0][i, :], data_bef[1][i, :])[0,1]
              for i in range(num_rows)]

isc_after= [np.corrcoef(data_aft[0][i, :], data_aft[1][i, :])[0,1]
              for i in range(num_rows)]

plt.figure(figsize=(10, 6))
plt.scatter(isc_before, isc_after, label='Before vs After', color='purple', marker='o', s=1)
plt.plot([min(isc_before), max(isc_before)], [min(isc_before), max(isc_before)], color='red', linestyle='--')
plt.title('ISC Before vs ISC After Alignment')
plt.xlabel('ISC Before')
plt.ylabel('ISC After')

plt.legend()
plt.show()

print("Mean ISC before", np.mean(isc_before))
print("Mean ISC after", np.mean(isc_after))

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