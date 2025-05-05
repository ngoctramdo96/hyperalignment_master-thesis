#TEST FOR RUNNING HYPERALIGNMENT ON MRI DATA #
##############################################

#%%
# IMPORT PACKAGES #
################### 
import os 
from HyperAlign import * 
from hyperalign_utils import *
from nilearn import datasets
import matplotlib.pyplot as plt


#%%
# DEFINE PATHS #
################

# base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset"
# base_path = "C:/Users/Ngoc Tram Do/HESSENBOX/Shakiba_Hyperalignment"
base_path = r"D:\nsd_tram\natural-scenes-dataset"
nsd_numpy_dir = os.path.join(base_path, "nsddata_timeseries_numpy")
template_dir = os.path.join(base_path, "nsddata", "templates" )
# nsd_numpy_dir = os.path.join(base_path, "nsddata_timeseries_numpy")

test_dir = os.path.join(base_path, "CMBB_demo")

#%%
# LOAD DATA #
#############

res = 5 
sess = 21
run_task = 2
subj0 = 1
subj1 = 2

cross_val_cut = 150


# load task data in numpy format
task0 = np.load(
    os.path.join(nsd_numpy_dir, f"subj{subj0:02d}_timeseries_session{sess:02d}_run{run_task:02d}_MNI{res}mm_masked.npy")
    )#[fr:to, fr:to, fr:to, :]

task1 = np.load(
        os.path.join(nsd_numpy_dir, f"subj{subj1:02d}_timeseries_session{sess:02d}_run{run_task:02d}_MNI{res}mm_masked.npy")
    )#[fr:to, fr:to, fr:to, :]

brain_mask = datasets.load_mni152_brain_mask(resolution=res).get_fdata()#[fr:to, fr:to, fr:to]
atlas = np.load(os.path.join(template_dir,"harvard_oxford_atlas_5mm.npy"))#[fr:to, fr:to, fr:to]

task_list_train = [task0[:, :, :, :cross_val_cut], task1[:, :, :, :cross_val_cut]]
task_list_test = [task0[:, :, :, cross_val_cut:300], task1[:, :, :, cross_val_cut:300]]
task_list = [task0, task1]

#%% 
### SPATIAL ALIGNMENT FOR TASK DATA ###
reference = 0
preprocess_mode="RHA"

aligner = SL_HyperAlign(data_list=task_list_train, 
                        reference=reference, 
                        radius=3, 
                        stride=1, 
                        hyp_mode="spatial", 
                        brain_mask=brain_mask)

aligner.preprocess_inputs_RHA(normalize_method="zscore")
results = aligner.sl_align(preprocess_mode=preprocess_mode, output_dir=test_dir, correct_transmat="zscore", cal_perf_metric=True)

#%%
##### CHECK WITHIN TRAINING DATA #####
data_bef = aligner.preprocessed_data_list
data_aft = results['aligned_data_list']

# ISC before and after alignment
isc_before = [np.corrcoef(data_bef[0][i, :], data_bef[1][i, :])[0,1]
              for i in range(data_bef[0].shape[0])]

isc_after= [np.corrcoef(data_aft[0][i, :], data_aft[1][i, :])[0,1]
              for i in range(data_aft[0].shape[0])]

plt.figure(figsize=(10, 6))
plt.scatter(isc_before, isc_after, label='Before vs After', color='purple', marker='o', s=1)
plt.plot([0,1], [0,1], color='red', linestyle='--')
plt.title('ISC Before vs ISC After Alignment')
plt.xlabel('ISC Before')
plt.ylabel('ISC After')

plt.legend()
plt.show()

print("Mean ISC before: ", np.mean(isc_before))
print("Mean ISC after: ", np.mean(isc_after))

# Signal 
voxel_to_draw=np.random.randint(0, data_bef[0].shape[0], 3)

for v in voxel_to_draw:
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))

    # First subplot (first two plots)
    ax[0].plot(data_bef[0][v, :])
    ax[0].plot(data_bef[1][v, :])
    ax[0].set_title("Preprocessed Data")

    # Second subplot (last two plots)
    ax[1].plot(data_aft[0][v, :])
    ax[1].plot(data_aft[1][v, :])
    ax[1].set_title("Aligned Data")

    # Show the plot
    plt.tight_layout()
    plt.show()
    
#%%
###### CROSS-VALIDATION ####
data_bef = HyperAlign(task_list_test, 
                                    reference=reference, 
                                    hyp_mode="spatial", 
                                    brain_mask=brain_mask).preprocess_inputs_RHA(normalize_method="zscore")

transmat = results['transformation_matrices']

data_aft = [data_bef[subj] @ transmat[subj] for subj in range(len(transmat))]

############
# ISC before and after alignment

num_rows = data_bef[0].shape[0]
isc_before = [np.corrcoef(data_bef[0][i, :], data_bef[1][i, :])[0,1]
              for i in range(num_rows)]

isc_after= [np.corrcoef(data_aft[0][i, :], data_aft[1][i, :])[0,1]
              for i in range(num_rows)]

plt.figure(figsize=(10, 6))
plt.scatter(isc_before, isc_after, label='Before vs After', color='purple', marker='o', s=1)
plt.plot([0,1], [0,1], color='red', linestyle='--')
plt.title('ISC Before vs ISC After Alignment')
plt.xlabel('ISC Before')
plt.ylabel('ISC After')

plt.legend()
plt.show()

print("Mean ISC before", np.mean(isc_before))
print("Mean ISC after", np.mean(isc_after))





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

# base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset"
base_path = "C:/Users/Ngoc Tram Do/HESSENBOX/Shakiba_Hyperalignment"
# base_path = r"D:\nsd_tram\natural-scenes-dataset"
nsd_numpy_dir = base_path
# template_dir = os.path.join(base_path, "nsddata", "templates" )
# nsd_numpy_dir = os.path.join(base_path, "nsddata_timeseries_numpy")
template_dir = os.getcwd()

test_dir = os.path.join(base_path, "test_output_CMBB_connmat_new")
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
# fr = 20
# to = 25

cross_val_cut = 150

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

brain_mask = datasets.load_mni152_brain_mask(resolution=res).get_fdata()#[fr:to, fr:to, fr:to]
atlas = np.load(os.path.join(template_dir,"harvard_oxford_atlas_5mm.npy"))#[fr:to, fr:to, fr:to]

rest_list_train = [resting0[:, :, :, :cross_val_cut], resting1[:, :, :, :cross_val_cut]]
rest_list_test = [resting0[:, :, :, cross_val_cut:300], resting1[:, :, :, cross_val_cut:300]]

# task_list_train = [task0[:, :, :, :cross_val_cut], task1[:, :, :, :cross_val_cut]]
# task_list_rest = [task0[:, :, :, cross_val_cut:300], task1[:, :, :, cross_val_cut:300]]

#%% 

reference = 0
preprocess_mode="CHA"

aligner = SL_HyperAlign(rest_list_train, reference=reference, stride=1, radius = 2, hyp_mode="parcellation", brain_mask=brain_mask)
aligner.preprocess_inputs_CHA(normalize_method="zscore", atlas=atlas)
results = aligner.align(cal_perf_metric=True) # TESTING THIS OPTION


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
plt.plot([min(isc_before), max(isc_before)], [min(isc_before), max(isc_before)], color='red', linestyle='--')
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
plt.scatter(isc_before, isc_after, label='Before vs After', color='purple', marker='o', s=1)
plt.plot([min(isc_before), max(isc_before)], [min(isc_before), max(isc_before)], color='red', linestyle='--')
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
