#TEST FOR RUNNING HYPERALIGNMENT ON MRI DATA #
##############################################

#%%
# IMPORT PACKAGES #
################### 
import os 
from HyperAlign import * 
from hyperalign_utils import *
from nilearn import datasets


#%%
# DEFINE PATHS #
################

# base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset"
# base_path = "C:/Users/Ngoc Tram Do/HESSENBOX/Shakiba_Hyperalignment"
base_path = r"D:\nsd_tram\natural-scenes-dataset"
nsd_numpy_dir = os.path.join(base_path, "nsddata_timeseries_numpy")
template_dir = os.path.join(base_path, "nsddata", "templates" )
# nsd_numpy_dir = os.path.join(base_path, "nsddata_timeseries_numpy")

test_dir = os.path.join(os.get.cwd(), "CMBB")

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
    )

task1 = np.load(
        os.path.join(nsd_numpy_dir, f"subj{subj1:02d}_timeseries_session{sess:02d}_run{run_task:02d}_MNI{res}mm_masked.npy")
    )

brain_mask = datasets.load_mni152_brain_mask(resolution=res).get_fdata()
atlas = np.load(os.path.join(template_dir,"harvard_oxford_atlas_5mm.npy"))

task_list_train = [task0[:, :, :, :cross_val_cut], task1[:, :, :, :cross_val_cut]]
task_list_test = [task0[:, :, :, cross_val_cut:300], task1[:, :, :, cross_val_cut:300]]
task_list = [task0, task1]

#%% 
### TEMPORAL ALIGNMENT FOR task DATA ###
reference = 0
preprocess_mode="RHA"

#spatial alignment 
aligner_spatial = SL_HyperAlign(task_list_train, reference=reference, radius=3, stride=1, hyp_mode="spatial", brain_mask=brain_mask)
aligner_spatial.preprocess_inputs_RHA(normalize_method="zscore")
results_spatial = aligner_spatial.sl_align(preprocess_mode=preprocess_mode, output_dir=test_dir, correct_transmat="zscore", cal_perf_metric=True)


#%%
##### CHECK WITHIN TRAINING DATA TEMPORAL#####
data_bef = aligner_spatial.preprocessed_data_list
data_aft = results_spatial['aligned_data_list']

## ISC - LOCAL 
import matplotlib.pyplot as plt
plt.plot(results_spatial['initial_local_isc'])
plt.plot(results_spatial['final_local_isc'])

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
plt.savefig("ISC_task_RHA_spatial_only.png")

#%%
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
##### CHECK WITHIN TRAINING DATA DOUBLE ALIGNMENT#####

data_bef = aligner_spatial.preprocessed_data_list
data_aft = results_spatial['aligned_data_list']
## ISC - LOCAL 
import matplotlib.pyplot as plt
plt.plot(results_spatial['initial_local_isc'])
plt.plot(results_spatial['final_local_isc'])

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