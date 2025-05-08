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
base_path =r"C:\Users\Tram\Desktop\data"

# base_path = r"D:\nsd_tram\natural-scenes-dataset"
nsd_numpy_dir = base_path
# template_dir = os.path.join(base_path, "nsddata", "templates" )
# nsd_numpy_dir = os.path.join(base_path, "nsddata_timeseries_numpy")
template_dir = os.getcwd()

test_dir = os.path.join(base_path, "test_output_balancematrix_withinsl")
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
### ALIGNMENT FOR RESTING DATA ###
reference = 0
aligner = SL_HyperAlign(rest_list_train,
                        reference=reference, 
                        hyp_mode="parcellation",
                        stride=1,
                        radius=3,
                        brain_mask=brain_mask, 
                        atlas=atlas)
aligner.preprocess_inputs_CHA(normalize_method="zscore")
results = aligner.sl_align(cal_perf_metric=True, output_dir=test_dir)

#%%
### SPATIAL ALIGNMENT FOR RESTING DATA ###
# preprocessed_data_list = [data.T for data in results_temporal['aligned_data_list']] # change to shape timexvoxel 
# aligner_spatial = SL_HyperAlign(data_list=preprocessed_data_list, reference=reference, radius=3, stride=1, hyp_mode="spatial", brain_mask=brain_mask, image_shape=task_list[0].shape)
# results_spatial = aligner_spatial.sl_align(preprocess_mode=preprocess_mode, output_dir=test_dir, correct_transmat="zscore", cal_perf_metric=True)

#%%
##### CHECK WITHIN TRAINING DATA TEMPORAL#####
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
###### CROSS-VALIDATION WITHIN TEMPORAL 
preprocessed_test_data = HyperAlign(rest_list_test, reference=reference, hyp_mode="temporal", brain_mask=brain_mask).preprocess_inputs_RHA(normalize_method="zscore")
transmat = results_temporal['transformation_matrices']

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
##### CHECK WITHIN TRAINING DATA DOUBLE ALIGNMENT#####
data_bef = preprocessed_data_list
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
plt.plot([0, 1], [0, 1], color='red', linestyle='--')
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

#%%
##### CHECK WITH TEST DATA DOUBLE ALIGNMENT#####
transmat_spatial = []
# Open the HDF5 files for two subjects
for subj in range(2):
    subj_str = subj + 1  # Fix the subtraction of 1. You want '01', '02', etc.
    subj_file = os.path.join(test_dir, f"transmat_subj{subj_str:02d}_spatial_RHA_refsubj01.h5")
    
    with h5py.File(subj_file, 'r') as f:
        # Assuming 'transmat' is the dataset name in the HDF5 file
        transmat_spatial.append(f['transmat'][:])  # Load the data fully into memory

n_subject = 2 
preprocessed_test_data = HyperAlign(rest_list_test,                 # output shape voxelxtime
                                    reference=reference, 
                                    hyp_mode="temporal", 
                                    brain_mask=brain_mask).preprocess_inputs_RHA(normalize_method="zscore")

# temporal alignment 
transmat_temporal = results_temporal['transformation_matrices']
temporal_aligned_data_list = [preprocessed_test_data[subj] @ transmat_temporal[subj] for subj in range(n_subject)]
                                # output shape voxel x time 
# spatial_alignment
preprocessed_test_data = [data.T for data in temporal_aligned_data_list] # change to timexvoxel
double_aligned_data_list = [preprocessed_test_data[subj] @ transmat_spatial[subj] for subj in range(n_subject)]
                            # outout timexvoxel 
                            
#%%

############
# ISC before and after alignment
num_rows = preprocessed_test_data[0].shape[0] 
data_bef = preprocessed_test_data # shape voxelxtime 
data_aft = double_aligned_data_list # shape voxelxtime 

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
num_cols = preprocessed_test_data[0].shape[1] 
isc_before = [np.corrcoef(data_bef[0][:, i], data_bef[1][:, i])[0,1]
              for i in range(num_cols)]

isc_after= [np.corrcoef(data_aft[0][:, i], data_aft[1][:, i])[0,1]
              for i in range(num_cols)]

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
### TEST APPLYING THOSE TWO TRANSMAT ON TASK DATA ###

preprocessed_task_data = HyperAlign(task_list_train, reference=0, brain_mask=brain_mask, hyp_mode="temporal").preprocess_inputs_RHA()

temporal_aligned = [preprocessed_task_data[subj] @ transmat_temporal[subj] for subj in range(2)]
spatial_aligned = [temporal_aligned[subj].T @ transmat_spatial[subj] for subj in range(2)]

#%%
data_bef = [data.T for data in preprocessed_task_data]
data_aft = spatial_aligned

n_rows = data_bef[0].shape[0]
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

n_cols = data_bef[0].shape[1]
isc_before = [np.corrcoef(data_bef[0][:, i], data_bef[1][:, i])[0,1]
              for i in range(num_cols)]

isc_after= [np.corrcoef(data_aft[0][:, i], data_aft[1][:, i])[0,1]
              for i in range(num_cols)]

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
