#%%
# IMPORT PACKAGES #
################### 
import os 
from HyperAlign import * 
from hyperalign_utils import *
from nilearn import datasets
import matplotlib.pyplot as plt
import nibabel as nib

#%%
# DEFINE PATHS #
################

base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset"
# base_path =r"C:\Users\Tram\Desktop\data"

input_path = os.path.join(base_path, "nsddata_preproc")
template_dir = os.path.join(base_path, "nsddata", "templates" )

test_dir = os.path.join(base_path, "test_hyperalignment")
os.makedirs(os.path.join(test_dir, "task_derived"), exist_ok=True)
os.makedirs(os.path.join(test_dir, "resting_derived"), exist_ok=True)

#%%
# LOAD DATA #
#############
sess = 21
run_resting_train = 1
run_task = 2
subj0 = 1
subj1 = 2

# load resting data in numpy format
resting_train_0 = nib.load(
        os.path.join(input_path, f"subj{subj0:02d}_timeseries_session{sess:02d}_run{run_resting_train:02d}_prep.nii.gz")
    )

resting_train_1= nib.load(
        os.path.join(input_path, f"subj{subj1:02d}_timeseries_session{sess:02d}_run{run_resting_train:02d}_prep.nii.gz")
    )


brain_mask = datasets.load_mni152_brain_mask(resolution=5).get_fdata()
atlas = np.load(os.path.join(template_dir,"harvard_oxford_atlas_5mm.npy"))

#%% 
### ALIGNMENT FOR RESTING DATA ###
reference = 0
aligner = SL_HyperAlign([resting_train_0, resting_train_1],
                        reference=reference, 
                        hyp_mode="parcellation",
                        stride=1,
                        radius=5,
                        brain_mask=brain_mask, 
                        atlas=atlas)
aligner.preprocess_inputs_CHA(normalize_method="zscore")
results = aligner.sl_align(cal_perf_metric=True, output_dir=test_dir)

#%%
##### CHECK WITHIN TRAINING DATA L#####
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

    ax[0].plot(data_bef[0][v, :])
    ax[0].plot(data_bef[1][v, :])
    ax[0].set_title("Preprocessed Data")

    ax[1].plot(data_aft[0][v, :])
    ax[1].plot(data_aft[1][v, :])
    ax[1].set_title("Aligned Data")

    # Show the plot
    plt.tight_layout()
    plt.show()
    
#%%
###### CROSS-VALIDATION
run_resting_test = 14
resting_test_0 = nib.load(
        os.path.join(input_path, f"subj{subj0:02d}_timeseries_session{sess:02d}_run{run_resting_test:02d}_prep.nii.gz")
    )

resting_test_1= nib.load(
        os.path.join(input_path, f"subj{subj1:02d}_timeseries_session{sess:02d}_run{run_resting_test:02d}_prep.nii.gz")
    )



preprocessed_test_data = HyperAlign([resting_test_0, resting_test_1], reference=reference, hyp_mode="temporal", brain_mask=brain_mask).preprocess_inputs_RHA(normalize_method="zscore")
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