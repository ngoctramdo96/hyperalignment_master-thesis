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

#%%
# LOAD DATA #
#############
sess = 21
run_train = 1
run_test = 14
subject_list = range(3)

# load resting data in numpy format
train_data = [nib.load(
        os.path.join(input_path, 
                     f"subj{subject+1:02d}_timeseries_session{sess:02d}_run{run_train:02d}_prep.nii.gz")
                     ).get_fdata() for subject in subject_list]
test_data = [nib.load(
        os.path.join(input_path, 
                     f"subj{subject+1:02d}_timeseries_session{sess:02d}_run{run_test:02d}_prep.nii.gz")
                     ).get_fdata() for subject in subject_list]


brain_mask = datasets.load_mni152_brain_mask(resolution=5).get_fdata()
atlas = np.load(os.path.join(template_dir,"harvard_oxford_atlas_5mm.npy"))

#%% 
### ALIGNMENT FOR RESTING DATA ###
reference = "common"
hyp_mode = "parcellation"
stride = 200 
radius = 10 
normalize_method = "fisher_z"
svd_mode = "truncated"
svd_components = 30
isc = "new"

test_dir_name = f'test_hyp-{hyp_mode}_stride{stride}_radius{radius}_{normalize_method}_{svd_mode}svd-{svd_components}_{isc}isc'

test_dir = os.path.join(base_path, test_dir_name)
os.makedirs(os.path.join(test_dir, "task_derived"), exist_ok=True)
os.makedirs(os.path.join(test_dir, "resting_derived"), exist_ok=True)

aligner = SL_HyperAlign(train_data,
                        reference=reference, 
                        hyp_mode=hyp_mode,
                        stride=stride,
                        radius=radius,
                        brain_mask=brain_mask, 
                        atlas=atlas)

aligner.preprocess_inputs_CHA(normalize_method=normalize_method)
results = aligner.sl_align(cal_perf_metrics=True, output_dir=test_dir, 
                           svd_mode=svd_mode, svd_components=svd_components)

#%%
##### CHECK WITHIN TRAINING DATA L#####
data_bef_train = aligner.preprocessed_data_list
data_aft_train = results['aligned_data_list']

isc_before = calculate_isc(data_bef_train, isc_type="row", ref_subject = "common", fisher_z=True)
isc_after = calculate_isc(data_aft_train, isc_type="row", ref_subject = "common", fisher_z=True)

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
voxel_to_draw=np.random.randint(0, data_bef_train[0].shape[0], 3)

for v in voxel_to_draw:
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))

    ax[0].plot(data_bef_train[0][v, :])
    ax[0].plot(data_bef_train[1][v, :])
    ax[0].set_title("Preprocessed Data")

    ax[1].plot(data_aft_train[0][v, :])
    ax[1].plot(data_aft_train[1][v, :])
    ax[1].set_title("Aligned Data")

    # Show the plot
    plt.tight_layout()
    plt.show()
    
#%%
###### CROSS-VALIDATION
preprocessed_test_data = HyperAlign(test_data, 
                                    reference=reference, 
                                    hyp_mode="parcellation", 
                                    brain_mask=brain_mask,
                                    atlas=atlas).preprocess_inputs_CHA(normalize_method="zscore")
transmat = results['transformation_matrices']

aligned_data_list_test = [preprocessed_test_data[subj] @ transmat[subj] for subj in range(len(transmat))]

############
# ISC before and after alignment
data_bef_test = preprocessed_test_data
data_aft_test = aligned_data_list_test

isc_before = calculate_isc(data_bef_test, isc_type="row", ref_subject = "common", fisher_z=True)
isc_after = calculate_isc(data_aft_test, isc_type="row", ref_subject = "common", fisher_z=True)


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
# Check correlation between train and test
for subject in subject_list:
    isc_train_test = calculate_isc([train_data[subject], test_data[subject]], isc_type="row")
    print(f"ISC between train and test data of subject {subject}: ", isc_train_test)

#%%