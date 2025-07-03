
#%%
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
sess = 21
run_train = 1
run_test = 14
subject_list = range(2)

# load resting data in numpy format
train_data = [nib.load(
        os.path.join(input_path, 
                     f"subj{subject+1:02d}_timeseries_session{sess:02d}_run{run_train:02d}_prep.nii.gz")
                     ).get_fdata() for subject in subject_list]

brain_mask = datasets.load_mni152_brain_mask(resolution=5).get_fdata()
atlas = np.load(os.path.join(template_dir,"harvard_oxford_atlas_5mm.npy"))

#%% 
### ALIGNMENT FOR RESTING DATA ###
reference = 0
hyp_mode = "parcellation"
stride = 2000
radius = 100
normalize_method = "zscore"
svd_mode = "truncated"
svd_components = 30
isc = "old"

test_dir_name = "test_HA_39centers_randomizedSVD_noFisher_oldISC"
test_dir = os.path.join(base_path, test_dir_name)

aligner = SL_HyperAlign(train_data,
                        reference=reference, 
                        hyp_mode=hyp_mode,
                        stride=stride,
                        radius=radius,
                        brain_mask=brain_mask, 
                        atlas=atlas)
aligner.preprocess_inputs_CHA(normalize_method=normalize_method)


#%%
##### CHECK WITHIN TRAINING DATA L#####

# Load the file
data_aft_train = []

for i in range(2):
    file_path = os.path.join(test_dir, f'aligned_subj{i+1:02d}_parcellation_refsubj01.h5')
    with h5py.File(file_path, 'r') as f:
        # print("Keys: %s" % f.keys())
        data_aft_train.append(f['aligned_data'][:])

data_bef_train = aligner.preprocessed_data_list

#%%
isc_before = calculate_isc(data_bef_train, isc_type="row", ref_subject = reference, fisher_z=False)
isc_after = calculate_isc(data_aft_train, isc_type="row", ref_subject = reference, fisher_z=False)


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
transmat = []
for i in range(2):
    file_path = os.path.join(test_dir, f'transmat_subj{i+1:02d}_parcellation_refsubj01.h5')
    with h5py.File(file_path, 'r') as f:
        # print("Keys: %s" % f.keys())
        transmat.append(f['transmat'][:])

test_data = [nib.load(
        os.path.join(input_path, 
                     f"subj{subject+1:02d}_timeseries_session{sess:02d}_run{run_test:02d}_prep.nii.gz")
                     ).get_fdata() for subject in subject_list]

preprocessed_test_data = HyperAlign(test_data, 
                                    reference=reference, 
                                    hyp_mode=hyp_mode, 
                                    brain_mask=brain_mask,
                                    atlas=atlas).preprocess_inputs_CHA(normalize_method=normalize_method)

aligned_data_list_test = [preprocessed_test_data[subj] @ transmat[subj] for subj in range(len(transmat))]

#%%
############
# ISC before and after alignment
data_bef_test = preprocessed_test_data
data_aft_test = aligned_data_list_test

isc_before = calculate_isc(data_bef_test, isc_type="row", ref_subject = reference, fisher_z=False)
isc_after = calculate_isc(data_aft_test, isc_type="row", ref_subject = reference, fisher_z=False)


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
    isc_train_test = calculate_isc([data_bef_train[subject], data_bef_test[subject]], isc_type="row")
    print(f"ISC between train and test data of subject {subject}: ", isc_train_test)

#%%