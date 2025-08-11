#%%
#%%
# IMPORT PACKAGES #
################### 
import os 
from HyperAlign import * 
from nilearn import datasets
import nibabel as nib
import matplotlib.pyplot as plt

#%%
# DEFINE PATHS #
################

base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset"
input_path = os.path.join(base_path, "nsddata_preproc")
template_dir = os.path.join(base_path, "nsddata", "templates" )

#%%
# LOAD DATA, BRAIN MASK AND ATLAS #
###################################

# define data 
subjects = range(8)
sessions_train = [21,22]
sessions_test = [23,24,25]
runs_rest = [1, 14]

# load data  
train_data = []

for subject in subjects:
    runs_data = [
        nib.load(os.path.join(
            input_path,
            f"subj{subject+1:02d}_timeseries_session{session:02d}_run{run:02d}_5mm.nii.gz"
        )).get_fdata()
        for session in sessions_train
        for run in runs_rest
    ]
    
    subject_data = np.concatenate(runs_data, axis=-1)  # [x, y, z, t_total]
    train_data.append(np.array(subject_data))

train_data = np.stack(train_data)

brain_mask = np.array(datasets.load_mni152_brain_mask(resolution=5).get_fdata())
atlas = np.load(os.path.join(template_dir,"harvard_oxford_atlas_5mm.npy"))

#%% 
### ALIGNMENT ###
reference = "common"
hyp_mode = "parcellation"
stride = 2
radius = 1                      # Note: A radius of 1 yields a 3x3x3 cube, make sure less voxels in one sl that num of targets
normalize_method = "fisher_z"
svd_mode = "truncated"
svd_components = 10
svd_variance_threshold = 0.8

if svd_variance_threshold is not None:
    output_dir_name = f'resting_hyp-{hyp_mode}_stride{stride}_radius{radius}'
else:
    output_dir_name = f'resting_hyp-{hyp_mode}_stride{stride}_radius{radius}'

output_dir = os.path.join(base_path, output_dir_name)


aligner = SL_HyperAlign(train_data,
                        reference=reference, 
                        hyp_mode=hyp_mode,
                        stride=stride,
                        radius=radius,
                        brain_mask=brain_mask, 
                        atlas=atlas)

aligner.preprocess_inputs_CHA(normalize_method=normalize_method)

#%%
aligner.sl_align(output_dir=output_dir, svd_mode=svd_mode, 
                svd_components=svd_components, 
                svd_variance_threshold=svd_variance_threshold)


#%%
##### CHECK WITHIN TRAINING DATA L#####

# Load the file
data_aft_train = []
for i in subject_list:
    if reference == "common":
        reference_str = reference
    else:
        reference = f'{reference+1:02d}'
    
    file_path = os.path.join(output_dir, f'aligned_subj{i+1:02d}_{hyp_mode}_refsubj{reference_str}.h5')
    data_aft_train.append(load_h5py_data(file_path))

data_bef_train = aligner.preprocessed_data_list

#%%
if len(subject_list) > 2:
    isc_before = calculate_isc(data_bef_train, isc_type="row", ref_subject = reference, fisher_z=False)
    isc_after = calculate_isc(data_aft_train, isc_type="row", ref_subject = reference, fisher_z=False)
    title = f"ISC before and after between one subject and the reference: {reference}"
else:
    isc_before = calculate_matrix_correlation(data_bef_train[0], data_bef_train[1], mode="row")
    isc_after = calculate_matrix_correlation(data_aft_train[0], data_aft_train[1], mode="row")
    title = f"ISC before and after between 2 subjects"

plt.figure(figsize=(10, 6))
plt.scatter(isc_before, isc_after, label='Before vs After', color='purple', marker='o', s=1)
plt.plot([-1,1], [-1,1], color='red', linestyle='--')
plt.title(title)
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
for i in subject_list:
    if reference == "common":
        reference_str = reference
    else:
        reference = f'{reference+1:02d}'

    file_path = os.path.join(output_dir, f'transmat_subj{i+1:02d}_parcellation_refsubj{reference_str}.h5')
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

if len(subject_list) > 2:
    isc_before = calculate_isc(data_bef_test, isc_type="row", ref_subject = reference, fisher_z=False)
    isc_after = calculate_isc(data_aft_test, isc_type="row", ref_subject = reference, fisher_z=False)
    title = f"ISC before and after between one subject and the reference: {reference}"
else:
    isc_before = calculate_matrix_correlation(data_bef_test[0], data_bef_test[1], mode="row")
    isc_after = calculate_matrix_correlation(data_aft_test[0], data_aft_test[1], mode="row")
    title = f"ISC before and after between 2 subjects"


plt.figure(figsize=(10, 6))
plt.scatter(isc_before, isc_after, label='Before vs After', color='purple', marker='o', s=1)
plt.plot([-1,1], [-1,1], color='red', linestyle='--')
plt.title('ISC Before vs ISC After Alignment')
plt.xlabel('ISC Before')
plt.ylabel('ISC After')
plt.legend()
plt.show()

print("Mean ISC before", np.mean(isc_before))
print("Mean ISC after", np.mean(isc_after))

#%%
# Check correlation between train and test
all_isc = []
for subject in subject_list:
    isc_train_test = calculate_matrix_correlation(data_bef_train[subject], data_bef_test[subject], mode="row")
    all_isc.append(np.mean(isc_train_test))