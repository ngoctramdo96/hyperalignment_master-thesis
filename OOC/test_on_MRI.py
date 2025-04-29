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

test_dir = os.path.join(base_path, "test_output_OCC")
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

rest_list_train = [resting0[:cross_val_cut], resting1[:cross_val_cut]]
rest_list_test = [resting0[cross_val_cut:], resting1[cross_val_cut:]]
task_list = [task0, task1]

#%% 
### TEMPORAL ALIGNMENT FOR RESTING DATA ###

reference = 0
hyp_mode="temporal"
preprocess_mode="RHA"

aligner = SL_HyperAlign(rest_list_train, reference=reference, radius=3, stride=1, hyp_mode=hyp_mode, brain_mask=brain_mask)
aligner.preprocess_inputs_RHA(normalize_method="zscore")
results = aligner.sl_align(preprocess_mode=preprocess_mode, output_dir=test_dir, correct_transmat="zscore", cal_perf_metric=True)


#%%
##### CHECK WITHIN TRAINING DATA #####

## ISC 
import matplotlib.pyplot as plt
plt.plot(results['initial_local_isc'])
plt.plot(results['final_local_isc'])

print("Mean ISC before", np.mean(results['initial_local_isc']))
print("Mean ISC after", np.mean(results['final_local_isc']))

# Signal 
voxel_to_draw=20
fig, ax = plt.subplots(1, 2, figsize=(12, 6))

# First subplot (first two plots)
ax[0].plot(aligner.preprocessed_data_list[0][voxel_to_draw, :])
ax[0].plot(aligner.preprocessed_data_list[1][voxel_to_draw, :])
ax[0].set_title("Preprocessed Data")

# Second subplot (last two plots)
ax[1].plot(results['aligned_data'][0][voxel_to_draw, :])
ax[1].plot(results['aligned_data'][1][voxel_to_draw, :])
ax[1].set_title("Aligned Data")

# Show the plot
plt.tight_layout()
plt.show()

#%%

###### CROSS-VALIDATION ####
# Load transformation matrices from training data 
transmat = []

for subj in range(len(transmat)):
    subj_str = str(subj_str+1)
    if reference is not None:
        refsubj_str = reference+1
        refsubj_str = f"{refsubj_str:02d}"
    else:
        refsubj_str = "common"
        
    transmat_path = os.path.join(test_dir, "task_derived", 'transmat_subj{subj_str:02d}_{hyp_mode}_{preprocess_mode}_refsubj{refsubj_str}.h5')
    with h5py.File(transmat_path, 'r') as f:
        transmat.append(f['transmat'][()])

# preprare test data
test_data = SL_HyperAlign(rest_list_test, reference=reference, radius=3, stride=1, hyp_mode=hyp_mode, brain_mask=brain_mask).preprocess_inputs_RHA(normalize_method="zscore")
aligned_data_test = [test_data[subj] @ transmat[subj] for subj in range(len(transmat))]