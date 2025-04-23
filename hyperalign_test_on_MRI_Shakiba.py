#TEST FOR RUNNING HYPERALIGNMENT ON MRI DATA #
##############################################

#%%
# IMPORT PACKAGES #
################### 

import os 
import nibabel as nib
from hyperalign_searchlight import *
from hyperalign_procrustes_Shakiba import *
from hyperalign_visualization import *
from hyperalign_perfmetrics import *
from nilearn import datasets
# Check where warnings are coming from, if from conn_mat, it's ok since the nan or inf values are set to 0 later 
# import warnings
# warnings.filterwarnings("error")

#%%
# DEFINE PATHS #
################

# base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset"
base_path = "C:/Users/Ngoc Tram Do/HESSENBOX/Shakiba_Hyperalignment"
nsd_numpy_dir = base_path
# nsd_numpy_dir = os.path.join(base_path, "nsddata_timeseries_numpy")

test_dir = os.path.join(base_path, "test_output")
os.makedirs(test_dir, exist_ok=True)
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
fr = 0
to = 20
# load resting data in numpy format
resting0 = np.load(
        os.path.join(nsd_numpy_dir, f"subj{subj0:02d}_timeseries_session{sess:02d}_run{run_resting:02d}_MNI{res}mm_masked.npy")
    )[fr:to, fr:to, fr:to, :]

resting1 = np.load(
        os.path.join(nsd_numpy_dir, f"subj{subj1:02d}_timeseries_session{sess:02d}_run{run_resting:02d}_MNI{res}mm_masked.npy")
    )[fr:to, fr:to, fr:to, :]

# load task data in numpy format
task0 = np.load(
    os.path.join(nsd_numpy_dir, f"subj{subj0:02d}_timeseries_session{sess:02d}_run{run_task:02d}_MNI{res}mm_masked.npy")
    )[fr:to, fr:to, fr:to, :]

task1 = np.load(
        os.path.join(nsd_numpy_dir, f"subj{subj1:02d}_timeseries_session{sess:02d}_run{run_task:02d}_MNI{res}mm_masked.npy")
    )[fr:to, fr:to, fr:to, :]

#%%
correct_transmat ="zscore"
ref_subject = 0
mni_5mm_mask = datasets.load_mni152_brain_mask(resolution=res).get_fdata()[fr:to, fr:to, fr:to]
stride = 1
radius = 3

#%%
# HYPERALIGNMENT #
##################

# hyperalign task data using task-derived transmat
# searchlight_hyperalign(
#     [task0, task1],
#     radius=radius,
#     stride=stride,
#     hyp_method="CHA",
#     ref_subject=ref_subject,
#     output_dir=os.path.join(test_dir, "task_derived"),
#     correct_transmat=correct_transmat,
#     brain_mask=mni_5mm_mask
# )

# hyperalign task data using resting-derived transmat
searchlight_hyperalign(
    [resting0, resting1],
    radius=radius,
    stride=stride,
    hyp_method="CHA",
    ref_subject=ref_subject,
    output_dir=os.path.join(test_dir, "resting_derived"),
    correct_transmat=correct_transmat,    
    brain_mask=mni_5mm_mask, 
    CHA_targets_creation=True, 
    atlas=None,
)

#%%
#################### CHECK RESULTS ####################
#######################################################

n_subjects = 2
subj_list = [0, 1]


resting_CHA_transmat = []
# task_CHA_transmat = []

for subj in subj_list:
    if ref_subject is not None:
        refsubj_str = ref_subject+1
        refsubj_str = f"{refsubj_str:02d}"
    else:
        refsubj_str = "common"
    # Load resting-derived transformation matrix
    resting_transmat_path = os.path.join(test_dir, "resting_derived", f"transmat_subj{subj+1:02d}_CHA_refsubj{refsubj_str}.h5")
    with h5py.File(resting_transmat_path, 'r') as f:
        resting_CHA_transmat.append(f['transmat'][()])
    
    # Load task-derived transformation matrix
    # task_transmat_path = os.path.join(test_dir, "task_derived", f"transmat_subj{subj+1:02d}_CHA_refsubj{refsubj_str}.h5")
    # with h5py.File(task_transmat_path, 'r') as f:
    #     task_CHA_transmat.append(f['transmat'][()])

#%%
## check results within each method
# normalized_data_task, aligned_data_task, common_model_task = hyperalign_whole_brain([task0, task1], 
#                                                                          task_CHA_transmat, 
#                                                                          brain_mask=mni_5mm_mask,
#                                                                          hyp_method = "CHA")

normalized_data_rest, aligned_data_rest, common_model_rest = hyperalign_whole_brain([resting0, resting1], 
                                                                         resting_CHA_transmat, 
                                                                         brain_mask=mni_5mm_mask,
                                                                         hyp_method = "CHA", 
                                                                         atlas=None)

#%%
mean_corr_feature_rest_bef = cal_isc(normalized_data_rest, isc_type="feature")[0,1]
mean_corr_feature_rest_aft = cal_isc(aligned_data_rest, isc_type="feature")[0,1]
mean_corr_tp_rest_bef = cal_isc(normalized_data_rest, isc_type="timepoint")[0,1]
mean_corr_tp_rest_aft = cal_isc(aligned_data_rest, isc_type="timepoint")[0,1]


print("Mean feature correlation between resting data before alignment: ", mean_corr_feature_rest_bef)
print("Mean feature correlation between resting data after alignment: ", mean_corr_feature_rest_aft)
print("Mean timepoint correlation between resting data before alignment: ", mean_corr_tp_rest_bef)
print("Mean timepoint correlation between resting data after alignment: ", mean_corr_tp_rest_aft)

#%%