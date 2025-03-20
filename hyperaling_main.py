#%%
import os 
import nibabel as nib
from hyperalign_searchlight import *
from hyperalign_procrustes import *
from hyperalign_visualization import *
from hyperalign_perfmetrics import *
# Check where warnings are coming from, if from conn_mat, it's ok since the nan or inf values are set to 0 later 
# import warnings
# warnings.filterwarnings("error")


#%%
##### PATH AND SETUP #####
#########################

base_path = "D:/nsd_tram/natural-scenes-dataset"
nsd_MNInorm_dir = os.path.join(base_path, "nsddata_timeseries_MNInormalized")

output_dir = os.path.join(base_path, "output")
os.makedirs(output_dir, exist_ok=True)

#%%
##### LOAD DATA #####
#####################

resolution = 5 
session = 21
run_resting = 1
run_task = 2
subj_list = [1,2]

resting_data = []
for subj in subj_list:
    resting_data.append(nib.load(
        os.path.join(nsd_MNInorm_dir, f"subj{subj:02d}_timeseries_session{session:02d}_run{run_resting:02d}-MNI{resolution}mm-masked.nii.gz")
    ))

task_data = []
for subj in subj_list:
    task_data.append(nib.load(
        os.path.join(nsd_MNInorm_dir, f"subj{subj:02d}_timeseries_session{session:02d}_run{run_task:02d}-MNI{resolution}mm-masked.nii.gz")
    ))

#%%
##### HYPERALIGNMENT 2 SUBJECTS #####
#################################################################

# apply RHA on task data
os.makedirs(os.path.join(output_dir, "RHA"), exist_ok=True)
RHA_results = searchlight_hyperalign(
    task_data,
    image_shape=task_data[0].shape, 
    radius=2,
    stride=3,
    hyp_method="RHA",
    iterations=3,
    normalize_method="euclidean",
    ref_subject=None, # common model
    output_dir=os.path.join(output_dir, "RHA"),
    correct_transmat="z-score",
    save_mem=True
)

# apply CHA on resting data
os.makedirs(os.path.join(output_dir, "CHA"), exist_ok=True)
CHA_results = searchlight_hyperalign(
    resting_data,
    image_shape=resting_data[0].shape, 
    radius=2,
    stride=3,
    hyp_method="CHA",
    iterations=3,
    normalize_method="euclidean",
    ref_subject=None, # common model
    output_dir=os.path.join(output_dir, "CHA"),
    correct_transmat="z-score",
    save_mem=True
)

#%%