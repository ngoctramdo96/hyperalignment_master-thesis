#TEST FOR RUNNING HYPERALIGNMENT ON MRI DATA #
##############################################

#%%
# IMPORT PACKAGES #
################### 
import os 
from HyperAlign import * 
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

test_dir = os.path.join(base_path, "test_output")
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
fr = 20
to = 25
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

brain_mask = datasets.load_mni152_brain_mask(resolution=res).get_fdata()[fr:to, fr:to, fr:to]
atlas = np.load(os.path.join(template_dir,"harvard_oxford_atlas_5mm.npy"))[fr:to, fr:to, fr:to]

rest_list = [resting0, resting1]
task_list = [task0, task1]

#%% 
aligner = SL_HyperAlign(task_list, reference=0, radius=3, stride=1, brain_mask=brain_mask)
aligner.preprocess_inputs_RHA(normalize_method="zscore", hyp_mode="spatial")
results = aligner.sl_align(hyp_mode="spatial", preprocess_mode="RHA", output_dir=test_dir, correct_transmat="zscore", cal_perf_metric=True)

#%%
# NEED TO TEST ALL METHOD COMBI AND CHECK PERFORMANCE 
import matplotlib.pyplot as plt 
plt.plot(results['aligned_data_list'][0][:100, 30])
plt.plot(results['aligned_data_list'][1][:100, 30])

#%%
# something is off with the result when comparing with the non-OCC - check again 
plt.plot(results['initial_local_isc'])
plt.plot(results['final_local_isc'])