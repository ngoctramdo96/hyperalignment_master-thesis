#%%
# IMPORT PACKAGES #
################### 
import os 
from HyperAlign import * 
from hyperalign_utils import *
from nilearn import datasets
import matplotlib.pyplot as plt

# DEFINE PATHS #
################

# base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset"
# base_path = "C:/Users/Ngoc Tram Do/HESSENBOX/Shakiba_Hyperalignment"
base_path = r"D:\nsd_tram\natural-scenes-dataset"
# nsd_numpy_dir = base_path
# template_dir = os.path.join(base_path, "nsddata", "templates" )
nsd_numpy_dir = os.path.join(base_path, "nsddata_timeseries_numpy")

#%%
# LOAD DATA #
#############
fr = 20
to = 30 

res = 1
sess = 21
run_resting_list = [1] #or 14 
rest_list = []

# Load data from both runs for each subject
for subj in range(1, 3):  # Update range if you have more subjects
    subject_data = []
    for run in run_resting_list:
        file_name = os.path.join(
            nsd_numpy_dir, 
            f"subj{subj:02d}_timeseries_session{sess:02d}_run{run:02d}_MNI{res}mm_masked.npy"
        )
        subject_data.append(np.load(file_name)[fr:to, fr:to, fr:to,:])  # shape: (x, y, z, t)
    
    subject_concatenated_data = np.concatenate(subject_data, axis=-1)
    rest_list.append(subject_concatenated_data)
    
print(rest_list[0].shape)
print(rest_list[1].shape)

#%%
isc_row = [np.corrcoef(rest_list[0][i,:], rest_list[1][i, :]) for i in rest_list[0].shape[0]]
isc_col = [np.corrcoef(rest_list[0][:,i], rest_list[1][:, i]) for i in rest_list[0].shape[1]]

print(isc_row, isc_col)
#%%