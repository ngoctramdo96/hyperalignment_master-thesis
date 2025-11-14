#%%
import h5py
import numpy as np
from hyperalign_utils import *
from HyperAlign import *

# Open the .mat file
file = h5py.File('all_mean_FC.mat', 'r')
print(list(file.keys()))

# Load FC
group = file['meanFC_all']
print(list(group.keys()))  # lists datasets or subgroups inside

n_subject = 10
all_arrays = []
for i in list(group.keys())[:n_subject]: # only load first 10 for testing
    fc_mat = np.array(group[i])
    fc_mat = np.nan_to_num(fc_mat, nan=0.0)        # replace NaN with 0
    all_arrays.append(fc_mat)

#%%
# Preprocess data (optional)
# You already have the functional connectivity (FC) matrices, so additional preprocessing is optional.
# Normally, if I start from raw brain data (4D), my algorithm can preprocess it and compute FC automatically.
# Since you already have FC, the only extra preprocessing step would be applying the Fisher Z transformation.
# In my experience, applying Fisher Z doesn’t make a big difference, so you can choose to keep or skip it.


all_arrays = normalize(all_arrays, method="zscore", axis=0)

#%%
# Hyperalignment 
aligner = HyperAlign(data_list=None,
                     preprocessed_data_list=all_arrays,
                     reference = "common", #align all to the mean  
                     hyp_mode="parcellation")


results = aligner.align(
    svd_mode="full",             # Use full SVD for alignment
    svd_max_components=30,       # Keep at most 30 SVD components
    svd_variance_threshold=0.8   # Keep components that explain 80% of variance
)

#%%
print(results.keys())

aligned_FC = results['aligned_data_list']
perf_metrics = results['perf_metrics']

#%%
# quality check 
# isc should raise, disparity should reduce
print(np.mean(perf_metrics['initial_disparity']))
print(np.mean(perf_metrics['final_disparity']))

print(np.mean(perf_metrics['initial_isc']))
print(np.mean(perf_metrics['final_isc']))