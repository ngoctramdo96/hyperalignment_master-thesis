#%%

# Let's define functions and load the data.
# Note: procrusted() and HyperAlign() function was adapted from python package HyperTools. 
# Source: https://github.com/ContextLab/hypertools

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.svm import SVC
from sklearn.model_selection import KFold
from sklearn.metrics import confusion_matrix
from sklearn.manifold import TSNE

def procrustes(source, target):
    def fit(source, target):
        datas = (source, target)

        ##-------------- STEP 1: Normalize ---------------##
        # ssqs = [np.sum(d**2, axis=0) for d in datas]
        # norms = [ np.sqrt(np.sum(ssq)) for ssq in ssqs ]
        # normed = [ data/norm for (data, norm) in zip(datas, norms) ]
        # source, target = normed
        
        ##------ STEP 2: Calculate optimal rotation ------##
        U, s, Vh = np.linalg.svd(np.dot(target.T, source),
                                 full_matrices=False)
        T = np.dot(Vh.T, U.T)

        ##---------------- STEP 3: Scaling ---------------##
        # ss = sum(s)
        # scale = ss * norms[1] / norms[0]
        # proj = scale * T
        proj = T
        
        return proj

    ##------------- STEP 4: Transformation -----------##
    proj = fit(source, target)
    return np.dot(source, proj)


def HyperAlign_tut(data):

    ##----------- STEP 1: MAKE TEMPLATE -----------##
    # make preliminary template from subject 1 and adjust it
    template = np.copy(data[0])
    for x in range(1, len(data)):
        next = procrustes(data[x], template/(x+1))
        template += next
    template /= len(data)

    ##-------- STEP 2: NEW COMMON TEMPLATE --------##
    # align each subj to the template from STEP 1
    new_template = np.zeros(template.shape)
    for x in range(0, len(data)):
        next = procrustes(data[x], template)
        new_template += next
    new_template /= len(data)

    ##---- STEP 3: HYPER-ALIGN TO NEW TEMPLATE ----##
    # align each subj to the Final template from STEP 2
    aligned = [np.zeros(new_template.shape)] * len(data)
    for x in range(0, len(data)):
        next = procrustes(data[x], new_template)
        aligned[x] = next

    # data > Template > aligned data
    return aligned

#%%

# DEFINE PATHS #
################
import os
from nilearn import datasets
from HyperAlign import * 

# base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset"
# base_path = "C:/Users/Ngoc Tram Do/HESSENBOX/Shakiba_Hyperalignment"

base_path =r"C:\Users\Tram\Desktop\data"
# base_path = r"D:\nsd_tram\natural-scenes-dataset"
nsd_numpy_dir = base_path
# template_dir = os.path.join(base_path, "nsddata", "templates" )
# nsd_numpy_dir = os.path.join(base_path, "nsddata_timeseries_numpy")
template_dir = os.getcwd()

test_dir = os.path.join(base_path, "test_other_HA")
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
to = 30

cross_val_cut = 50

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

task_list = [task0[:, :, :, :cross_val_cut], task1[:, :, :, :cross_val_cut]]
rest_list = [resting0[:, :, :, :cross_val_cut], resting1[:, :, :, :cross_val_cut]]

#%%
### ALIGNMENT ###
reference = 0

aligner = HyperAlign(task_list, reference=reference, hyp_mode="temporal", brain_mask=brain_mask)
aligner.preprocess_inputs_RHA(normalize_method="zscore")

results_me = aligner.align(cal_perf_metric=True)['aligned_data_list']
results_tut = HyperAlign_tut(aligner.preprocessed_data_list)
# results_neuroboros

import hypertools as hyp
# results_hypertools = hyp.align(aligner.preprocessed_data_list)

#%%
print("me")
data_bef = aligner.preprocessed_data_list
data_aft = results_me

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


#%%
%matplotlib inline
diff = results_me[0]-results_tut[0]
plt.plot(diff.flatten())

from sklearn.metrics import mean_squared_error

# Example usage:
mse_value = mean_squared_error(results_me[1], results_tut[1])
print(f"MSE: {mse_value}")

# mse_value = mean_squared_error(results_me[1], results_hypertools[1])
# print(f"MSE: {mse_value}")

# mse_value = mean_squared_error(results_tut[1], results_hypertools[1])
# print(f"MSE: {mse_value}")

#%%
from scipy.stats import pearsonr

# Flatten the images
image1_flat = results_tut[1].flatten()
image2_flat = results_me[1].flatten()

# Calculate Pearson correlation coefficient and p-value
correlation, p_value = pearsonr(image1_flat, image2_flat)

print(f"Pearson Correlation Coefficient: {correlation}")
print(f"P-value: {p_value}")

#%%