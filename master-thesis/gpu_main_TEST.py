#%%
# IMPORT PACKAGES #
################### 
import os 
from gpu_HyperAlign import * 
from gpu_hyperalign_utils import *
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
subject_list = range(3)

train_data = [nib.load(
        os.path.join(input_path, 
                     f"subj{subject+1:02d}_task_train.nii.gz")
                     ).get_fdata() for subject in subject_list]
train_data = cp.stack(cp.array(train_data))
brain_mask = cp.array(datasets.load_mni152_brain_mask(resolution=5).get_fdata())

#%% 
### ALIGNMENT ###
reference = "common"
hyp_mode = "spatial"
stride = 4000
radius = 20
normalize_method = "zscore"
svd_mode = "truncated"
svd_components = 10
svd_variance_threshold = None

aligner = HyperAlign(train_data,
                    reference=reference, 
                    hyp_mode=hyp_mode,
                    brain_mask=brain_mask)

gpu = aligner.preprocess_inputs_RHA(normalize_method=normalize_method, save=False).get()

#%%
from HyperAlign import * 
from hyperalign_utils import *

# load resting data in numpy format
train_data = [nib.load(
        os.path.join(input_path, 
                     f"subj{subject+1:02d}_task_train.nii.gz")
                     ).get_fdata() for subject in subject_list]

brain_mask = datasets.load_mni152_brain_mask(resolution=5).get_fdata()
aligner = HyperAlign(train_data,
                    reference=reference, 
                    hyp_mode=hyp_mode,
                    brain_mask=brain_mask)

cpu = np.array(aligner.preprocess_inputs_RHA(normalize_method=normalize_method, save=False))

#%%
np.allclose(gpu, cpu)
diff = cpu - gpu 
plt.plot(diff.flatten())
print(diff.min())
print(diff.max())

#%%
