#%%
from nilearn import datasets
from hyperalign_image_reconstruction import * 
import numpy as np
import os 

# Load the MNI152 template at 5mm resolution
mni_template = datasets.load_mni152_brain_mask(resolution=5).get_fdata()

base_path = "D:/nsd_tram/natural-scenes-dataset"
nsd_numpy_dir = os.path.join(base_path, "nsddata_timeseries_numpy")

# Load the subject's time series data
subject_data = np.load(os.path.join(nsd_numpy_dir, 'subj01_timeseries_session21_run01_MNI5mm_masked.npy'))

# Print the shape of the loaded data to verify
print("Loaded subject data shape:", subject_data.shape)

#%




#%%


