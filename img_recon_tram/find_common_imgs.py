#%%
from preproc_utils import *
import scipy

#%%
###### STEP 5 (only for task): EXTRACT NEURAL RESPONSE TO COMMON IMAGES ######
##############################################################################

# Code run based on assumption that task runs are always from 2 to 13 (true for session 21 to 25)
subjects = range(1,9)
sessions = range(21, 26)
runs = range(2, 14)

# Load experiment design 
# exp_des = scipy.io.loadmat(os.path.join(base_path, 'nsddata', 'experiments', 'nsd', 'nsd_expdesign.mat'))
exp_des = scipy.io.loadmat('nsd_expdesign.mat')

# Extract stimulus and common images
stimulus_indices_dict, common_images = extract_session_stimuli(
    exp_des, sessions, subjects, min_occurrences=2)

# Create training and test image dictionary
train_set, test_set = create_train_test_dict(
    stimulus_indices_dict, common_images, subjects)

# Create train and test sets
# nifti_folder = os.path.join(base_path, "nsddata_preproc")
# train_data, test_data = extract_data(train_set, test_set, nifti_folder, subjects, output_folder=nifti_folder)

#%%