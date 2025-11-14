#%%
from utils import *
import scipy
#%%

# Code run based on assumption that task runs are always from 2 to 13 (true for session 21 to 25)
subjects = range(1,9)
sessions = range(21, 26)
runs = range(2, 14)

# Load experiment design 
exp_des = scipy.io.loadmat('nsd_expdesign.mat')

# Extract stimulus and common images
stimulus_indices_dict, common_images = extract_session_stimuli(
    exp_des, sessions, subjects, min_occurrences=2)

#%%