#%%
from brainsync_adapted import *
import numpy as np

#%% 

# fake data
ori = uniform.rvs(size=(10, 10))

# normalize data
normed_signal, mean_vector, norm_vector = normalizeData(ori)




