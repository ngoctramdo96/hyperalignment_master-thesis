#%%

from brainsync_adapted import *
import numpy as np

#%% 

# fake data
sim = np.random.randint(0, 3, (4,3))

# normalize data
normed_signal, mean_vector, norm_vector = normalizeData(sim)



#%%