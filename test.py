#%%
from nilearn import datasets
import numpy as np 

mni_mask = datasets.load_mni152_template(resolution=5).get_fdata()

# Calculate the number of zeros in the mask
num_zeros = np.sum(mni_mask == 0)

# Calculate the proportion of zeros in the mask
proportion_zeros = num_zeros / np.prod(mni_mask.shape)

print(f'Number of zeros in MNI mask: {num_zeros}')
print(f'Proportion of zeros in MNI mask: {proportion_zeros:.4f}')


#%%




#%%