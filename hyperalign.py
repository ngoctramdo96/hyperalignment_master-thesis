#%%
"""
for resting: connectivity matrix --> align, normalization where or not even nessesary - correlation is rang 0.1? 
for task: normalize --> align
"""

#%%
# LOAD PACKAGES 
import nibabel as nib 
import os

base_path = os.getcwd()

nds_dir = os.path.join(base_path, "natural-scenes-dataset", "nsddata_timeseries_normalized")

#%%
