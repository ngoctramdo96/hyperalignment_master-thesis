#%%
import os
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from nsdcode.nsd_mapdata import NSDmapdata
from nsdcode.nsd_datalocation import nsd_datalocation
from nsdcode.nsd_output import nsd_write_fs
from nsdcode.utils import makeimagestack

#%%
### try on one Niftti file first, then see if it works well with ITK 
subjix = 1
# base_path = os.path.join('/path', 'to', 'NSD')
base_path = "C:/Users/Ngoc Tram Do/Desktop/Neuro Master/WS24-25/alignment_rfmri/natural-scenes-dataset"

# initiate NSDmapdata
nsd = NSDmapdata(base_path)

nsd_dir = nsd_datalocation(base_path=base_path)
nsd_timeseries = nsd_datalocation(base_path=base_path, dir0='timeseries')

#%%
sourcedata = f'{nsd_timeseries}/subj{subjix:02d}/timeseries_session21_run01.nii.gz' 
sourcespace = 'func1pt8'
targetspace = 'MNI'
interpmethod = 'cubic'
targetdata=nsd.fit(
    subjix,
    sourcespace,
    targetspace,
    sourcedata,
    interptype=interpmethod,
    badval=0,
    outputfile=f'test-{sourcespace}-{targetspace}-{interpmethod}.nii.gz')

# plt.imshow(makeimagestack(targetdata))

#%%
import nibabel as nib
from nilearn import plotting, image
target_data = nib.load("C:/Users/Ngoc Tram Do/Desktop/Neuro Master/WS24-25/alignment_rfmri/test-func1pt8-MNI-cubic.nii.gz")

plotting.plot_img(image.index_img(target_data, slice), display_mode="ortho")

#%%