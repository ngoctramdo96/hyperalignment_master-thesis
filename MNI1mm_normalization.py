#%%
# LOAD PACKAGES 
import os
import numpy as np
np.float = float
np.int = int
np.bool = bool

import nibabel as nib
import matplotlib.pyplot as plt
from nsdcode.nsd_mapdata import NSDmapdata
from nsdcode.nsd_datalocation import nsd_datalocation
from nsdcode.nsd_output import nsd_write_fs
from nsdcode.utils import makeimagestack

#%%
# Initiate NSDmapdata
# base_path = "D:/nsd_tram/natural-scenes-dataset"
base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset"

nsd = NSDmapdata(base_path)
nsd_dir = nsd_datalocation(base_path=base_path)
nsd_timeseries = nsd_datalocation(base_path=base_path, dir0='timeseries')

#%%
# Run map from func1mm to MNI1mm
subjects = [1,2]
runs = range(4, 14)        #1 and 14 are resting state, the others are task 
sess = 21

for subj in subjects:
    for run in runs:
        sourcedata = f'{nsd_timeseries}/ppdata/subj{subj:02d}/func1mm/timeseries/timeseries_session{sess}_run{run:02d}.nii.gz' 
        sourcespace = 'func1pt0'
        targetspace = 'MNI'
        interpmethod = 'cubic'
        nsd.fit(
            subj,
            sourcespace,
            targetspace,
            sourcedata,
            interptype=interpmethod,
            badval=0,
            outputfile=f'{base_path}/nsddata_timeseries_MNInormalized/subj{subj:02d}_timeseries_session{sess}_run{run:02d}-{sourcespace}-to-{targetspace}-{interpmethod}.nii.gz')

#%%
# try plotting some part of the large result file 
# import nibabel as nib
# from nilearn import plotting
# target_data = nib.load("C:/Users/Ngoc Tram Do/Desktop/Neuro Master/WS24-25/alignment_rfmri/test-func1pt8-MNI-cubic.nii.gz")

# slice_target = target_data.slicer[:, :, 150:155, 100].get_fdata()
# plt.imshow(slice_target[:, :, 0])
# #%%
# source_data = nib.load(f"{base_path}/nsddata_timeseries/subj01/timeseries_session21_run02.nii.gz")

# slice_source = target_data.slicer[:, :, 150:155, 100].get_fdata()
# plt.imshow(slice_source[:, :, 0])

#%% 
# Test the same transformation as in tutorial 
# sourcedata = f'{nsd_dir}/ppdata/subj{subj:02d}/func1pt8mm/mean_session21.nii.gz' 
# sourcespace = 'func1pt8'
# targetspace = 'MNI'
# interpmethod = 'cubic'
# targetdata=nsd.fit(
#     subj,
#     sourcespace,
#     targetspace,
#     sourcedata,
#     interptype=interpmethod,
#     badval=0,
#     outputfile=f'test-mean-{sourcespace}-{targetspace}-{interpmethod}.nii.gz')