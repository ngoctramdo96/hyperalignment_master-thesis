'''
This script normalizes data to an MNI template using tools provided by NSD authors
Only apply for timeseries (in this case only resting state data)
NOTE: Not apply to betas data since we use betas data which were already normalized to MNI1mm by NSD authors
'''

#%%
# LOAD PACKAGES

import os
import numpy as np
np.float = float 

from nsdcode.nsd_mapdata import NSDmapdata
from nsdcode.nsd_datalocation import nsd_datalocation
from nsdcode.nsd_output import nsd_write_fs
from nsdcode.utils import makeimagestack

#%%
# INITIATE NSDmapdata

# base_path = "D:/nsd_tram/natural-scenes-dataset" #if use WindowPC
base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset" #if use LaptopLinux

nsd = NSDmapdata(base_path)
nsd_dir = nsd_datalocation(base_path=base_path)
nsd_timeseries = nsd_datalocation(base_path=base_path, dir0='timeseries')

#%%
# RUN MAPPING FROM func1mm TO MNI1mmRun map from func1mm to MNI1mm

subjects = range(1, 4)
runs = [1,14]            # 1 and  14 are resting state, the others are task 
sessions = range(21, 31) # include session 21 to 30 where all participants have resting-state data

for subj in subjects:
    for session in sessions:
        for run in runs:
            sourcedata = f'{nsd_timeseries}/ppdata/subj{subj:02d}/func1mm/timeseries/timeseries_session{session:02d}_run{run:02d}.nii.gz' 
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
                outputfile=f'{base_path}/nsddata_timeseries_MNI/subj{subj:02d}_timeseries_session{session:02d}_run{run:02d}-{sourcespace}-to-{targetspace}-{interpmethod}.nii.gz')

#%%