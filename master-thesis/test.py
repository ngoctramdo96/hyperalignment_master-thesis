#%%
import numpy as np
import os
# base_path = "D:/nsd_tram/natural-scenes-dataset" #if use WindowPC
base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset" #if use LaptopLinux
nsd_timeseries_nuisance = os.path.join(base_path, "nsddata_timeseries","ppdata")

motion_regs = np.loadtxt(os.path.join(nsd_timeseries_nuisance, 
                                    '01',
                                    'func1mm', 'motion', 
                                    'motion_session21_run1.tsv'))

print(motion_regs)