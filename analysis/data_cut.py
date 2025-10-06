#%%
##### LOAD PACKAGES and DEFINE PATHS + OTHER PARAMETERS #####
#############################################################
import os
from nilearn import datasets
import nibabel as nib
import numpy as np

# Base paths
base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset"  # if using LaptopLinux
save_base = "/media/tram/Elements/nsd_farbod/natural-scenes-dataset"

# Subjects and sessions
subjects = range(8)      # subj01 to subj08
sessions = range(21, 25) # session21 to session24
runs = range(1, 14)      


#%%
##### PROCESS DATA SUBSETS #####
start, end = 10, 15

for subj in subjects:
    for session in sessions:
        for run in runs:
            # Define file path
            input_path = os.path.join(
                base_path,
                "nsddata_timeseries", "ppdata", f"subj{subj+1:02d}",
                "func1mm", "timeseries",
                f"timeseries_session{session:02d}_run{run:02d}.nii.gz"
            )

            # Check if file exists
            if not os.path.exists(input_path):
                print(f"File not found: {input_path}")
                continue

            # Load image
            subj_img = nib.load(input_path)

            # Extract sub-volume (x, y, z, time)
            data = subj_img.get_fdata()
            reduced_data = data[start:end, start:end, start:end, :]

            # Create new Nifti image with same affine and header
            subj_img_reduced = nib.Nifti1Image(reduced_data, affine=subj_img.affine, header=subj_img.header)

            # Define save path
            save_path = os.path.join(
                save_base,
                "nsddata_timeseries", "ppdata", f"subj{subj+1:02d}",
                "func1mm", "timeseries",
                f"timeseries_session{session:02d}_run{run:02d}.nii.gz"
            )

            # create directories if missing
            os.makedirs(os.path.dirname(save_path), exist_ok=True)

            # Save file
            nib.save(subj_img_reduced, save_path)
            print(f"Saved reduced file: {save_path}")


#%%
# PROCESS ATLAS AND BRAIN MASK SUBSET 

# Load MNI templates
resolution = 5
mni_template = datasets.load_mni152_template(resolution=resolution)
mni_brain_mask = datasets.load_mni152_brain_mask(resolution=resolution)