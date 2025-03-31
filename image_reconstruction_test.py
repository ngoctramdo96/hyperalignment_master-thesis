#%%
from nilearn import datasets
from hyperalign_image_reconstruction import * 
import numpy as np
import os 

# Load the MNI152 template at 5mm resolution
mni_template = datasets.load_mni152_brain_mask(resolution=5).get_fdata()

base_path = "D:/nsd_tram/natural-scenes-dataset"
nsd_numpy_dir = os.path.join(base_path, "nsddata_timeseries_numpy")

# Load the subject's time series data
subject_data = np.load(os.path.join(nsd_numpy_dir, 'subj01_timeseries_session21_run01_MNI5mm_masked.npy'))

# Print the shape of the loaded data to verify
print("Loaded subject data shape:", subject_data.shape)

#%%
# REMOVE VOXEL OUTSIDE OF THE BRAIN 



#%%
def reconstruct_img_4D(img_2D, img_4D, brain_mask_3D, save_nifti=False, save_path=None): # FIX ME: NEED TO TEST
    """
    Reconstruct a 4D image from 2D hyperaligned data.

    Args:
        img_2D (np.ndarray): 2D array of shape (timepoints, voxels).
        img_4D (np.ndarray): Original 4D image - only need to run nib.load, no need get_fdata()
        brain_mask_3D (np.ndarray): 3D brain mask indicating valid voxels if non-brain voxels are excluded from img_2D
        save_nifti (bool): Flag to save the reconstructed image as a NIfTI file.
        
    Returns:
        np.ndarray: Reconstructed 4D image.
    """
    # Initialize the full 2D image with non-brain voxels excluded previously 
    img_2D_full_shape = (np.prod(img_4D.shape[:-1]), img_4D.shape[-1])
    img_2D_full = np.zeros(img_2D_full_shape)
    
    brain_mask = brain_mask_3D.flatten()
    to_write_voxels = np.where(brain_mask == 1)[0]  # Get indices of valid voxels
    
    # Fill the full 2D image with the hyperaligned data
    for data_index, voxel_index in enumerate(to_write_voxels):
        img_2D_full[:, voxel_index] = img_2D[:, data_index]
    
    # Convert 2D to 4D
    img_4D_reconstructed = img_2D_full.T.reshape(img_4D.shape)
    
    if save_nifti:
        nifti_img = nib.Nifti1Image(img_4D_reconstructed, affine=img_4D.affine)
        nib.save(nifti_img, save_path)

    return img_4D_reconstructed  # Return the reconstructed 4D image


#%%


