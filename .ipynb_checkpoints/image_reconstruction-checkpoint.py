import nibabel as nib
import numpy as np 
    
def reconstruct_img(data_2D, original_shape, affine,
                    brain_mask, save_nifti=False, save_path=None):
    """

    """
    # Initialize the full 2D image with non-brain voxels excluded previously
    x,y,z,t = original_shape
    data_2D_full = np.zeros(shape = (t, x*y*z))
    
    brain_mask = brain_mask.flatten()
    brain_voxels = np.where(brain_mask == 1)[0]  # Get indices of valid voxels
    
    # Fill the full 2D image with the hyperaligned data
    for data_index, voxel_index in enumerate(brain_voxels):
        data_2D_full[:, voxel_index] = data_2D[:, data_index]
    
    # Convert 2D to 4D
    reconstructed_img = data_2D_full.T.reshape(original_shape)
    
    if save_nifti:
        nifti_img = nib.Nifti1Image(reconstructed_img, affine=affine)
        nib.save(nifti_img, save_path)

    return reconstructed_img

