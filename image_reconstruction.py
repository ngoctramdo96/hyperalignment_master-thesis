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




#### TEST ####
# import numpy as np
# data_4D = np.random.rand(2, 2, 3, 2)  # Example 4D data
# reshaped_data = data_4D.reshape(-1, 2).T

# brain_mask = np.ones(shape=(2,2,3))
# brain_mask[0, 0, 0] = 0
# brain_mask[1, 0, 1] = 0
# brain_mask_flattened = brain_mask.flatten()

# reshaped_data[:, np.where(brain_mask_flattened==0)]=0
# reshaped_data_no_zeros = reshaped_data[:, ~np.all(reshaped_data == 0, axis=0)]
# reshaped_data_no_zeros.shape

# data_4D_reconstructed = reconstruct_img(reshaped_data_no_zeros, original_shape=data_4D.shape, affine=None,
#                     brain_mask=brain_mask, save_nifti=False, save_path=None)

# np.all(data_4D_reconstructed == data_4D)

