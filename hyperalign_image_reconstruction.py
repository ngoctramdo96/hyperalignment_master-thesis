#%%
import math
import nibabel as nib
import numpy as np 

#%%
def voxel_tracking(input, image_shape, conversion_type):
    """
    Convert between voxel indices and coordinates to track voxel location in anatomical space.
    
    Args:
        input (int or tuple): Voxel index or coordinate.
        image_shape (tuple): Shape of the brain volume (x, y, z).
        conversion_type (str): Type of conversion ("index_to_coord" or "coord_to_index").
        
    Returns:
        int or tuple: Converted voxel index or coordinate.
    """
    x_dim, y_dim, z_dim = image_shape[:3]
    
    if conversion_type == "index_to_coord":
        z = input % z_dim
        y = (input // z_dim) % y_dim
        x = input // (y_dim * z_dim)
        return (x, y, z)
    
    else:  # coord_to_index
        x, y, z = input
        return x * (y_dim * z_dim) + y * z_dim + z
    
def create_1D_brain_mask(brain_mask_2D): # FIX ME: NEED TO TEST
    """Converts a 2D brain mask to a 1D array.
    """
    return brain_mask_2D.flatten()
    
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
    
    brain_mask = create_1D_brain_mask(brain_mask_3D)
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
# #### TEST AREA ###
# import numpy as np
# data_4D = np.random.rand(2, 2, 2, 3)  # Example 4D data
# reshaped_data = data_4D.reshape(-1, 3).T  # Shape becomes (8, 3)
# image_shape = (2, 2, 2)  # Original image shape without the last dimension

# # Convert a voxel index back to (x, y, z)
# index = 5
# coords = voxel_tracking(index, image_shape, "index_to_coord")

# print(index, coords)
# print(data_4D[coords[0], coords[1], coords[2], :])
# print(reshaped_data[:, index])

# # Convert (x,y,z) to voxel index
# coords = (1, 0, 1)
# index = voxel_tracking(coords, image_shape, "icoord_to_index")

# print(index, coords)
# print(data_4D[coords[0], coords[1], coords[2], :])
# print(reshaped_data[:, index])

# # test 
# arr = np.array([[[10, 8, 4], 
#                 [3, 8, 9]],
#                [[1, 2, 4], 
#                 [3, 4, 7]]])

# reshaped = arr.reshape(-1).copy()
# flattened = arr.flatten()

# print(reshaped)
# print(flattened)

#%%