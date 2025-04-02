import torch
import nibabel as nib
import numpy as np

def voxel_tracking(input, image_shape, conversion_type):
    """
    Convert between voxel indices and coordinates to track voxel location in anatomical space.
    PyTorch version.
    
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
        return [x, y, z]
    
    else:  # coord_to_index
        x, y, z = input
        return x * (y_dim * z_dim) + y * z_dim + z

def reconstruct_img_4D(img_2D, img_4D, brain_mask_3D, save_nifti=False, save_path=None):
    """
    Reconstruct a 4D image from 2D hyperaligned data using PyTorch.
    
    Args:
        img_2D (torch.Tensor): 2D tensor of shape (timepoints, voxels).
        img_4D (nibabel.Nifti1Image): Original 4D image - only need to run nib.load, no need get_fdata()
        brain_mask_3D (torch.Tensor): 3D brain mask indicating valid voxels if non-brain voxels are excluded from img_2D
        save_nifti (bool): Flag to save the reconstructed image as a NIfTI file.
        save_path (str): Path to save the NIfTI file if save_nifti is True.
        
    Returns:
        torch.Tensor: Reconstructed 4D image.
    """
    # Convert inputs to torch tensors if they aren't already
    if not isinstance(img_2D, torch.Tensor):
        img_2D = torch.from_numpy(img_2D)
    if not isinstance(brain_mask_3D, torch.Tensor):
        brain_mask_3D = torch.from_numpy(brain_mask_3D)
    
    # Initialize the full 2D image with non-brain voxels excluded previously 
    img_2D_full_shape = (np.prod(img_4D.shape[:-1]), img_4D.shape[-1])
    img_2D_full = torch.zeros(img_2D_full_shape, device=img_2D.device)
    
    brain_mask = brain_mask_3D.flatten()
    to_write_voxels = torch.where(brain_mask == 1)[0]  # Get indices of valid voxels
    
    # Fill the full 2D image with the hyperaligned data
    for data_index, voxel_index in enumerate(to_write_voxels):
        img_2D_full[:, voxel_index] = img_2D[:, data_index]
    
    # Convert 2D to 4D
    img_4D_reconstructed = img_2D_full.T.reshape(img_4D.shape)
    
    if save_nifti:
        # Convert to numpy for saving with nibabel
        nifti_img = nib.Nifti1Image(img_4D_reconstructed.cpu().numpy(), affine=img_4D.affine)
        nib.save(nifti_img, save_path)

    return img_4D_reconstructed

# Example usage:
if __name__ == "__main__":
    # Test with random data
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create test data
    data_4D = torch.randn(2, 2, 2, 3, device=device)  # Example 4D data
    brain_mask = torch.ones(2, 2, 2, device=device)  # Example brain mask
    
    # Test voxel tracking
    index = 5
    coords = voxel_tracking(index, data_4D.shape[:-1], "index_to_coord")
    print(f"Index {index} maps to coordinates {coords}")
    
    # Test reconstruction
    img_2D = data_4D.reshape(-1, 3).T
    reconstructed = reconstruct_img_4D(img_2D, data_4D, brain_mask)
    print(f"Reconstructed shape: {reconstructed.shape}") 