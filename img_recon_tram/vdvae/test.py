#%%
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA
from PIL import Image
import torch
from torchvision.transforms import ToTensor, Resize, Compose, Normalize
import os


#%%
def encode_images_from_folder(folder_path, vae_encoder, device="cuda"):
    """
    Encode all images in a folder into VAE latents.

    Args:
        folder_path (str): Path to the folder containing images.
        vae_encoder: Pretrained VAE encoder.
        device (str): "cuda" or "cpu".

    Returns:
        np.ndarray: Latent vectors of shape (n_images, C, H, W)
        list: List of filenames corresponding to each latent
    """
    latents = []
    filenames = []
    preprocess = Compose([
        Resize((512, 512)),
        ToTensor(),
        Normalize([0.5]*3, [0.5]*3)
    ])
    
    # Get all image files in the folder (common extensions)
    valid_exts = [".jpg", ".jpeg", ".png", ".bmp"]
    all_files = sorted([f for f in os.listdir(folder_path) 
                        if os.path.splitext(f)[1].lower() in valid_exts])
    
    for f in all_files:
        img_path = os.path.join(folder_path, f)
        img = Image.open(img_path).convert("RGB")
        x = preprocess(img).unsqueeze(0).to(device)
        with torch.no_grad():
            z = vae_encoder.encode(x).latent_dist.mean
        latents.append(z.cpu().numpy().squeeze())
        filenames.append(f)
    
    latents = np.stack(latents, axis=0)
    return latents, filenames

def prepare_latents_for_regression(latents, n_pca_components=None):
    n, C, H, W = latents.shape
    lat_flat = latents.reshape(n, -1)
    if n_pca_components is not None and n_pca_components < lat_flat.shape[1]:
        pca = PCA(n_components=n_pca_components)
        lat_pca = pca.fit_transform(lat_flat)
        return lat_pca, pca
    else:
        return lat_flat, None

def fit_regression(common_fmri, latent_vec, alpha=1.0):
    reg = Ridge(alpha=alpha)
    reg.fit(common_fmri, latent_vec)
    return reg

def predict_and_decode(subjects_common_space, reg, pca, vae_decoder, device="cuda"):
    all_recons = []
    for subj_idx, subj_data in enumerate(subjects_common_space):
        y_pred = reg.predict(subj_data)
        if pca is not None:
            y_pred = pca.inverse_transform(y_pred)
        n_images = y_pred.shape[0]
        latent_shape = (4, 64, 64)
        y_pred = y_pred.reshape(n_images, *latent_shape)
        decoded_images = []
        for z in y_pred:
            z_t = torch.from_numpy(z).unsqueeze(0).to(device).float()
            with torch.no_grad():
                x_recon = vae_decoder.decode(z_t).sample
            x_recon = (x_recon / 2 + 0.5).clamp(0,1)
            img = (x_recon.squeeze().permute(1,2,0).cpu().numpy() * 255).astype(np.uint8)
            decoded_images.append(Image.fromarray(img))
        all_recons.append(decoded_images)
    return all_recons

#%%
# Usage Example

# Imports
import torch
from diffusers import AutoencoderKL  # VAE from Stable Diffusion
from encode_images import encode_images_from_folder  # assuming you saved the function in encode_images.py

# Set device
device = "cuda" if torch.cuda.is_available() else "cpu"

# 1) Load pretrained VAE encoder (Stable Diffusion VAE)
vae = AutoencoderKL.from_pretrained(
    "runwayml/stable-diffusion-v1-5", subfolder="vae"
).to(device)

# 2) Set the folder containing your 86 NSD images
image_folder = "/path/to/your/images"

# 3) Encode all images into latent space
latents = encode_images_from_folder(image_folder, vae_encoder=vae, device=device)

# 4) Check the result
print("Latents shape:", latents.shape)
# Example output: Latents shape: (86, 4, 64, 64)

# Now `latents` can be used for regression with your fMRI data
