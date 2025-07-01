#%%
import numpy as np
np.float=float
from nilearn import datasets, image

import nibabel as nib
import pandas as pd
import os
#%%

### 5mm ###
# --- Define paths ---
# base_path = "D:/nsd_tram/natural-scenes-dataset"
base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset"
template_dir = os.path.join(base_path, "nsddata", "templates")
# base_path = "C:/Users/Ngoc Tram Do/HESSENBOX/Tram project (Hamidreza Jamalabadi)"
# os.makedirs(template_dir, exist_ok=True)



# --- Load cortical and subcortical maxprob atlases ---
cort = datasets.fetch_atlas_harvard_oxford('cort-maxprob-thr25-2mm')
sub = datasets.fetch_atlas_harvard_oxford('sub-maxprob-thr25-2mm')

cort_data = cort.maps.get_fdata()
sub_data = sub.maps.get_fdata()

# --- Remap subcortical labels to follow cortical labels sequentially ---
max_cort_label = int(np.max(cort_data))
sub_offset = max_cort_label
sub_data_relabel = np.zeros_like(sub_data)

unique_sub = np.unique(sub_data)[1:]  # skip 0 (background)
for i, val in enumerate(unique_sub, start=1):  # skip label 0
    sub_data_relabel[sub_data == val] = sub_offset + i

# --- Combine: cortical has priority in overlap ---
combined_data = np.where(cort_data > 0, cort_data, sub_data_relabel)
combined_img = nib.Nifti1Image(combined_data, affine=cort.maps.affine)

#%%
# --- Resample to 5mm using nearest neighbor ---
mni_5mm = datasets.load_mni152_template(resolution=5)
resampled_img = image.resample_to_img(combined_img, mni_5mm, interpolation='nearest')

# --- Build final label list ---
final_labels = cort.labels
for i, name in enumerate(sub.labels[1:], start=1):  # skip 'Background'
    final_labels.append(name)

# --- Print surviving labels ---
resampled_data = resampled_img.get_fdata()
unique_labels = np.unique(resampled_data).astype(int)

print("Labels present in 5mm combined atlas:")
for idx in unique_labels:
    if idx == 0:
        continue
    label = final_labels[idx] if idx < len(final_labels) else "[Unknown]"
    print(f"{idx}: {label}")

# --- Plot ---
import matplotlib.pyplot as plt

# Create figure and axis objects
fig, ax = plt.subplots(1, 2, figsize=(12, 6))

# Plot the first image
im1 = ax[0].imshow(combined_data[:, :, 45])
ax[0].set_title('Combined Image')

# Plot the second image
im2 = ax[1].imshow(resampled_data[:, :, 20])
ax[1].set_title('Resampled Image')

# Add a shared colorbar for both images
fig.colorbar(im2, ax=ax, orientation='horizontal', fraction=0.02, pad=0.1)

# Show the plot
plt.tight_layout()
plt.show()

# --- Save combined resampled image ---
path = os.path.join(template_dir, "harvard_oxford_atlas_5mm.nii.gz")
resampled_img.to_filename(path)

path = os.path.join(template_dir, "harvard_oxford_atlas_5mm.npy")
np.save(path, resampled_data)

path = os.path.join(template_dir, 'final_labels.tsv')
pd.DataFrame(final_labels, columns=['Label']).to_csv(path, index=False, header=True, sep='\t')



#%%%
# ### 1mm ###
#  # --- Load cortical and subcortical maxprob atlases ---
# cort = datasets.fetch_atlas_harvard_oxford('cort-maxprob-thr25-1mm')
# sub = datasets.fetch_atlas_harvard_oxford('sub-maxprob-thr25-1mm')

# cort_data = cort.maps.get_fdata()
# sub_data = sub.maps.get_fdata()

# # --- Remap subcortical labels to follow cortical labels sequentially ---
# max_cort_label = int(np.max(cort_data))
# sub_offset = max_cort_label
# sub_data_relabel = np.zeros_like(sub_data)

# unique_sub = np.unique(sub_data)[1:]  # skip 0 (background)
# for i, val in enumerate(unique_sub, start=1):  # skip label 0
#     sub_data_relabel[sub_data == val] = sub_offset + i

# # --- Combine: cortical has priority in overlap ---
# combined_data = np.where(cort_data > 0, cort_data, sub_data_relabel)
# combined_img = nib.Nifti1Image(combined_data, affine=cort.maps.affine)

# #%%
# # --- Resample using nearest neighbor ---
# # mni = datasets.load_mni152_template(resolution=1)
# base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset"
# template_dir = os.path.join(base_path, "nsddata", "templates")
# mni = nib.load(os.path.join(template_dir, "MNI152_T1_1mm.nii.gz")) # fsl

# resampled_img = image.resample_to_img(combined_img, mni, interpolation='nearest')

# # --- Build final label list ---
# final_labels = cort.labels
# for i, name in enumerate(sub.labels[1:], start=1):  # skip 'Background'
#     final_labels.append(name)

# # --- Print surviving labels ---
# resampled_data = resampled_img.get_fdata()
# unique_labels = np.unique(resampled_data).astype(int)

# print("Labels present in combined atlas:")
# for idx in unique_labels:
#     if idx == 0:
#         continue
#     label = final_labels[idx] if idx < len(final_labels) else "[Unknown]"
#     print(f"{idx}: {label}")

# # --- Plot ---
# import matplotlib.pyplot as plt

# # Create figure and axis objects
# fig, ax = plt.subplots(1, 2, figsize=(12, 6))

# # Plot the first image
# im1 = ax[0].imshow(combined_data[:, :, 45])
# ax[0].set_title('Combined Image')

# # Plot the second image
# im2 = ax[1].imshow(resampled_data[:, :, 20])
# ax[1].set_title('Resampled Image')

# # Add a shared colorbar for both images
# fig.colorbar(im2, ax=ax, orientation='horizontal', fraction=0.02, pad=0.1)

# # Show the plot
# plt.tight_layout()
# plt.show()

# #%%
# # --- Save combined resampled image ---
# path = os.path.join(template_dir, "harvard_oxford_atlas_1mm_fsl.nii.gz")
# resampled_img.to_filename(path)

# path = os.path.join(template_dir, "harvard_oxford_atlas_1mm_fsl.npy")
# np.save(path, resampled_data)

# path = os.path.join(template_dir, 'final_labels.tsv')
# pd.DataFrame(final_labels, columns=['Label']).to_csv(path, index=False, header=True, sep='\t')

#%%