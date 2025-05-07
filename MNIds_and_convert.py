#%%
from nilearn import datasets, image, masking
import nibabel as nib 
import numpy as np
import os

#%%
# DEFINE DOWNSAMPLING
base_path = "D:/nsd_tram/natural-scenes-dataset"
# base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset"

mni_normalization_dir = os.path.join(base_path, "nsddata_timeseries_MNInormalized")
nsd_numpy_dir = os.path.join(base_path, "nsddata_timeseries_numpy")
# nsd_tensor_dir = os.path.join(base_path, "nsddata_timeseries_tensor")

template_dir = os.path.join(base_path, "nsddata", "templates")

# res = 5
res = 1
sourcespace = "func1mm"
targetspace = f"MNI{res}mm"
interpmethod = "linear"

#%%
# SAVE TEMPLATE  FOR VISUALIZATION

# # load template 
# mni_1mm_template = nib.load(os.path.join(template_dir, "MNI152_T1_1mm.nii.gz"))
# mni_5mm_template = datasets.load_mni152_template(resolution=res)

# print(nib.aff2axcodes(mni_1mm_template.affine))
# print(nib.aff2axcodes(mni_5mm_template.affine))

# # flip mni5mm from RAS to LAS for saving (consistent with existing template by NSD author)
# mni_5mm_template_affine = mni_5mm_template.affine
# mni_5mm_template_affine[0, 0]*=-1
# mni_5mm_template_affine[0, 3]*=-1
# nib.save(mni_5mm_template, f'{template_dir}/MNI152_T1_{res}mm.nii.gz')


#%%
# LOAD TEMPLATE, MASK and DETERMINE INPUTS

if res == 1:
    mni_template = nib.load(os.path.join(template_dir, "MNI152_T1_1mm.nii.gz"))
else:
    mni_template = datasets.load_mni152_template(resolution=res)

if res == 1:
    mni_brain_mask = nib.load(os.path.join(template_dir, "MNI152_T1_1mm_brain_mask.nii.gz"))
else:
    mni_brain_mask = datasets.load_mni152_brain_mask(resolution=res)

subjects = [2]
runs = [1]         #1 and 14 are resting state, the others are task 
sess = 21

#%%

for subj in subjects:
    for run in runs:
        # load data 
        func1mm = nib.load(os.path.join(mni_normalization_dir, f"subj{subj:02d}_timeseries_session{sess:02d}_run{run:02d}-func1pt0-to-MNI-cubic.nii.gz"))
        print(subj)
        print(run)
        print(func1mm.affine)
        
        # resample
        func = image.resample_to_img(func1mm, mni_template, interpolation=interpmethod)

        # print(mni_5mm_template.affine)
        # print(mni_1mm_template.affine)
        print(mni_brain_mask.affine)
        print(func.affine)

        masked_data = masking.apply_mask(func, mni_brain_mask) # remove non-brain tissue 
        masked_img = masking.unmask(masked_data, mni_brain_mask) # change shape back to 4D
        
        # save downsampled data
        # nib.save(masked_img, f'{mni_normalization_dir}/subj{subj:02d}_timeseries_session{sess}_run{run:02d}-{targetspace}-masked.nii.gz')

        # export to array 
        numpy_array = np.asanyarray(masked_img.dataobj)  # Efficient alternative to get_fdata()

        # Save as .npy
        np.save(os.path.join(nsd_numpy_dir,
                             f"subj{subj:02d}_timeseries_session{sess:02d}_run{run:02d}_MNI{res}mm_masked"), numpy_array)

        # Print shape to verify
        print(numpy_array.shape)
        
#%%
### TEST AREA 
# subj = "01"

# base_path = "D:/nsd_tram/natural-scenes-dataset"
# mni_5mm_template_dir = os.path.join(base_path, "nsddata", "mni_5mm_templates")
# output_dir = os.path.join(base_path, "output")
# timeseries_dir = os.path.join(base_path, "nsddata_timeseries", "ppdata", f'subj{subj}')


# # Load the MNI152 mni_5mm_template
# mni_image_5mm = datasets.load_mni152_mni_5mm_template(resolution=5)
# mni_image_1mm = nib.load(os.path.join(mni_5mm_template_dir, "MNI152_T1_1mm.nii.gz"))
# func = nib.load(os.path.join(timeseries_dir, "func1mm", "timeseries", "timeseries_session21_run01.nii.gz"))

# nib.save(mni_image_5mm, 'output_image.nii.gz')
# # Print basic information
# print(mni_image_5mm.affine)
# print(mni_image_1mm.affine)
# print(func.affine)


# plt.imshow(mni_image_1mm.get_fdata()[:, :, 20])
# plt.imshow(mni_image_5mm.get_fdata()[:, :, 20])
# plt.imshow(func.get_fdata()[:, :, 20, 30])

# #%%
# x = image.resample_to_img(mni_image_1mm, mni_image_5mm, interpolation="linear")

#%%
# Convert numpy arrays to PyTorch tensors
# import torch
# import glob

# # Simple loop to load numpy arrays and convert to PyTorch tensors
# for subj in subjects:  
#     for run in runs:  
#         # Load numpy array
#         numpy_path = os.path.join(nsd_numpy_dir, 
#             f"subj{subj:02d}_timeseries_session{sess:02d}_run{run:02d}_MNI5mm_masked.npy")
#         numpy_array = np.load(numpy_path)
        
#         # Convert to PyTorch tensor
#         torch_tensor = torch.from_numpy(numpy_array)
        
#         # Save tensor
#         torch_path = os.path.join(nsd_tensor_dir,
#             f"subj{subj:02d}_timeseries_session{sess:02d}_run{run:02d}_MNI5mm_masked.pt")
#         torch.save(torch_tensor, torch_path)
        
#         print(f"Converted subject {subj} session {sess} run {run}")
        

