#%%
from nilearn import datasets, image, masking
import nibabel as nib 
import numpy as np
import os

#%%
# DEFINE DOWNSAMPLING
base_path = "D:/nsd_tram/natural-scenes-dataset"
mni_normalization_dir = os.path.join(base_path, "nsddata_timeseries_MNInormalized")
template_dir = os.path.join(base_path, "nsddata", "templates")
output_dir = os.path.join(base_path, "output")

res = 5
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

mni_1mm_template = nib.load(os.path.join(template_dir, "MNI152_T1_1mm.nii.gz"))
mni_5mm_template = datasets.load_mni152_template(resolution=res)
mni_mask = datasets.load_mni152_brain_mask(resolution=res)

subjects = [1, 2]
runs = [2]         #1 and 14 are resting state, the others are task 
sess = 21

for subj in subjects:
    for run in runs:
        # load data 
        func1mm = nib.load(os.path.join(mni_normalization_dir, f"subj{subj:02d}_timeseries_session{sess:02d}_run{run:02d}-func1pt0-to-MNI-cubic.nii.gz"))

        # resample
        func_ds = image.resample_to_img(func1mm, mni_5mm_template, interpolation=interpmethod)
        # print(func_ds.affine)
        # print(mni_5mm_template.affine)
        # print(mni_1mm_template.affine)
        del func1mm # freeup memory 
        
        # mask
        masked_data = masking.apply_mask(func_ds, mni_mask) # remove non-brain tissue 
        masked_img = masking.unmask(masked_data, mni_mask) # change shape back to 4D
        
        # save downsampled data
        nib.save(masked_img, f'{mni_normalization_dir}/subj{subj:02d}_timeseries_session{sess}_run{run:02d}-{targetspace}-masked.nii.gz')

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

# EXPORT ALL DATA IN NP ARRAY
subj_list = [1, 2]
run_list = [1, 2]
sess = 21
resolution = 5

base_path = "D:/nsd_tram/natural-scenes-dataset"
nsd_MNInorm_dir = os.path.join(base_path, "nsddata_timeseries_MNInormalized")
nsd_numpy_dir = os.path.join(base_path, "nsddata_timeseries_numpy")

for subj in subj_list:
    for run in run_list:
        # Load the NIfTI file without fully loading data into memory
        nifti_img =  nib.load(
                os.path.join(nsd_MNInorm_dir, f"subj{subj:02d}_timeseries_session{sess:02d}_run{run:02d}-MNI{resolution}mm-masked.nii.gz")
            )

        # Access the data lazily (without full loading)
        numpy_array = np.asanyarray(nifti_img.dataobj)  # Efficient alternative to get_fdata()

        # Save as .npy
        np.save(os.path.join(nsd_numpy_dir,
                             f"subj{subj:02d}_timeseries_session{sess:02d}_run{run:02d}_MNI{resolution}mm_masked"), numpy_array)

        # Print shape to verify
        print(numpy_array.shape)  # Example: (64, 64, 36, 180) for a 4D fMRI scan

#%%