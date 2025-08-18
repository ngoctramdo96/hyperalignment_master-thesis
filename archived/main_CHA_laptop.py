#%%
#%%
# IMPORT PACKAGES #
################### 
import os 
from HyperAlign_class import * 
from nilearn import datasets
import nibabel as nib

#%%
# DEFINE PATHS #
################

base_path = "/media/tram/Elements/nsd_tram/natural-scenes-dataset"
input_path = os.path.join(base_path, "nsddata_preproc")
template_dir = os.path.join(base_path, "nsddata", "templates" )

#%%
# PREPARE DATA #
###################################

# load brain mask and atlas 
brain_mask = np.array(datasets.load_mni152_brain_mask(resolution=5).get_fdata())
atlas = np.load(os.path.join(template_dir,"harvard_oxford_atlas_5mm.npy"))

# define data 
subjects = range(8)
sessions_train = [21,22]
sessions_test = [23,24,25]
runs_rest = [1, 14]

# alignment params
reference = "common"
hyp_mode = "parcellation"
stride = 9 
radius = 5  #cube of 9x9x9            
normalize_method = "fisher_z"
svd_mode = "truncated"
svd_variance_threshold = 0.8
svd_max_components = 50 # 68 targets in the atlas 


#%%
# load data  
# train_data = []

# for subject in subjects:
#     runs_data = [
#         nib.load(os.path.join(
#             input_path,
#             f"subj{subject+1:02d}_timeseries_session{session:02d}_run{run:02d}_5mm.nii.gz"
#         )).get_fdata()
#         for session in sessions_train
#         for run in runs_rest
#     ]
    
#     subject_data = np.concatenate(runs_data, axis=-1)  # [x, y, z, t_total]
#     train_data.append(np.array(subject_data))

# train_data = np.stack(train_data)

# prep and save 
# aligner = SL_HyperAlign(train_data,
#                         reference=reference, 
#                         hyp_mode=hyp_mode,
#                         brain_mask=brain_mask, 
#                         atlas=atlas)
prep_dir = os.path.join(base_path, "ha_preproc_train")
# aligner.preprocess_inputs_CHA(normalize_method=normalize_method, 
#                               save=True, output_dir=prep_dir)
# del train_data

#%% 
### ALIGNMENT ###

output_dir_name = f'resting_hyp-{hyp_mode}_stride{stride}_radius{radius}'
output_dir = os.path.join(base_path, output_dir_name)

aligner = SL_HyperAlign(data_batch=None, #autoload preprocessed data
                        n_subjects=len(subjects),
                        image_shape=brain_mask.shape,
                        reference=reference, 
                        hyp_mode=hyp_mode,
                        brain_mask=brain_mask, 
                        atlas=atlas)

aligner.sl_align(radius=radius,
                 stride=stride,
                 svd_mode=svd_mode, 
                 svd_max_components=svd_max_components,
                 svd_variance_threshold=svd_variance_threshold,
                 prep_data_dir=prep_dir,
                 output_dir=output_dir)

#%%