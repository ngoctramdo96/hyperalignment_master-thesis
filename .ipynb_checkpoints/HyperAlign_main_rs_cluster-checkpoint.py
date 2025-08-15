import os 
import numpy as np 
from HyperAlign_class import * 
from nilearn import datasets 

def main():

    ## USER's INPUTS
    input_path = os.path.join(os.getcwd(), "data_output", "prep_train", f"fc_resting-state")
    output_path = os.path.join(os.getcwd(), "data_output", "res_train", f"fc_resting-state")

    # subjects = range(8)
    # sessions = [21, 22]

    subjects = range(2)
    sessions = [21, 22]
    
    # for hyperalignment 
    reference = "common" 
    hyp_mode = "parcellation" 
    normalize_method = "fisher_z"
    # stride = 9 
    stride = 40000
    radius = 5  #cube of 9x9x9            
    svd_mode = "truncated"
    svd_variance_threshold = 0.8
    svd_max_components = 50 # 69 targets in the atlas 

    # load brain mask for looping over centers containing brain tissues  
    brain_mask = np.array(datasets.load_mni152_brain_mask(resolution=5).get_fdata()) 
    
    
    ## PERFORM ALIGNMENT 
    aligner = SL_HyperAlign(data_batch=None, #auto load,
                            image_shape = brain_mask.shape,
                            n_subjects = len(subjects), 
                            reference=reference, 
                            hyp_mode=hyp_mode,
                            brain_mask=brain_mask)


    aligner.sl_align(stride=stride,
                     radius=radius,
                     svd_mode=svd_mode,
                     svd_max_components=svd_max_components,
                     svd_variance_threshold=svd_variance_threshold,
                     prep_data_dir=input_path,
                     output_dir=output_path)

if __name__ == "__main__":
    main()