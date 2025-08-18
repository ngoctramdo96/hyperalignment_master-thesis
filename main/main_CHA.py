import os 
import numpy as np 
from nilearn import datasets 

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'hyperalignment')))
from HyperAlign_class import * 

def main():

    ## USER's INPUTS
    data_type = "resting-state" # "resting-state" or "task"
    input_path = os.path.join(os.getcwd(), "data_output", "prep_train", f"fc_{data_type}")
    output_path = os.path.join(os.getcwd(), "data_output", "res_train", f"fc_{data_type}")
    
    # for hyperalignment 
    n_subjects = 8
    reference = "common" #or integer #note:index start from 0
    hyp_mode = "parcellation" 
    normalize_method = "fisher_z"
    stride = 9 
    radius = 5  #cube of 9x9x9            
    svd_mode = "truncated"
    svd_variance_threshold = 0.8
    svd_max_components = 50 # 69 targets in the atlas 

    # load brain mask for looping over centers containing brain tissues  
    brain_mask = np.array(datasets.load_mni152_brain_mask(resolution=5).get_fdata()) 
    
    ## PERFORM ALIGNMENT 
    aligner = SL_HyperAlign(data_batch=None, #auto load preprocessed data from directory given below 
                            image_shape = brain_mask.shape,
                            n_subjects = n_subjects, 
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