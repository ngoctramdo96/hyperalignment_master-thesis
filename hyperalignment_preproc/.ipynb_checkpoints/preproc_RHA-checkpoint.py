import os 
import numpy as np 
from nilearn import datasets 
import nibabel as nib

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'hyperalignment')))
from HyperAlign_class import * 

def main():

    ## USER's INPUTS

    # paths for loading and storage
    train_or_test = "test"
    data_type = "task" 

    base_path = '/home/dotr/hyperalignment_rfmri'
    input_path = os.path.join(base_path, "data_input")
    output_path = os.path.join(base_path, "data_output", f"prep_{train_or_test}", f"response_{data_type}") 

    subjects = range(8)

    # hyperalignment params
    reference = "common" 
    hyp_mode = "spatial" 

    # load brain mask 
    brain_mask = np.array(datasets.load_mni152_brain_mask(resolution=5).get_fdata()) 

    ### PREPARATION ###
    # Create path if it doesn't exist 
    if not os.path.exists(output_path): 
        os.makedirs(output_path)

    ### LOAD DATA ###
    data = []

    for subject in subjects:
        file_path = os.path.join(input_path, f"subj{subject+1:02d}_{data_type}_{train_or_test}.nii.gz")
        subject_data = nib.load(file_path).get_fdata()
        data.append(subject_data)

    data = np.stack(data)

    ### PROCESS DATA FOR ALIGNMENT ###
    aligner = SL_HyperAlign(data,
                            reference=reference, 
                            hyp_mode=hyp_mode,
                            brain_mask=brain_mask)
    
    aligner.preprocess_inputs_RHA(save=True, output_dir=output_path)

if __name__ == "__main__":
    main()
