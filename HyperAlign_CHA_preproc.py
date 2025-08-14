# IMPORT PACKAGES #
################### 
import os 
import numpy as np
from HyperAlign_class import * 
from nilearn import datasets
import nibabel as nib


def main():
    # USER'S INPUT #
    ################
    input_path = os.path.join(os.getcwd(), "data_input")
    output_path = os.path.join(os.getcwd(), "data_output/train")

    subjects = range(8)
    sessions = [21, 22]
    runs = [1, 14]

    # for hyperalignment 
    reference = "common"
    hyp_mode = "parcellation"
    normalize_method = "fisher_z"

    # load brain mask and atlas 
    brain_mask = np.array(datasets.load_mni152_brain_mask(resolution=5).get_fdata())
    atlas = np.load(os.path.join(input_path,"harvard_oxford_atlas_5mm.npy"))

    # Create input_path if it doesn't exist
    if not os.path.exists(input_path):
        os.makedirs(input_path)
    
    # Create output_path if it doesn't exist
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    # LOAD DATA, BRAIN MASK AND ATLAS #
    ###################################

    # load data  
    data = []

    for subject in subjects:
        runs_data = [
            nib.load(os.path.join(
                input_path,
                f"subj{subject+1:02d}_timeseries_session{session:02d}_run{run:02d}_5mm.nii.gz"
            )).get_fdata()
            for session in sessions
            for run in runs_rest
        ]
        
        subject_data = np.concatenate(runs_data, axis=-1)  # [x, y, z, t_total]
        data.append(np.array(subject_data))

    data = np.stack(data)

    ### PREPARE DATA FOR ALIGNMENT ###
    aligner = SL_HyperAlign(data,
                            reference=reference, 
                            hyp_mode=hyp_mode,
                            brain_mask=brain_mask, 
                            atlas=atlas)
    
    aligner.preprocess_inputs_CHA(normalize_method=normalize_method, 
                                  save=True, output_dir=ouput_path)


if __name__ == "__main__":
    main()
