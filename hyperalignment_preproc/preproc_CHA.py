### LOAD PACKAGES ### 
import re
import os 
import numpy as np
from nilearn import datasets 
import nibabel as nib

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'hyperalignment')))
from HyperAlign_class import * 


def main():

    ## USER's INPUTS

    # paths 
    base_path = '/home/dotr/hyperalignment_rfmri'
    data_type = "task"  # "task" or "resting-state"
    train_or_test ="test"
    
    input_path = os.path.join(base_path, "data_input")
    output_path = os.path.join(base_path, "data_output", f"prep_{train_or_test}", f"fc_{data_type}") 

    subjects = range(8)
    if train_or_test == "train":
        sessions = [21, 22] 
    elif train_or_test == "test":
        sessions = [23, 24, 25]

    # hyperalignment params
    reference = "common" 
    hyp_mode = "parcellation" 
    normalize_method = "fisher_z"

    # load brain mask and atlas 
    brain_mask = np.array(datasets.load_mni152_brain_mask(resolution=5).get_fdata()) 
    atlas = np.load(os.path.join(input_path,"harvard_oxford_atlas_5mm.npy")) 

    ### PREPARATION ###
    # Create path if it doesn't exist 
    if not os.path.exists(output_path): 
        os.makedirs(output_path)

    # Prepare runs list differently based on data_type
    if data_type == "resting-state":
        runs = [1, 14]  # fixed runs
    else:
        # We will find runs by searching files for each subject/session dynamically
        runs = None  # placeholder

    ### LOAD DATA ###
    data = []

    for subject in subjects:
        runs_data = []
        for session in sessions:
            if data_type == "resting-state":
                # Just load runs 1 and 14
                runs_to_load = runs
            else:
                # Search input_path for files matching subj/session but runs NOT 1 or 14
                # File pattern: subjXX_timeseries_sessionYY_runZZ_5mm.nii.gz
                files = os.listdir(input_path)
                # regex to extract run number
                pattern = re.compile(
                    rf"subj{subject+1:02d}_timeseries_session{session:02d}_run(\d+)_5mm.nii.gz"
                )
                runs_to_load = []
                for f in files:
                    m = pattern.match(f)
                    if m:
                        run_num = int(m.group(1))
                        if run_num not in [1, 14]:
                            runs_to_load.append(run_num)

                runs_to_load = sorted(runs_to_load)

            # Load data for these runs and this session
            for run in runs_to_load:
                file_path = os.path.join(
                    input_path,
                    f"subj{subject+1:02d}_timeseries_session{session:02d}_run{run:02d}_5mm.nii.gz"
                )
                runs_data.append(nib.load(file_path).get_fdata())

        subject_data = np.concatenate(runs_data, axis=-1)  # concatenate along time dimension
        data.append(subject_data)

    data = np.stack(data)

    ### PROCESS DATA FOR ALIGNMENT ###
    aligner = SL_HyperAlign(data,
                            reference=reference, 
                            hyp_mode=hyp_mode,
                            brain_mask=brain_mask, 
                            atlas=atlas)
    
    aligner.preprocess_inputs_CHA(normalize_method=normalize_method, 
                                  save=True, output_dir=output_path)


if __name__ == "__main__":
    main()
