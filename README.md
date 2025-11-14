# Cross-Modal Hyperalignment
# Bridging Resting-State and Task fMRI Data

## Goals
The main goals of this project are:
* Implement two types of **hyperalignment** in a **searchlight manner**, following the methodology described in Guntupalli et al. (2016):
    * Response-based Hyperalignment (RHA)
    * Connectivity-based Hyperalignment (CHA)

* Test **cross-modal application**, specifically evaluating the ability to use transformation matrices acquired from resting-state data to predict task-based data

Unlike common implementations that apply hyperalignment on surface-based data, this project focuses on **voxel-based** data to enable broader application in volumetric fMRI analysis pipelines.


## What is Hyperalignment?
Hyperalignment, introduced by Haxby et al. (2011), is a method that aligns individual patterns of brain activity into a shared, common information space. Although individuals may be exposed to the same stimuli—such as viewing the same image or experiencing a similar mental state like relaxation—the resulting neural signals can differ due to unique functional topographies, i.e., differences in how each brain organizes information across the anatomical space measured by fMRI.

Hyperalignment addresses this by finding transformations that map each individual's data into a common representational space, preserving fine-grained functional organization across subjects.

## References
- Haxby, J. V., Guntupalli, J. S., Connolly, A. C., Halchenko, Y. O., Conroy, B. R., Gobbini, M. I., Hanke, M., & Ramadge, P. J. (2011). [A common, high-dimensional model of the representational space in human ventral temporal cortex](https://doi.org/10.1016/j.neuron.2011.08.026). *Neuron*, *72*(2), 404–416. 

- Guntupalli, J. S., Hanke, M., Halchenko, Y. O., Connolly, A. C., Ramadge, P. J., & Haxby, J. V. (2016). [A model of representational spaces in human cortex](https://doi.org/10.1093/cercor/bhw068). *Cerebral Cortex*, *26*(6), 2919–2934.

## Repository Structure

```
├── analysis/                               # Inspect the hyperalignment results and perform cross modal hypralignment 
    ├── analysis_utils.py                   # Support functions for analysis 
    ├── cross_region_level_detail.ipynb     # Cross hyperalignment and analysis on region level
    ├── cross_region_level_thesis.ipynb     # Cross hyperalignment and analysis on region level - only one included in thesis
    ├── cross_voxel_level.ipynb             # Cross hyperalignment and analysis on voxel level
    ├── within_region-level.ipynb           # Within hyperalignment and analysis on region level
    ├── within_voxel-level.ipynb            # Within hyperalignment and analysis on voxel level

├── archived/                               # Old code, include hyperalignment version run on CPU, not maintained 

├── hyperalignment/                         # Core implementation scripts for hyperalignment
    ├── HyperAlign_utils.py                 # Support functions for preprocessing 
    ├── HyperAlign_class.py                 # HyperAlign class and SL_Hyperalign class for performing (searchlight)-hyperalignment 

├── hyperalignment_preproc/                 # Preprocess 4D fMRI data as inputs for hyperalignment 
    ├── atlas_creation.py                   # Preprocess Harvard Atlas from nilearn for hyperalignment 
    ├── preproc_CHA.py                      # Preprocess for connectivity-based hyperalignment 
    ├── preproc_CHA.sh                      # Preprocess for connectivity-based hyperalignment 
    ├── preproc_RHA.py                      # Preprocess for response-based hyperalignment 
    ├── preproc_RHA.sh                      # Preprocess for response-based hyperalignment

├── main/                                   # Perform hyperalignment 
    ├── main_CHA.py                         # Perform connectivity-based hyperalignment
    ├── main_CHA.sh                         # Perform connectivity-based hyperalignment
    ├── main_RHA.py                         # Perform response-based hyperalignment
    ├── main_RHA.sh                         # Perform response-based hyperalignment

├──NSD_download_instruction/                # Instruction to download NSD data with AWSCLI
    ├── instruction_getNSD_with_AWSCLI.txt  

├── preproc_fMRI/                           # Preprocess NSD data - cleaning for artifacts 
    ├── preproc_sanitycheck.py              # Visualisation and quality metrics for preprocessed data 
    ├── preproc_utils.py                    # Support functions for preprocessing 
    ├── preproc.py                          # Data preprocessing

├── shared_stimuli/                         # Images participants have seen 
├── visualization_hyp_concept/              # Visualize hyperalignment concept for thesis

└── README.md                               # This file 

```

## NOTE 
For scripts in the preproc_fMRI folder, use 1-based subject numbering (start at 1). For all other scripts, use 0-based numbering (start at 0). Exported data will always use 1-based numbering to match the NSD subject IDs.
