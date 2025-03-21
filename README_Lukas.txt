AIM OF THE SCRIPT
Perform hyperalignment on fMRI data by finding rotation matrices that align one subject’s fMRI data to another or to the group mean. The data is in 2D array format:
- Task data: (time × voxel)
- Resting-state connectivity matrices: (voxel × voxel)

FILE LIST
1. hyperalign_procrustes.py – Functions for aligning two subjects’ MRI data or aligning to a common model
2. hyperalign_searchlight.py – Functions for local alignment using searchlights
3. hyperalign_perfmetrics.py – Functions to compute intersubject correlation and disparity before/after alignment
4. hyperalign_synthetic_data.py – Testing hyperalignment of synthetic data
5. hyperalign_test_on_MRI.py - Testing hyperalignment of part of the MRI data
6. hyperalign_visualization.py - Functions for visualizing results of hyperalignment
7. nsddata_timeseries_MNInormalized folder: sample fMRI data (need for script number 5), contain resting-state (run1) and task data (run2) after anatomical normalization to MNI1mm and downsampling to MNI5mm
8. requirements.txt – Lists required packages

CURRENT STATUS
- Scripts 1, 2, and 3 work well on synthetic data.
- Suggestion: Run script 4 to visualize hyperalignment effects on synthetic data. 
- Can be tested on fMRI data (refer to script 5), but results are under review.

QUESTIONS/PROBLEMS
- Memory Issue: Hyperalignment done on whole brain results in 76752 × 76752 transformation matrices, causing memory allocation failure. See the error by yourself by running script 5 on the file list. Any suggestions?
- Code Improvements: If you spot any issues or possible optimizations, please let me know.