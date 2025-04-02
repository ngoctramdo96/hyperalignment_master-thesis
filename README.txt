LAST UPDATED ON: 01.04.2025

AIM OF THE SCRIPT
Perform hyperalignment on fMRI data by finding rotation matrices that align one subject’s fMRI data to another or to the group mean. 
The input data in 4D format is converted to 2D format: 
- Task data: (time × voxel)
- Resting-state connectivity matrices: (voxel × voxel)

FILE LIST
1. hyperalign_procrustes.py (STATUS - TESTING) – Functions for aligning two subjects’ MRI data or aligning to a common model
2. hyperalign_searchlight.py (STATUS - TESTING) – Functions for local alignment using searchlights
3. hyperalign_perfmetrics.py (STATUS - TESTING) – Functions to compute intersubject correlation and disparity before/after alignment
4. hyperalign_synthetic_data.py (STATUS - TESTING) – Testing hyperalignment on synthetic data
5. hyperalign_failing_synthetic (STATUS - TESTING) - Testing hyperalignment on synthetic data, examples show limit/special case of the algorithm. 
6. hyperalign_test_on_MRI.py (STATUS - TESTING) - Testing hyperalignment of part of the MRI data
7. hyperalign_visualization.py (STATUS - TESTING) - Functions for visualizing results of hyperalignment
8. hyperalign_image_reconstruction.py (STATUS: DEVELOPING) - Functions for reconstructing the image to anatomical space after hyperalignment
9. hyperaling_main (STATUS - PENDING FOR CHECKING CODE): hyperalign MRI data
10. MNI1mm_normalization (STATUS: DONE) - Normalization nsd data to MNI1mm template using tool from NSD authors. 
11. MNIds_and_convert - (STATUS: DONE) - Downsampling to MNI5mm and convert to numpy arrays. 
12. data_screening - (STATUS: PLAYING) - Visualize raw data and other processing steps. 
13. requirements.txt (STATUS: missing the NDS packages for nsd data normalization) – Lists required packages - to export all requirement packages, run: !pip freeze > requirements.txt
 
QUESTIONS/PROBLEMS
- Memory Issue - SLOW 
- Code Improvements: maybe object-oriented coding 

NOTE: 
- For convenience: 
    data is processes with subject id starting from 0 index
    in the export file name, subject = subject + 1 for consistency

