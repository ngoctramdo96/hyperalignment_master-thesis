from hyperalign_utils import *

class HyperAlign:
    """
    A class for preprocessing and aligning fMRI data for hyperalignment.

    This class provides methods for regular hyperalignment (RHA) on timeseries data
    and connectivity-based hyperalignment (CHA) on correlation matrices, followed by
    Procrustes alignment to a reference.

    Attributes
    ----------
    data_list : list or object
        A list of 4D NumPy arrays or an object with a `data_list` attribute containing
        such arrays, representing fMRI data with shape (x, y, z, t).
    alignment_method : str
        The hyperalignment method to use (e.g., 'Procrustes').
    reference : str or int
        The reference for alignment: 'common' for iterative common model or an integer
        index for a specific subject's data.
    preprocessed_data_list : list, optional
        A list of preprocessed 2D NumPy arrays, set by preprocessing methods.
    """
    def __init__(self, data_list, reference, alignment_method="Procrustes"):
        """
        Initialize the HyperAlign class.

        Parameters
        ----------
        data_list : list or object
            A list of 4D NumPy arrays or an object with a `data_list` attribute containing
            such arrays. Each array represents fMRI data with shape (x, y, z, t).
        reference : str or int
            The reference for alignment: 'common' for iterative common model or an integer
            index for a specific subject's data.
        alignment_method : str, optional
            The hyperalignment method to use (e.g., 'Procrustes'). Default is 'Procrustes'.

        Raises
        ------
        TypeError
            If `data_list` is neither a list nor an object with a `data_list` attribute.
        ValueError
            If `alignment_method` is not a string or `reference` is invalid.
        """
        if not isinstance(alignment_method, str):
            raise ValueError("alignment_method must be a string")
        
        # Validate reference
        if not (isinstance(reference, str) and reference == "common") and not (
            isinstance(reference, int) and reference >= 0
        ):
            raise ValueError("reference must be 'common' or a non-negative integer")

        if isinstance(reference, int):
            data_iter = data_list.data_list if hasattr(data_list, 'data_list') else data_list
            if not isinstance(data_iter, (list, tuple)) or reference >= len(data_iter):
                raise ValueError("reference index out of range for data_list")

        self.data_list = data_list
        self.alignment_method = alignment_method
        self.reference = reference

        # Validate data_list
        if hasattr(data_list, 'data_list'):
            data_iter = data_list.data_list
        else:
            data_iter = data_list
        
        if not isinstance(data_iter, (list, tuple)):
            raise TypeError("data_list must be a list or have a data_list attribute")

    def preprocess_inputs_RHA(self, hyp_mode="spatial", brain_mask=None, normalize_method="zscore"):
        """
        Preprocess fMRI data for regular hyperalignment (RHA), returning timeseries.

        Parameters
        ----------
        hyp_mode : str, optional
            The timeseries format:
            - 'spatial': Reshape to (timepoints, voxels) for spatial alignment.
            - 'temporal': Reshape to (voxels, timepoints) for temporal alignment.
            Default is 'spatial'.
        brain_mask : ndarray, optional
            A 3D or 1D NumPy array where non-zero values indicate brain voxels.
            If provided, non-brain voxels are excluded. Default is None.
        normalize_method : str, optional
            The normalization method, either 'zscore' or 'euclidean'. Default is 'zscore'.

        Returns
        -------
        list
            A list of preprocessed 2D NumPy arrays, each reshaped, masked (if applicable),
            and normalized, with shape (timepoints, voxels) for 'spatial' or
            (voxels, timepoints) for 'temporal'.

        Raises
        ------
        ValueError
            If `hyp_mode` or `normalize_method` is invalid.
        TypeError
            If inputs are of incorrect type or format.
        """
        valid_modes = {"spatial", "temporal"}
        if hyp_mode not in valid_modes:
            raise ValueError(f"hyp_mode must be one of {valid_modes}")

        valid_methods = {"zscore", "euclidean"}
        if normalize_method not in valid_methods:
            raise ValueError(f"normalize_method must be one of {valid_methods}")

        # Determine output shape
        output_shape = "tpxvoxel" if hyp_mode == "spatial" else "voxelxtp"

        # Step 1: Reshape data
        data_reshaped = reshape_data(self.data_list, output_shape=output_shape)

        # Step 2: Apply brain mask if provided
        data_processed = data_reshaped
        if brain_mask is not None:
            data_processed = brain_mask(data_reshaped, brain_mask, input_shape=output_shape)

        # Step 3: Normalize data
        data_normalized = normalize(
            data_processed,
            method=normalize_method,
            axis=0 if output_shape == "tpxvoxel" else 1
        )

        self.preprocessed_data_list = data_normalized
        return data_normalized

    def preprocess_inputs_CHA(self, brain_mask=None, normalize_method="zscore", atlas=None):
        """
        Preprocess fMRI data for connectivity-based hyperalignment (CHA), returning connectivity matrices.

        This method uses RHA preprocessing with spatial alignment, then computes connectivity matrices.
        If an atlas is provided, targets are generated by averaging voxels within atlas regions;
        otherwise, voxel-to-voxel connectivity matrices are computed.

        Parameters
        ----------
        brain_mask : ndarray, optional
            A 3D or 1D NumPy array where non-zero values indicate brain voxels. If provided,
            non-brain voxels are excluded. Default is None.
        normalize_method : str, optional
            The normalization method, either 'zscore' or 'euclidean'. Default is 'zscore'.
        atlas : ndarray, optional
            A 3D NumPy array of shape (x, y, z) containing integer region labels. If provided,
            generates target time series by averaging voxels within each region, producing
            region-to-voxel connectivity matrices. If None, computes voxel-to-voxel connectivity
            matrices. Default is None.

        Returns
        -------
        list
            A list of connectivity matrices, each with shape (n_regions, voxels) if atlas is
            provided (where n_regions is the number of non-zero regions in the atlas), or
            (voxels, voxels) if atlas is None.

        Raises
        ------
        ValueError
            If `normalize_method` is invalid, `atlas` is not a 3D array, or no valid targets
            are generated from the atlas.
        TypeError
            If `atlas` is provided but not a NumPy array, or if inputs to utility functions
            are of incorrect type or format.

        Notes
        -----
        - This method calls `preprocess_inputs_RHA` for preprocessing and `define_targets` to
        generate targets from the atlas.
        - If `atlas` is provided, the first target matrix from `define_targets` is used for
        connectivity calculation. This assumes all datasets in `data_list` are compatible
        with the atlas.
        """
        valid_methods = {"zscore", "euclidean"}
        if normalize_method not in valid_methods:
            raise ValueError(f"normalize_method must be one of {valid_methods}")

        # Validate atlas
        if atlas is not None:
            if not isinstance(atlas, np.ndarray):
                raise TypeError("atlas must be a NumPy array")
            if atlas.ndim != 3:
                raise ValueError(f"atlas must be a 3D array, got {atlas.ndim}D")

        # Use RHA preprocessing with spatial alignment
        data_normalized = self.preprocess_inputs_RHA(
            hyp_mode="spatial",
            brain_mask=brain_mask,
            normalize_method=normalize_method
        )

        # Compute connectivity matrices
        if atlas is None:
            preprocessed_data_list = calculate_connectivity_matrix(data_normalized, targets=None)
        else:
            targets_list = define_targets(self.data_list, atlas)
            if not targets_list:
                raise ValueError("No valid target time series generated from atlas")
            # Use the first target matrix (assumes compatibility across datasets)
            preprocessed_data_list = calculate_connectivity_matrix(data_normalized, targets=targets_list[0])

        self.preprocessed_data_list = [normalize(data, method=normalize_method, axis=0) for data in preprocessed_data_list]
        
        return self.preprocessed_data_list

    def align(self, cal_perf_metric=True):
        """
        Perform hyperalignment on preprocessed fMRI data.

        Aligns data to a common model (iterative mean) or a specific subject's data,
        depending on the reference specified during initialization.

        Parameters
        ----------
        cal_perf_metric : bool, optional
            If True, calculates inter-subject correlation (ISC) and disparity matrices
            before and after alignment. Default is True.

        Returns
        -------
        dict
            A dictionary containing:
            - 'aligned_data_list': List of aligned 2D NumPy arrays.
            - 'transformation_matrices': List of transformation matrices.
            - 'common_model': The reference model (None for common model, reference data otherwise).
            - 'initial_disparity_mat': Initial disparity matrix (None if cal_perf_metric=False).
            - 'final_disparity_mat': Final disparity matrix (None if cal_perf_metric=False).
            - 'initial_isc': Initial ISC matrix (None if cal_perf_metric=False).
            - 'final_isc': Final ISC matrix (None if cal_perf_metric=False).

        Raises
        ------
        ValueError
            If preprocessing has not been performed or `cal_perf_metric` is not a boolean.
        """
        if not hasattr(self, 'preprocessed_data_list') or not self.preprocessed_data_list:
            raise ValueError("Data must be preprocessed before alignment")
        
        if not isinstance(cal_perf_metric, bool):
            raise ValueError("cal_perf_metric must be a boolean")

        # Initialize variables
        initial_isc_mat = None
        final_isc_mat = None
        initial_disparity_mat = None
        final_disparity_mat = None

        # HYPERALIGNMENT TO COMMON MODEL
        if self.reference == "common":
            # FIRST ITERATION: Iteratively align each subject to mean of previously aligned data
            aligned_data_list = [self.preprocessed_data_list[0]] 
            for data in self.preprocessed_data_list[1:]:
                reference = np.mean(aligned_data_list, axis=0)
                R = calculate_transmat(data, reference, method=self.alignment_method)
                aligned_data_list.append(data @ R)
                
            # SUBSEQUENT ITERATIONS: Refine alignment by aligning each subject to the mean of all previously aligned data
            transformation_matrices = []
            for iter in range(2):
                reference = np.mean(aligned_data_list, axis=0)
                aligned_data_list = []
                for data in self.preprocessed_data_list:
                    R = calculate_transmat(data, reference, method=self.alignment_method)
                    aligned_data_list.append(data @ R)
                    
                    # Store transformation matrix if last iteration
                    if iter == 1:  
                        transformation_matrices.append(R)
            
            # COMMON MODEL as the last iteration's reference
            common_model = reference
        
        # HYPERALIGNMENT TO A SPECIFIC SUBJECT: no iteration needed
        else:
            reference = self.preprocessed_data_list[self.reference]
            aligned_data_list = []
            transformation_matrices = []
            
            for i, data in enumerate(self.preprocessed_data_list):
                R = calculate_transmat(data, reference, method=self.alignment_method)
                aligned_data_list.append(data @ R)
                transformation_matrices.append(R)
            
            # COMMON MODEL as the reference subject's data
            common_model = reference
        
        # CALCULATE PERFORMANCE METRICS
        if cal_perf_metric:
            initial_isc_mat = calculate_isc(self.preprocessed_data_list, isc_type="row")
            final_isc_mat = calculate_isc(aligned_data_list, isc_type="row")
            initial_disparity_mat = calculate_disparity_matrix(self.preprocessed_data_list)   
            final_disparity_mat = calculate_disparity_matrix(aligned_data_list)
                
        return {
            'aligned_data_list': aligned_data_list,
            'transformation_matrices': transformation_matrices,
            'common_model': common_model,
            'initial_disparity_mat': initial_disparity_mat,
            'final_disparity_mat': final_disparity_mat,
            'initial_isc': initial_isc_mat,
            'final_isc': final_isc_mat,
        }
        
 #############################################################################################       
 #############################################################################################
 #############################################################################################
 #############################################################################################
  #############################################################################################

class SL_HyperAlign(HyperAlign):
    """
    A class for searchlight-based hyperalignment, extending HyperAlign.

    This class inherits all preprocessing and alignment functionality from HyperAlign,
    including regular hyperalignment (RHA) and connectivity-based hyperalignment (CHA).
    It is designed to support searchlight-based hyperalignment, where alignment is applied
    to local voxel neighborhoods.

    Attributes
    ----------
    data_list : list or object
        A list of 4D NumPy arrays or an object with a `data_list` attribute containing
        such arrays, representing fMRI data with shape (x, y, z, t).
    alignment_method : str
        The hyperalignment method to use (e.g., 'Procrustes').
    reference : str or int
        The reference for alignment: 'common' for iterative common model or an integer
        index for a specific subject's data.
    preprocessed_data_list : list, optional
        A list of preprocessed 2D NumPy arrays, set by preprocessing methods.
    """
    
    pass