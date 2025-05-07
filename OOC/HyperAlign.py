from hyperalign_utils import *
from math import prod
import os 
import h5py
import numpy as np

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
    brain_mask : ndarray, optional
        A 3D or 1D NumPy array where non-zero values indicate brain voxels.
    hyp_mode : str, optional
        Alignment input format:
        - 'spatial': Reshape to (timepoints, voxels) for spatial alignment.
        - 'temporal': Reshape to (voxels, timepoints) for temporal alignment.
        - 'parcellation': Reshape to (timepoints, voxels) then calculate connectivity matrix between targets and voxels 
        - "voxel_correlation': Reshape to (timepoints, voxels) then calculate connectivity matrix between voxels
        Default is 'spatial'.
    preprocessed_data_list : list, optional
        A list of preprocessed 2D NumPy arrays, set by preprocessing methods.
    image_shape : tuple
        Shape of the input fMRI data (x, y, z, t).
    n_subject : int
        Number of subjects in data_list.
    n_timepoints : int
        Number of timepoints in the fMRI data.
    n_voxels : int
        Number of voxels (total or masked, depending on brain_mask).
    """
    def __init__(self, data_list, reference, alignment_method="Procrustes", hyp_mode="spatial", brain_mask=None, image_shape=None):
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
        brain_mask : ndarray, optional
            A 3D or 1D NumPy array where non-zero values indicate brain voxels. Default is None.
        hyp_mode : str, optional
            Alignment input format:
            - 'spatial': Reshape to (timepoints, voxels) for spatial alignment.
            - 'temporal': Reshape to (voxels, timepoints) for temporal alignment.
            - 'parcellation': Reshape to (timepoints, voxels) then calculate connectivity matrix between targets and voxels 
            - "voxel_correlation': Reshape to (timepoints, voxels) then calculate connectivity matrix between voxels
            Default is 'spatial'.

        Raises
        ------
        TypeError
            If `data_list` is neither a list nor an object with a `data_list` attribute, or
            if elements are not NumPy arrays.
        ValueError
            If `alignment_method` is not a string, `reference` is invalid, `data_list` contains
            non-4D arrays, or arrays have inconsistent shapes.
        """
        # VALIDATION INPUTS #

        if hasattr(data_list, 'data_list'):
            data_iter = data_list.data_list
        else:
            data_iter = data_list
        
        if not isinstance(data_iter, (list, tuple)):
            raise TypeError("data_list must be a list or have a data_list attribute")
        if not data_iter:
            raise ValueError("data_list cannot be empty")
        
        dims = set()
        shapes = []

        for data in data_iter:
            if not isinstance(data, np.ndarray):
                raise ValueError("Each data item in data_list must be a NumPy array")
            if data.ndim not in (2, 4):
                raise ValueError("Each data item must be either 2D or 4D")
            dims.add(data.ndim)
            shapes.append(data.shape)

        if len(dims) > 1:
            raise ValueError("All arrays must have the same number of dimensions (either all 2D or all 4D)")

        if len(set(shapes)) > 1:
            raise ValueError("All arrays must have the same shape")

        if not isinstance(alignment_method, str):
            raise ValueError("alignment_method must be a string")
        
        if not (isinstance(reference, str) and reference == "common") and not (
            isinstance(reference, int) and reference >= 0
        ):
            raise ValueError("reference must be 'common' or a non-negative integer")
        if isinstance(reference, int) and reference >= len(data_iter):
            raise ValueError("reference index out of range for data_list")

        if brain_mask is not None:
            brain_mask = np.asarray(brain_mask)
            if brain_mask.ndim not in (1, 3):
                raise ValueError("brain_mask must be a 1D or 3D array")

        
        valid_modes = {"spatial", "temporal", "voxel_correlation", "parcellation"}
        if hyp_mode not in valid_modes:
            raise ValueError(f"hyp_mode must be one of {valid_modes}")

        self.data_list = data_list
        self.alignment_method = alignment_method
        self.reference = reference
        self.brain_mask = brain_mask
        self.hyp_mode = hyp_mode
        if image_shape is None:
            self.image_shape = data_iter[0].shape
        else:
            self.image_shape = image_shape
        self.n_subject = len(data_iter)
        self.n_timepoints = data_iter[0].shape[-1]
        
        if self.brain_mask is not None:
            self.n_voxels = int(np.sum(brain_mask))
        else:
            self.n_voxels = prod(data_iter[0].shape[:-1])

    def preprocess_inputs_RHA(self, normalize_method="zscore"):
        """
        Preprocess fMRI data for regular hyperalignment (RHA), returning timeseries.

        Parameters
        ----------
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
        # VALIDATE INPUTS #
        valid_modes = {"spatial", "temporal"}
        if self.hyp_mode not in valid_modes:
            raise ValueError(f"hyp_mode must be one of {valid_modes} for RHA")
        
        valid_methods = {"zscore", "euclidean"}
        if normalize_method not in valid_methods:
            raise ValueError(f"normalize_method must be one of {valid_methods}")
            
        # Determine output shape
        output_shape = "tpxvoxel" if self.hyp_mode == "spatial" else "voxelxtp"

        # Step 1: Reshape data
        if self.data_list[0].ndim == 4:
            # Step 1: Reshape data only if 4D
            data_reshaped = reshape_data(self.data_list, output_shape=output_shape)
        else:
            # Use data as-is if 2D
            if self.hyp_mode == "spatial":
                print("Please make sure the input data has shape time x voxel")
            elif self.hyp_mode == "temporal":
                print("Please make sure the input data has shape voxel x time")
            data_reshaped = self.data_list

        # Step 2: Apply brain mask
        data_processed = data_reshaped
        if self.brain_mask is not None:
            data_processed = brain_masking(data_reshaped, self.brain_mask, input_shape=output_shape)

        # Step 3: Normalize data
        data_normalized = normalize(
            data_processed,
            method=normalize_method,
            axis=0 if output_shape == "tpxvoxel" else 1
        )

        self.preprocessed_data_list = data_normalized
        return data_normalized

    def preprocess_inputs_CHA(self, normalize_method="zscore", atlas=None):
        """
        Preprocess fMRI data for connectivity-based hyperalignment (CHA), returning connectivity matrices.

        This method uses RHA preprocessing with spatial alignment, then computes connectivity matrices.
        If an atlas is provided, targets are generated by averaging voxels within atlas regions;
        otherwise, voxel-to-voxel connectivity matrices are computed.

        Parameters
        ----------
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
        """
        # VALIDATION normalize methods
        valid_modes = {"parcellation", "voxel_correlation"}
        if self.hyp_mode not in valid_modes:
            raise ValueError(f"hyp_mode must be one of {valid_modes} for CHA")
        
        valid_methods = {"zscore", "euclidean"}
        if normalize_method not in valid_methods:
            raise ValueError(f"normalize_method must be one of {valid_methods}")

        # VALIDATION atlas
        if atlas is not None:
            if not isinstance(atlas, np.ndarray):
                raise TypeError("atlas must be a NumPy array")
            if atlas.ndim != 3:
                raise ValueError(f"atlas must be a 3D array, got {atlas.ndim}D")

        # Step 1: Reshape data
        if self.data_list[0].ndim == 4:
            # Step 1: Reshape data only if 4D
            data_reshaped = reshape_data(self.data_list, output_shape="tpxvoxel")
        else:
            print("Please make sure the input data has shape time x voxel")

        # Step 2: Apply brain mask
        data_processed = data_reshaped
        if self.brain_mask is not None:
            data_processed = brain_masking(data_reshaped, self.brain_mask, input_shape="tpxvoxel")

        # Step 3: Normalize data
        data_normalized = normalize(
            data_processed,
            method=normalize_method,
            axis=0
        ) 

        # Step 4: Compute connectivity matrices
        if (self.hyp_mode == "parcellation") and (atlas is None):
            raise ValueError(f"Please provide atlas for parcellation method (alignment input is connectivity matrix with shape targetxvoxel)")
        elif (self.hyp_mode == "voxel_correlation") and (atlas is not None):
            print("Input for alignment is the connectivity matrices of voxel correlation. Atlas will not be used.")
        elif (self.hyp_mode == "voxel_correlation") and (atlas is None):
            preprocessed_data_list = calculate_connectivity_matrix(data_normalized, target_list=None)
        elif (self.hyp_mode == "parcellation") and (atlas is not None):
            target_list = define_targets(data_normalized, atlas, brain_mask=self.brain_mask)
            if not target_list:
                raise ValueError("No valid target time series generated from atlas")

            preprocessed_data_list = calculate_connectivity_matrix(data_normalized, target_list)

        # Normalize connectivity matrix 
        self.preprocessed_data_list = normalize(preprocessed_data_list, method=normalize_method, axis=0)
        
        return self.preprocessed_data_list

    def align(self, data_list=None, cal_perf_metric=True):
        """
        Perform hyperalignment on preprocessed fMRI data.

        Aligns data to a common model (iterative mean) or a specific subject's data,
        depending on the reference specified during initialization.

        Parameters
        ----------
        data_list : list, optional
            A list of preprocessed 2D NumPy arrays to align. If None, uses
            `preprocessed_data_list`. Default is None.
        cal_perf_metric : bool, optional
            If True, calculates inter-subject correlation (ISC) and disparity matrices
            before and after alignment. Default is True.

        Returns
        -------
        dict
            A dictionary containing:
            - 'aligned_data_list': List of aligned 2D NumPy arrays.
            - 'transformation_matrices': List of transformation matrices.
            - 'common_model': The reference model (None if reference is 'common', reference data otherwise).
            - 'initial_disparity_mat': Initial disparity matrix (None if cal_perf_metric=False).
            - 'final_disparity_mat': Final disparity matrix (None if cal_perf_metric=False).
            - 'initial_isc': Initial ISC matrix (None if cal_perf_metric=False).
            - 'final_isc': Final ISC matrix (None if cal_perf_metric=False).

        Raises
        ------
        ValueError
            If preprocessing has not been performed, `cal_perf_metric` is not a boolean,
            or `data_list` is invalid.
        """
        # VALIDATION data_list
        if data_list is None:
            if not hasattr(self, 'preprocessed_data_list') or not self.preprocessed_data_list:
                raise ValueError("Data must be preprocessed before alignment")
            data_list = self.preprocessed_data_list
        else:
            if not isinstance(data_list, (list, tuple)) or not data_list:
                raise ValueError("data_list must be a non-empty list")
            for data in data_list:
                if not isinstance(data, np.ndarray) or data.ndim != 2:
                    raise ValueError("Each item in data_list must be a 2D NumPy array")
        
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
            aligned_data_list = [data_list[0]] 
            for data in data_list[1:]:
                reference = np.mean(aligned_data_list, axis=0)
                R = calculate_transmat(data, reference, method=self.alignment_method)
                aligned_data_list.append(data @ R)
                
            # SUBSEQUENT ITERATIONS: Refine alignment by aligning each subject to the mean of all previously aligned data
            transformation_matrices = []
            for iter in range(2):
                reference = np.mean(aligned_data_list, axis=0)
                aligned_data_list = []
                for data in data_list:
                    R = calculate_transmat(data, reference, method=self.alignment_method)
                    aligned_data_list.append(data @ R)
                    
                    # Store transformation matrix if last iteration
                    if iter == 1:  
                        transformation_matrices.append(R)
            
            # COMMON MODEL as the last iteration's reference
            common_model = reference
        
        # HYPERALIGNMENT TO A SPECIFIC SUBJECT
        else:
            reference = data_list[self.reference]
            aligned_data_list = []
            transformation_matrices = []
            for data in data_list:
                R = calculate_transmat(data, reference, method=self.alignment_method)
                aligned_data_list.append(data @ R)
                transformation_matrices.append(R)
            common_model = reference
        
        # CALCULATE PERFORMANCE METRICS
        if cal_perf_metric:
            initial_isc_mat = calculate_isc(data_list, isc_type="row")
            final_isc_mat = calculate_isc(aligned_data_list, isc_type="row")
            initial_disparity_mat = calculate_disparity_matrix(data_list)   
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
    brain_mask : ndarray, optional
        A 3D or 1D NumPy array where non-zero values indicate brain voxels.
    hyp_mode : str, optional
        Alignment input format:
        - 'spatial': Reshape to (timepoints, voxels) for spatial alignment.
        - 'parcellation': Reshape to (timepoints, voxels) then calculate connectivity matrix between targets and voxels 
        - "voxel_correlation': Reshape to (timepoints, voxels) then calculate connectivity matrix between voxels
        - 'temporal': Reshape to (voxels, timepoints) for temporal alignment.
        Default is 'spatial'.
    preprocessed_data_list : list, optional
        A list of preprocessed 2D NumPy arrays, set by preprocessing methods.
    stride : int
        Step size for selecting searchlight centers.
    radius : int
        Radius of the searchlight cube in voxel units.
    """
    def __init__(self, data_list, reference, stride, radius, alignment_method="Procrustes", hyp_mode="spatial", brain_mask=None, image_shape=None):
        """
        Initialize the SL_HyperAlign class.

        Parameters
        ----------
        data_list : list or object
            A list of 4D NumPy arrays or an object with a `data_list` attribute containing
            such arrays. Each array represents fMRI data with shape (x, y, z, t).
        reference : str or int
            The reference for alignment: 'common' for iterative common model or an integer
            index for a specific subject's data.
        stride : int
            Step size for selecting searchlight centers (must be positive).
        radius : int
            Radius of the searchlight cube in voxel units (must be non-negative).
        alignment_method : str, optional
            The hyperalignment method to use (e.g., 'Procrustes'). Default is 'Procrustes'.
        brain_mask : ndarray, optional
            A 3D or 1D NumPy array where non-zero values indicate brain voxels. Default is None.
        hyp_mode : str, optional
        Alignment input format:
        - 'spatial': Reshape to (timepoints, voxels) for spatial alignment.
        - 'temporal': Reshape to (voxels, timepoints) for temporal alignment.
        - 'parcellation': Reshape to (timepoints, voxels) then calculate connectivity matrix between targets and voxels 
        - "voxel_correlation': Reshape to (timepoints, voxels) then calculate connectivity matrix between voxels
        Default is 'spatial'.

        Raises
        ------
        ValueError
            If `stride` or `radius` is invalid, or if parent class initialization fails.
        """
        super().__init__(data_list, reference, alignment_method, hyp_mode, brain_mask, image_shape)
        if not isinstance(stride, int) or stride <= 0:
            raise ValueError("stride must be a positive integer")
        if not isinstance(radius, int) or radius < 0:
            raise ValueError("radius must be a non-negative integer")
        self.stride = stride 
        self.radius = radius
    
    def sl_align(self, preprocess_mode, output_dir, correct_transmat="zscore", cal_perf_metric=True):
        """
        Perform searchlight-based hyperalignment on preprocessed fMRI data.

        Applies hyperalignment to local voxel neighborhoods defined by searchlight centers,
        aggregates transformation matrices, and saves results to HDF5 files.

        Parameters
        ----------
        preprocess_mode : str
            Preprocessing mode: 'RHA' for regular hyperalignment or 'CHA' for connectivity-based.
        output_dir : str
            Directory to save output HDF5 files (must exist or be created).
        correct_transmat : str, optional
            Normalization method for transformation matrices: 'zscore' or 'euclidean'.
            Default is 'zscore'.
        cal_perf_metric : bool, optional
            If True, calculates inter-subject correlation (ISC) and disparity metrics for each
            searchlight. Default is True.

        Returns
        -------
        dict
            A dictionary containing:
            - 'aligned_data_list': List of aligned 2D NumPy arrays.
            - 'transformation_matrices': List of aggregated transformation matrices.
            - 'common_model': The common model (mean of aligned data).
            - 'initial_local_disparity': List of initial disparity means (if cal_perf_metric=True).
            - 'final_local_disparity': List of final disparity means (if cal_perf_metric=True).
            - 'initial_local_isc': List of initial ISC means (if cal_perf_metric=True).
            - 'final_local_isc': List of final ISC means (if cal_perf_metric=True).

        Raises
        ------
        ValueError
            If `preprocess_mode`, or `correct_transmat` is invalid, or if
            preprocessing has not been performed.
        OSError
            If `output_dir` cannot be created or accessed.
        """
        # Input validation
        valid_preprocess_mode = {"RHA", "CHA"}
        if preprocess_mode not in valid_preprocess_mode:
            raise ValueError(f"preprocess_mode must be one of {valid_preprocess_mode}")
        valid_correct_transmat = {"zscore", "euclidean"}
        if correct_transmat not in valid_correct_transmat:
            raise ValueError(f"correct_transmat must be one of {valid_correct_transmat}")
        if not hasattr(self, 'preprocessed_data_list') or not self.preprocessed_data_list:
            print("No preprocessed data found in the attribute, use the data_list input directly")
            preprocessed_data_list = self.data_list
        else:
            preprocessed_data_list = self.preprocessed_data_list
        if not isinstance(output_dir, str):
            raise ValueError("output_dir must be a string")
        
        # Ensure output_dir exists
        os.makedirs(output_dir, exist_ok=True)

        # SET UP TRANSFORMATION MATRICES STORAGE
        if self.hyp_mode in ["spatial", "parcellation", "voxel_correlation"]:
            transformation_matrices = [np.eye(self.n_voxels) for _ in range(self.n_subject)]
        elif self.hyp_mode == "temporal":
            transformation_matrices = [np.eye(self.n_timepoints) for _ in range(self.n_subject)]
                   
        # SET UP PERFORMANCE METRICS STORAGE
        initial_local_disparity = []
        final_local_disparity = []
        initial_local_isc = []
        final_local_isc = []
        
        # SEARCHLIGHT ALIGNMENT
        # Generate all searchlight centers
        x, y, z = np.meshgrid(np.arange(self.image_shape[0]), 
                              np.arange(self.image_shape[1]),
                              np.arange(self.image_shape[2]), indexing="ij")
        centers = np.column_stack((x.ravel(), y.ravel(), z.ravel()))[::self.stride]
        total_centers = len(centers)
        print("Number of centers: ", total_centers)

        # Hyperalign each searchlight
        last_printed = 0
        for center_idx, center in enumerate(centers):
            # Get neighboring voxels and keep only brain coordinates
            local_image_coords = get_searchlight_indices(center, self.image_shape, self.radius)
            local_image_indices = [voxel_tracking(tuple(coord), self.image_shape, "coord_to_index") 
                                    for coord in local_image_coords] #before masking
            index_mapping = create_index_mapping(self.brain_mask)  # Map before and after masking
            local_image_indices = map_indices(local_image_indices, index_mapping)  # Apply mapping
            
            # Remove None values only after applying the mask
            local_image_indices = [idx for idx in local_image_indices if idx is not None]
            if len(local_image_indices) < 50:
                continue
            
            # Extract local data
            if preprocess_mode == "RHA":
                if self.hyp_mode == "spatial":
                    local_image_data = [data[:, local_image_indices] for data in preprocessed_data_list]
            elif preprocess_mode == "CHA":
                if self.hyp_mode == "parcellation":
                    local_image_data = [data[:, local_image_indices] for data in preprocessed_data_list]
                elif self.hyp_mode == "voxel_correlation":
                    local_image_data = [data[np.ix_(local_image_indices, local_image_indices)]
                                       for data in preprocessed_data_list]

            # Perform local hyperalignment
            local_results = self.align(data_list=local_image_data, cal_perf_metric=cal_perf_metric)
            
            # Update transformation matrices
            if self.hyp_mode in ["spatial", "parcellation", "voxel_correlation"]:
                for subj in range(self.n_subject):
                    for i, idx in enumerate(local_image_indices):
                        for j, jdx in enumerate(local_image_indices):
                            transformation_matrices[subj][idx, jdx] += local_results['transformation_matrices'][subj][i, j]
            elif self.hyp_mode == "temporal":
                for subj in range(self.n_subject):
                    transformation_matrices[subj] += local_results['transformation_matrices'][subj]
                
            # Store performance metrics
            if cal_perf_metric: 
                mask = ~np.eye(local_results['initial_disparity_mat'].shape[0], dtype=bool)
                initial_local_disparity.append(local_results['initial_disparity_mat'][mask].mean())
                final_local_disparity.append(local_results['final_disparity_mat'][mask].mean())
                initial_local_isc.append(local_results['initial_isc'][mask].mean())
                final_local_isc.append(local_results['final_isc'][mask].mean())

            # Print progress
            progress = (center_idx + 1) / total_centers * 100
            if progress - last_printed >= 25:
                last_printed += 25
                print(f"Processed {progress:.2f}% searchlights")
        
        # NORMALIZE TRANSFORMATION MATRICES 
        if correct_transmat in ["zscore", "euclidean"]:
            for subj in range(self.n_subject):
                transformation_matrices = normalize(transformation_matrices, method=correct_transmat, axis=0)
        
        # SAVE TRANSFORMATION MATRICES AND ALIGNED DATA
        aligned_data_list = []
        for subj in range(self.n_subject):
            subj_str = subj + 1
            refsubj_str = "common" if self.reference == "common" else str(self.reference + 1).zfill(2)
            
            transmat_path = os.path.join(output_dir, f'transmat_subj{subj_str:02d}_{self.hyp_mode}_{preprocess_mode}_refsubj{refsubj_str}.h5')
            with h5py.File(transmat_path, 'w') as f:
                f.create_dataset('transmat', data=transformation_matrices[subj])
                
            aligned_data = preprocessed_data_list[subj] @ transformation_matrices[subj]
            aligned_data_list.append(aligned_data)
            
            aligned_path = os.path.join(output_dir, f'aligned_subj{subj_str:02d}_{self.hyp_mode}_{preprocess_mode}_refsubj{refsubj_str}.h5')
            with h5py.File(aligned_path, 'w') as f:
                f.create_dataset('aligned_data', data=aligned_data)

        # SAVE PERFORMANCE METRICS
        if cal_perf_metric:
            metrics_file_path = os.path.join(output_dir, f'performance_metrics_{self.hyp_mode}_{preprocess_mode}.h5')
            with h5py.File(metrics_file_path, 'w') as f:
                f.create_dataset('initial_local_disparity', data=initial_local_disparity)
                f.create_dataset('final_local_disparity', data=final_local_disparity)
                f.create_dataset('initial_local_isc', data=initial_local_isc)
                f.create_dataset('final_local_isc', data=final_local_isc)

        # SAVE COMMON MODEL
        common_model = np.mean(aligned_data_list, axis=0)
        common_model_file_path = os.path.join(output_dir, f'commonmodel_{self.hyp_mode}_{preprocess_mode}.h5')
        with h5py.File(common_model_file_path, 'w') as f:
            f.create_dataset('common_model', data=common_model)

        return {
            'aligned_data_list': aligned_data_list,
            'transformation_matrices': transformation_matrices,
            'common_model': common_model,
            'initial_local_disparity': initial_local_disparity if cal_perf_metric else [],
            'final_local_disparity': final_local_disparity if cal_perf_metric else [],
            'initial_local_isc': initial_local_isc if cal_perf_metric else [],
            'final_local_isc': final_local_isc if cal_perf_metric else [],
        }