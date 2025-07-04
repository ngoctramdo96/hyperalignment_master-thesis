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
        Default is 'spatial'.
    preprocessed_data_list : list, optional
        A list of preprocessed 2D NumPy arrays, set by preprocessing methods or empty
    """
    def __init__(self, data_list, reference, hyp_mode="spatial", brain_mask=None, image_shape=None, atlas = None, preprocessed_data_list=[]):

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

        if atlas is not None:
            atlas = np.asarray(atlas)
            if atlas.ndim not in (1, 3):
                raise ValueError("atlas must be a 1D or 3D array")
        
        valid_modes = {"spatial", "voxel_correlation", "parcellation"}
        if hyp_mode not in valid_modes:
            raise ValueError(f"hyp_mode must be one of {valid_modes}")

        self.data_list = data_list
        self.preprocessed_data_list = preprocessed_data_list
        self.reference = reference
        self.brain_mask = brain_mask
        self.atlas = atlas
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

    def preprocess_inputs_RHA(self, normalize_method="zscore", output_dir=None):
        """
        Preprocess fMRI data for regular hyperalignment (RHA), returning timeseries.

        Parameters
        ----------
        normalize_method : str, optional
            The normalization method, either 'zscore' or 'euclidean'. Default is 'zscore'.
        """
        # VALIDATE INPUTS #
        valid_modes = {"spatial"}
        if self.hyp_mode not in valid_modes:
            raise ValueError(f"hyp_mode must be one of {valid_modes} for RHA")
        
        valid_methods = {"zscore", "euclidean"}
        if normalize_method not in valid_methods:
            raise ValueError(f"normalize_method must be one of {valid_methods}")
            
        # Step 1: Reshape data
        if self.data_list[0].ndim == 4:
            # Step 1: Reshape data only if 4D
            data_reshaped = reshape_data(self.data_list)
        else:
            data_reshaped = self.data_list

        # Step 2: Apply brain mask
        if self.brain_mask is not None:
            data_masked = brain_masking(data_reshaped, self.brain_mask)

        # Step 3: Normalize data
        data_normalized = normalize(
            data_masked,
            method=normalize_method,
            axis=0
        )

        # Save data
        for subject in range(len(self.data_list)):
            subj_str = subject+1
            prep_path = os.path.join(output_dir, f'oriprep_subj{subj_str:02d}_{self.hyp_mode}.h5')
            with h5py.File(prep_path, 'w') as f:
                f.create_dataset('oriprep_data', data=data_normalized[subject])

        self.preprocessed_data_list = data_normalized
        return data_normalized

    def preprocess_inputs_CHA(self, normalize_method="fisher_z", output_dir=None):
        """
        Preprocess fMRI data for connectivity-based hyperalignment (CHA), returning connectivity matrices.

        If an atlas is provided, targets are generated by averaging voxels within atlas regions;
        otherwise, voxel-to-voxel connectivity matrices are computed.

        Parameters
        ----------
        normalize_method : str, optional
            The normalization method, either 'zscore', 'euclidean', 'fisher_z'. Default is 'fisher_z'.
        """
        # VALIDATION normalize methods
        valid_modes = {"parcellation", "voxel_correlation"}
        if self.hyp_mode not in valid_modes:
            raise ValueError(f"hyp_mode must be one of {valid_modes} for CHA")
        
        valid_methods = {"zscore", "euclidean", "fisher_z"}
        if normalize_method not in valid_methods:
            raise ValueError(f"normalize_method must be one of {valid_methods}")

        # Step 1: Reshape data
        if self.data_list[0].ndim == 4:
            # Step 1: Reshape data only if 4D
            data_reshaped = reshape_data(self.data_list)
        else:
            print("Please make sure the input data has shape time x voxel")

        # Step 2: Apply brain mask
        data_processed = data_reshaped
        if self.brain_mask is not None:
            data_processed = brain_masking(data_reshaped, self.brain_mask)

        # Step 3: Normalize data
        data_normalized = normalize(
            data_processed,
            method="zscore",
            axis=0
        ) 

        # Step 4: Compute connectivity matrices
        if (self.hyp_mode == "parcellation") and (self.atlas is None):
            raise ValueError(f"Please provide atlas for parcellation method (alignment input is connectivity matrix with shape targetxvoxel)")
        elif (self.hyp_mode == "voxel_correlation") and (self.atlas is not None):
            print("Input for alignment is the connectivity matrices of voxel correlation. Atlas will not be used.")
        elif (self.hyp_mode == "voxel_correlation") and (self.atlas is None):
            preprocessed_data_list = calculate_connectivity_matrix(data_normalized, target_list=None)
        elif (self.hyp_mode == "parcellation") and (self.atlas is not None):
            target_list = define_targets(data_normalized, self.atlas, brain_mask=self.brain_mask)
            if not target_list:
                raise ValueError("No valid target time series generated from atlas")

            preprocessed_data_list = calculate_connectivity_matrix(data_normalized, target_list)

        # step 5: Normalize connectivity matrix 
        self.preprocessed_data_list = normalize(preprocessed_data_list, method=normalize_method, axis=0)

        # Save data
        for subject in range(len(self.data_list)):
            subj_str = subject+1
            prep_path = os.path.join(output_dir, f'oriprep_subj{subj_str:02d}_{self.hyp_mode}.h5')
            with h5py.File(prep_path, 'w') as f:
                f.create_dataset('oriprep_data', data=data_normalized[subject])
        
        return self.preprocessed_data_list

    def align(self, cal_perf_metrics=True, preprocessed_data_list=[], svd_mode="truncated", svd_components=30, svd_variance_threshold=0.8):
        """
        Perform hyperalignment on preprocessed fMRI data.
        Aligns data to a common model (iterative mean) or a specific subject's data,
        depending on the reference specified during initialization.
        """
        # VALIDATION data_list
        if preprocessed_data_list is None:
            data_list = self.preprocessed_data_list
            
        if len(preprocessed_data_list) == 0:
            raise ValueError("Please assign the preprocessed_data_list attribute or using preprocess method to calculate one")
        
        for data in preprocessed_data_list:
            if not isinstance(data, np.ndarray) or data.ndim != 2:
                raise ValueError("Each item in preprocessed_data_list must be a 2D NumPy array")


        # HYPERALIGNMENT TO COMMON MODEL
        if self.reference == "common":
            # FIRST ITERATION: Iteratively align each subject to mean of previously aligned data
            print('Iter1')
            aligned_data_list = [preprocessed_data_list[0]] 
            for data in preprocessed_data_list[1:]:
                reference = np.mean(aligned_data_list, axis=0)
                R = calculate_transmat(data, reference, svd_mode, 
                                       n_components=svd_components, 
                                       variance_threshold=svd_variance_threshold, 
                                       max_components=50)
                aligned_data_list.append(data @ R)
                
            # SUBSEQUENT ITERATIONS: Refine alignment by aligning each subject to the mean of all previously aligned data
            transformation_matrices = []
            for iter in range(2):
                print(f'Iter{iter+2}')
                reference = np.mean(aligned_data_list, axis=0)
                aligned_data_list = []
                for data in preprocessed_data_list:
                    R = calculate_transmat(data, reference, svd_mode,
                                           n_components=svd_components, 
                                           variance_threshold=svd_variance_threshold, 
                                           max_components=50)
                    aligned_data_list.append(data @ R)
                    
                    # Store transformation matrix if last iteration
                    if iter == 1:  
                        transformation_matrices.append(R)
            
            # COMMON MODEL as the last iteration's reference
            common_model = reference
        
        # HYPERALIGNMENT TO A SPECIFIC SUBJECT
        else:
            reference = preprocessed_data_list[self.reference]
            aligned_data_list = []
            transformation_matrices = []
            for data in preprocessed_data_list:
                R = calculate_transmat(data, reference, svd_mode,
                                       n_components=svd_components, 
                                       variance_threshold=svd_variance_threshold, 
                                       max_components=50)
                aligned_data_list.append(data @ R)
                transformation_matrices.append(R)
            common_model = reference
        
        # CALCULATE PERFORMANCE METRICS
        perf_metrics = {}
        if cal_perf_metrics:
            # disparity 
            perf_metrics["initial_disparity"] = calculate_disparity_matrix(preprocessed_data_list)   
            perf_metrics["final_disparity"] = calculate_disparity_matrix(aligned_data_list)

            # isc
            perf_metrics["initial_isc"] = calculate_isc(preprocessed_data_list, isc_type="row", ref_subject=self.reference, fisher_z=False)
            perf_metrics["final_isc"] = calculate_isc(aligned_data_list, isc_type="row", ref_subject=self.reference, fisher_z=False)
            
            if self.hyp_mode == "spatial":
                perf_metrics["initial_isc_rep_geo"] = calculate_isc_rep_geometry(preprocessed_data_list, ref_subject=self.reference, fisher_z=False)
                perf_metrics["final_isc_rep_geo"] = calculate_isc_rep_geometry(aligned_data_list, ref_subject=self.reference, fisher_z=False)

        return {
            'aligned_data_list': aligned_data_list,
            'transformation_matrices': transformation_matrices,
            'common_model': common_model,
            'perf_metrics': perf_metrics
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
        Default is 'spatial'.
    preprocessed_data_list : list, optional
        A list of preprocessed 2D NumPy arrays, set by preprocessing methods or manually. 
    stride : int
        Step size for selecting searchlight centers.
    radius : int
        Radius of the searchlight cube in voxel units.
    """     
    def __init__(self, data_list, reference, stride, radius, hyp_mode="spatial", brain_mask=None, atlas=None, image_shape=None):
        """
        Initialize the SL_HyperAlign class.
        Raises
        ------
        ValueError
            If `stride` or `radius` is invalid, or if parent class initialization fails.
        """
        super().__init__(data_list, reference=reference, hyp_mode=hyp_mode, brain_mask=brain_mask, atlas=atlas, image_shape=image_shape)

        if not isinstance(stride, int) or stride <= 0:
            raise ValueError("stride must be a positive integer")
        if not isinstance(radius, int) or radius < 0:
            raise ValueError("radius must be a non-negative integer")
        self.stride = stride 
        self.radius = radius
            
    def sl_align(self, output_dir, correct_transmat="zscore", cal_perf_metrics=True, svd_mode="truncated", svd_components=30, svd_variance_threshold=0.8):
        """
        Perform searchlight-based hyperalignment on preprocessed fMRI data.

        Applies hyperalignment to local voxel neighborhoods defined by searchlight centers,
        aggregates transformation matrices, and saves results to HDF5 files.

        Parameters
        ----------
        output_dir : str
            Directory to save output HDF5 files (must exist or be created).
        correct_transmat : str, optional
            Normalization method for transformation matrices: 'zscore' or 'euclidean'.
            Default is 'zscore'.
        cal_perf_metrics : bool, optional
            If True, calculates inter-subject correlation (ISC) and disparity metrics for each
            searchlight. Default is True.
        """
        # Input validation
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
        transformation_matrices = [np.eye(self.n_voxels) for _ in range(self.n_subject)]
          
        # SET UP PERFORMANCE METRICS STORAGE
        perf_metrics = {}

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
            
            # Extract local data
            if self.hyp_mode == "spatial":
                if (len(local_image_indices) > self.n_timepoints):
                    local_image_data = [data[:, local_image_indices] for data in preprocessed_data_list]
                else:
                    continue
                
            elif self.hyp_mode == "parcellation":
                if len(local_image_indices) > len(np.unique(self.atlas)):
                    local_image_data = [data[:, local_image_indices] for data in preprocessed_data_list]
                else:
                    continue
                
            elif self.hyp_mode == "voxel_correlation":
                local_image_data = [data[np.ix_(local_image_indices, local_image_indices)]
                                    for data in preprocessed_data_list]

            # Perform local hyperalignment
            local_results = self.align(preprocessed_data_list=local_image_data, 
                                       cal_perf_metrics=cal_perf_metrics,
                                       svd_mode=svd_mode,
                                       svd_components=svd_components,
                                       svd_variance_threshold=svd_variance_threshold)
            
            # Update transformation matrices
            for subj in range(self.n_subject):
                for i, idx in enumerate(local_image_indices):
                    for j, jdx in enumerate(local_image_indices):
                        transformation_matrices[subj][idx, jdx] += local_results['transformation_matrices'][subj][i, j]

                
            # Store performance metrics
            if cal_perf_metrics: 
                mask = ~np.eye(local_results['perf_metrics']['initial_disparity'].shape[0], dtype=bool)
                
                for key in ['initial_local_disparity', 'final_local_disparity']:
                    base_key = key.replace('local_', '')
                    perf_metrics[key] = local_results['perf_metrics'][base_key][mask].mean()
                
                if self.hyp_mode == "parcellation":
                    for key in ['initial_local_isc', 'final_local_isc']:
                        base_key = key.replace('local_', '')
                        perf_metrics[key] = np.mean(local_results['perf_metrics'][base_key])
                
                elif self.hyp_mode == "spatial": 
                    for key in ['initial_local_isc', 'final_local_isc', 'initial_local_isc_rep_geo', 'final_local_isc_rep_geo']:
                        base_key = key.replace('local_', '')
                        perf_metrics[key] = np.mean(local_results['perf_metrics'][base_key])

            # Print progress
            progress = (center_idx + 1) / total_centers * 100
            if progress - last_printed >= 5:
                last_printed += 5
                print(f"Processed {progress:.2f}% searchlights")
        
        # NORMALIZE TRANSFORMATION MATRICES 
        if correct_transmat in ["zscore", "euclidean"]:
            for subj in range(self.n_subject):
                transformation_matrices = normalize(transformation_matrices, method=correct_transmat, axis=0)
        
        # SAVE TRANSFORMATION MATRICES, ALIGNED DATA AND PREPROCESSED DATA
        aligned_data_list = []
        for subj in range(self.n_subject):
            subj_str = subj + 1
            refsubj_str = "common" if self.reference == "common" else str(self.reference + 1).zfill(2)
            
            transmat_path = os.path.join(output_dir, f'transmat_subj{subj_str:02d}_{self.hyp_mode}_refsubj{refsubj_str}.h5')
            with h5py.File(transmat_path, 'w') as f:
                f.create_dataset('transmat', data=transformation_matrices[subj])
                
            aligned_data = preprocessed_data_list[subj] @ transformation_matrices[subj]
            aligned_data_list.append(aligned_data)
            
            aligned_path = os.path.join(output_dir, f'aligned_subj{subj_str:02d}_{self.hyp_mode}_refsubj{refsubj_str}.h5')
            with h5py.File(aligned_path, 'w') as f:
                f.create_dataset('aligned_data', data=aligned_data)

        # SAVE PERFORMANCE METRICS
        if cal_perf_metrics:
            metrics_file_path = os.path.join(output_dir, f'performance_metrics_{self.hyp_mode}.h5')
            with h5py.File(metrics_file_path, 'w') as f:
                perf_group = f.create_group('perf_metrics')
                for key, value in perf_metrics.items():
                    perf_group.create_dataset(key, data=value)

        # SAVE COMMON MODEL
        common_model = np.mean(aligned_data_list, axis=0)
        common_model_file_path = os.path.join(output_dir, f'commonmodel_{self.hyp_mode}.h5')
        with h5py.File(common_model_file_path, 'w') as f:
            f.create_dataset('common_model', data=common_model)

        return {
            'aligned_data_list': aligned_data_list,
            'transformation_matrices': transformation_matrices,
            'common_model': common_model,
            'perf_metrics': perf_metrics if cal_perf_metrics else []
        }