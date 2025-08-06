from gpu_hyperalign_utils import *
from math import prod
import os 
import cupy as cp

class HyperAlign:
    """
    A class for preprocessing and aligning fMRI data for hyperalignment.

    This class supports two hyperalignment modes:
    - Regular Hyperalignment (RHA) on timeseries data
    - Connectivity-based Hyperalignment (CHA) on correlation matrices
    
    After hyperalignment, it applies Procrustes alignment to a given reference.

    Parameters
    ----------
    data_batch : cupy.ndarray
        5D array of fMRI data with shape (n_subjects, x, y, z, n_timepoints).
        Represents multiple subjects' 3D brain volumes over time.
    
    reference : str "common" or cupy.ndarray
        The reference subject to which other subjects will be aligned via Procrustes analysis.
        If "common", an iterative process will be done to calculate a representational subject. 
    
    hyp_mode : str (default="spatial")
        Mode of hyperalignment. 
        Options include "spatial" for RHA and "parcellation" or "voxel_correlation" for CHA. 
    
    brain_mask : cupy.ndarray, optional
        Boolean or binary mask of shape (x, y, z) indicating brain voxels to consider.
        If provided, the number of voxels is computed as the sum of True values.
    
    image_shape : tuple or None, optional
        The shape of individual fMRI volumes (x, y, z). If None, it is inferred from the data.
    
    atlas : cupy.ndarray, optional
        Optional atlas information for region-based CHA.
        If hyp_mode set to "parcellation", this must be provided.  
    
    preprocessed_data : cupy.ndarray, optional
        3D Array with shape (n_subjects, n_timepoints, n_voxels)  for RHA
                        or  (n_subjects, targets, n_voxels) for CHA
                        or  (n_subjects, n_voxels, n_voxels) for CHA
                        to store or provide preprocessed data if already available.

    Attributes
    ----------
    s. Parameters and:
    n_subject : int
        Number of subjects in the data batch.
    n_voxels : int
        Number of voxels considered for alignment (either from mask or volume).
    n_timepoint : int
        Number of timepoints in each fMRI timeseries.
    """
    
    def __init__(self, data_batch, reference, hyp_mode="spatial", 
                 brain_mask=None, image_shape=None, atlas=None,
                 output_dir=None, preprocessed_data=None):

        self.data_batch = data_batch
        self.preprocessed_data = preprocessed_data
        self.reference = reference
        self.brain_mask = brain_mask
        self.atlas = atlas
        self.hyp_mode = hyp_mode
        self.output_dir = output_dir

        self.image_shape = image_shape if image_shape is not None else data_batch.shape[1:]
        self.n_subjects, x, y, z, self.n_timepoint = data_batch.shape

        if self.brain_mask is not None:
            self.n_voxels = cp.sum(self.brain_mask)
        else:
            self.n_voxels = x * y * z

    def preprocess_inputs_RHA(self, normalize_method="zscore", save=True):
        """
        Preprocess fMRI data for RHA: reshape + brain mask + normalize 

        Parameters
        ----------
        normalize_method : str, optional
            The normalization method to apply to the timeseries data. 
            Must be one of:
            - "zscore": z-score normalization (zero mean, unit variance)
            - "euclidean": normalize each timeseries by its Euclidean norm
            Default is "zscore".
        
        output_dir : str or None, optional
            Directory path to save preprocessed subject data.
            If None, data is not saved to disk.

        Returns
        -------
        data_normalized : cupy.ndarray with shape (n_subjects, n_timepoints, n_voxels)
        """
        # VALIDATE INPUTS #
        valid_modes = {"spatial"}
        if self.hyp_mode not in valid_modes:
            raise ValueError(f"hyp_mode must be one of {valid_modes} for RHA")
        
        valid_methods = {"zscore", "euclidean"}
        if normalize_method not in valid_methods:
            raise ValueError(f"normalize_method must be one of {valid_methods}")
            
        # Step 1: Reshape data
        if self.data_batch[0].ndim == 4:
            data_reshaped = reshape_data(self.data_batch)
        else:
            data_reshaped = self.data_batch

        # Step 2: Apply brain mask
        if self.brain_mask is not None:
            data_masked = brain_masking(data_reshaped, self.brain_mask)

        # Step 3: Normalize data
        data_normalized = normalize(
            data_masked,
            method=normalize_method,
            within="columns"
        )

        # Save data
        if save:
            for subject in range(self.n_subjects):
                subj_str = subject+1
                prep_path = os.path.join(self.output_dir, f'ori_hyp_prep_subj{subj_str:02d}_{self.hyp_mode}.h5')
                cp.save(prep_path, data_normalized[subject])  # saves as .npy file

        self.preprocessed_data = data_normalized
        return data_normalized
    
    def preprocess_inputs_CHA(self, normalize_method="fisher_z", output_dir=None, save=True):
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
        if self.data_batch[0].ndim == 4:
            # Step 1: Reshape data only if 4D
            data_reshaped = reshape_data(self.data_batch)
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
            within="columns"
        ) 

        # Step 4: Compute connectivity matrices
        if (self.hyp_mode == "parcellation") and (self.atlas is None):
            raise ValueError(f"Please provide atlas for parcellation method (alignment input is connectivity matrix with shape targetxvoxel)")
        elif (self.hyp_mode == "voxel_correlation") and (self.atlas is not None):
            print("Input for alignment is the connectivity matrices of voxel correlation. Atlas will not be used.")
        elif (self.hyp_mode == "voxel_correlation") and (self.atlas is None):
            preprocessed_data = calculate_connectivity_matrix(data_normalized, target_batch=None)
        elif (self.hyp_mode == "parcellation") and (self.atlas is not None):
            target_batch = define_targets(data_normalized, self.atlas, brain_mask=self.brain_mask)

            preprocessed_data = calculate_connectivity_matrix(data_normalized, target_batch)

        # step 5: Normalize connectivity matrix
        self.preprocessed_data = normalize(preprocessed_data, method=normalize_method, within="columns")

        # Save data
        if save:
            for subject in range(self.n_subjects):
                subj_str = subject+1
                prep_path = os.path.join(self.output_dir, f'ori_hyp_prep_subj{subj_str:02d}_{self.hyp_mode}.npy')
                cp.save(prep_path, data_normalized[subject])  # saves as .npy file
            
        return self.preprocessed_data


    def align(self, cal_perf_metrics=True, preprocessed_data=None, # for using inside searchlight 
              svd_mode="truncated", svd_components=30, svd_variance_threshold=0.8):
        """
        Perform hyperalignment on preprocessed fMRI data.
        Aligns data to a common model (iterative mean) or a specific subject's data,
        depending on the reference specified during initialization.
        """

        if preprocessed_data is None:
            preprocessed_data = self.preprocessed_data
            n_subjects, n_voxels = int(self.n_subjects), int(self.n_voxels)
        else:
            n_subjects, n_voxels = preprocessed_data.shape[1:]

        transformation_matrices = cp.empty((n_subjects, n_voxels, n_voxels))
        aligned_data = cp.empty(preprocessed_data.shape)
        common_model = cp.empty(preprocessed_data.shape[1:])

        # HYPERALIGNMENT TO COMMON MODEL
        if self.reference == "common":
            # FIRST ITERATION: Iteratively align each subject to mean of previously aligned data
            aligned_data[0, :, :] = preprocessed_data[0, :, :]

            for i, data in enumerate(preprocessed_data[1:, :, :]):
                reference = cp.mean(aligned_data, axis=0)
                
                # import numpy as np
                # data = np.array([[[1, 2],[3, 4]],
                #                  [[5, 6],[7, 8]],
                #                  [[9, 10],[11, 12]]])
                # mean_data = np.mean(data, axis=0)
                # print(mean_data)
                
                R = calculate_transmat(data, reference, svd_mode, 
                                       n_components=svd_components, 
                                       variance_threshold=svd_variance_threshold, 
                                       max_components=50)
                aligned_data[i+1,:,:] = data @ R
                
            # SUBSEQUENT ITERATIONS: Refine alignment by aligning each subject to the mean of all previously aligned data
            for iter in range(2):
                reference = cp.mean(aligned_data, axis=0)

                for i, data in enumerate(preprocessed_data):
                    R = calculate_transmat(data, reference, svd_mode,
                                           n_components=svd_components, 
                                           variance_threshold=svd_variance_threshold, 
                                           max_components=50)
                    aligned_data[i,:,:] = data @ R
                    
                    # Store transformation matrix if last iteration
                    if iter == 1:  
                        transformation_matrices[i] = R
            
            # COMMON MODEL as the last iteration's reference
            common_model = reference
        
        # HYPERALIGNMENT TO A SPECIFIC SUBJECT
        else:
            reference = preprocessed_data[self.reference, :, :]
            for i, data in enumerate(preprocessed_data):
                R = calculate_transmat(data, reference, svd_mode,
                                       n_components=svd_components, 
                                       variance_threshold=svd_variance_threshold, 
                                       max_components=50)
                aligned_data[i,:,:] = data @ R
                transformation_matrices[i] = R

            common_model = reference
        
        # CALCULATE PERFORMANCE METRICS
        perf_metrics = {}
        if cal_perf_metrics:
            # disparity 
            perf_metrics["initial_disparity"] = calculate_disparity_matrix(preprocessed_data)   
            perf_metrics["final_disparity"] = calculate_disparity_matrix(aligned_data)

            # isc
            perf_metrics["initial_isc"] = calculate_isc(preprocessed_data, isc_type="row", ref_subject=self.reference, fisher_z=False)
            perf_metrics["final_isc"] = calculate_isc(aligned_data, isc_type="row", ref_subject=self.reference, fisher_z=False)
            
            if self.hyp_mode == "spatial":
                perf_metrics["initial_isc_rep_geo"] = calculate_isc_rep_geometry(preprocessed_data, ref_subject=self.reference, fisher_z=False)
                perf_metrics["final_isc_rep_geo"] = calculate_isc_rep_geometry(aligned_data, ref_subject=self.reference, fisher_z=False)

        return {
            'aligned_data': aligned_data,
            'transformation_matrices': transformation_matrices,
            'common_model': common_model,
            'perf_metrics': perf_metrics
        }
    

# fix me: working here-make this gpu, make gpu first, then test, then try to optimize by using both cpu and gpu 
class SL_HyperAlign(HyperAlign):   
    def __init__(self, data_batch, reference, stride, radius, 
                 hyp_mode="spatial", brain_mask=None, atlas=None, 
                 image_shape=None, output_dir=None):
        """
        Initialize the SL_HyperAlign class.
        """
        super().__init__(data_batch, reference=reference, hyp_mode=hyp_mode, 
                        brain_mask=brain_mask, atlas=atlas, 
                        output_dir=output_dir, image_shape=image_shape)
        self.stride = stride
        self.radius = radius 
            
    def sl_align(self, correct_transmat="zscore", cal_perf_metrics=True, svd_mode="truncated", 
                 svd_components=30, svd_variance_threshold=0.8):
        """
        
        """
        # Input validation
        valid_correct_transmat = {"zscore", "euclidean"}
        if correct_transmat not in valid_correct_transmat:
            raise ValueError(f"correct_transmat must be one of {valid_correct_transmat}")
        if self.preprocessed_data is None or self.preprocessed_data.size == 0:
            print("No preprocessed data found in the attribute" \
            "Assume the input is already preprocessed use the data_list input directly")
            preprocessed_data = self.data_batch
        else:
            preprocessed_data = self.preprocessed_data

        # Ensure output_dir exists
        os.makedirs(self.output_dir, exist_ok=True)

        # SET UP TRANSFORMATION MATRICES STORAGE
        transformation_matrices = cp.stack([cp.eye(int(self.n_voxels)) for _ in range(self.n_subjects)])
          
        # SET UP PERFORMANCE METRICS STORAGE
        perf_metrics = {}

        # SEARCHLIGHT ALIGNMENT
        # Generate all searchlight centers
        x, y, z = cp.meshgrid(cp.arange(self.image_shape[0]), 
                              cp.arange(self.image_shape[1]),
                              cp.arange(self.image_shape[2]), indexing="ij")
        centers = cp.column_stack((x.ravel(), y.ravel(), z.ravel()))[::self.stride]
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
            
            # Extract local data
            if self.hyp_mode == "spatial":
                if (len(local_image_indices) > self.n_timepoints):
                    local_image_data = preprocessed_data[:, :, local_image_indices ]
                else:
                    continue
                
            elif self.hyp_mode == "parcellation":
                if len(local_image_indices) > len(cp.unique(self.atlas)):
                    local_image_data = preprocessed_data[:, :, local_image_indices ]
                else:
                    continue
                
            elif self.hyp_mode == "voxel_correlation":
                i, j = cp.ix_(local_image_indices, local_image_indices)
                local_image_data = preprocessed_data[:, i, j] #select a square submatrix

                # TEST
                # preprocessed_data = cp.array([
                #     [[ 0,  1,  2,  3],
                #     [ 4,  5,  6,  7],
                #     [ 8,  9, 10, 11],
                #     [12, 13, 14, 15]],

                #     [[10, 11, 12, 13],
                #     [14, 15, 16, 17],
                #     [18, 19, 20, 21],
                #     [22, 23, 24, 25]]
                # ])

                # # Indices we want to extract (rows and columns 1 and 3)
                # local_image_indices = [1, 3]
                # i, j = cp.ix_(local_image_indices, local_image_indices)

                # local_image_data = preprocessed_data[:, i, j]
                # print(local_image_data)

            # Perform local hyperalignment
            local_results = self.align(preprocessed_data=local_image_data, 
                                       cal_perf_metrics=cal_perf_metrics,
                                       svd_mode=svd_mode,
                                       svd_components=svd_components,
                                       svd_variance_threshold=svd_variance_threshold)
            
            # Update transformation matrices
            for subj in range(self.n_subjects):
                for i, idx in enumerate(local_image_indices):
                    for j, jdx in enumerate(local_image_indices):
                        transformation_matrices[subj,idx,jdx] += local_results['transformation_matrices'][subj, i, j]

                
            # Store performance metrics
            if cal_perf_metrics: 
                mask = ~cp.eye(local_results['perf_metrics']['initial_disparity'].shape[0], dtype=bool)
                
                for key in ['initial_local_disparity', 'final_local_disparity']:
                    base_key = key.replace('local_', '')
                    perf_metrics[key] = local_results['perf_metrics'][base_key][mask].mean()
                
                if self.hyp_mode == "parcellation":
                    for key in ['initial_local_isc', 'final_local_isc']:
                        base_key = key.replace('local_', '')
                        perf_metrics[key] = cp.mean(local_results['perf_metrics'][base_key])
                
                elif self.hyp_mode == "spatial": 
                    for key in ['initial_local_isc', 'final_local_isc', 'initial_local_isc_rep_geo', 'final_local_isc_rep_geo']:
                        base_key = key.replace('local_', '')
                        perf_metrics[key] = cp.mean(local_results['perf_metrics'][base_key])

            # Print progress
            progress = (center_idx + 1) / total_centers * 100
            if progress - last_printed >= 5:
                last_printed += 5
                print(f"Processed {progress:.2f}% searchlights")
        
        # NORMALIZE TRANSFORMATION MATRICES 
        for subj in range(self.n_subjects):
            transformation_matrices = normalize(transformation_matrices, method=correct_transmat, within="columns")
    
        # SAVE TRANSFORMATION MATRICES, ALIGNED DATA AND PREPROCESSED DATA
        aligned_data_list = []
        for subj in range(self.n_subjects):
            subj_str = subj + 1
            refsubj_str = "common" if self.reference == "common" else str(self.reference + 1).zfill(2)
            
            transmat_path = os.path.join(self.output_dir, f'transmat_subj{subj_str:02d}_{self.hyp_mode}_refsubj{refsubj_str}.h5')
            # with h5py.File(transmat_path, 'w') as f:
            #     f.create_dataset('transmat', data=transformation_matrices[subj])
                
            aligned_data = preprocessed_data[subj] @ transformation_matrices[subj]
            aligned_data_list.append(aligned_data)
            
            aligned_path = os.path.join(self.output_dir, f'aligned_subj{subj_str:02d}_{self.hyp_mode}_refsubj{refsubj_str}.h5')
            # with h5py.File(aligned_path, 'w') as f:
            #     f.create_dataset('aligned_data', data=aligned_data)

        # SAVE PERFORMANCE METRICS
        # if cal_perf_metrics:
        #     metrics_file_path = os.path.join(self.output_dir, f'performance_metrics_{self.hyp_mode}.h5')
        #     with h5py.File(metrics_file_path, 'w') as f:
        #         perf_group = f.create_group('perf_metrics')
        #         for key, value in perf_metrics.items():
        #             perf_group.create_dataset(key, data=value)

        # SAVE COMMON MODEL
        common_model = cp.mean(cp.stack(aligned_data_list), axis=0)
        # common_model_file_path = os.path.join(self.output_dir, f'commonmodel_{self.hyp_mode}.h5')
        # with h5py.File(common_model_file_path, 'w') as f:
        #     f.create_dataset('common_model', data=common_model)

        return {
            'aligned_data': aligned_data_list,
            'transformation_matrices': transformation_matrices,
            'common_model': common_model,
            'perf_metrics': perf_metrics if cal_perf_metrics else []
        }