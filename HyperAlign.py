from HyperAlign_utils import *
from math import prod
import os 
import cupy as cp
import numpy as np
import h5py

class HyperAlign:
    def __init__(self, data_batch, reference, hyp_mode="spatial", 
                 brain_mask=None, image_shape=None, atlas=None,
                 output_dir=None, preprocessed_data=None):
        """
        Hyperalignment for multi-subject fMRI data.

        Aligns subject data to a common representational  or to one reference subject using a specified
        hyperalignment mode ("spatial", "parcellation" - need atlas, "voxel_correlation"). 
        Supports brain masking, preprocessing data for hyperalignment, and output saving.
        """

        self.data_batch = data_batch
        self.preprocessed_data = preprocessed_data
        self.reference = reference
        self.brain_mask = brain_mask
        self.atlas = atlas
        self.hyp_mode = hyp_mode

        self.image_shape = image_shape if image_shape is not None else data_batch.shape[1:]
        self.n_subjects, x, y, z, self.n_t = data_batch.shape # t is timepoint/target

        if self.brain_mask is not None:
            self.n_voxels = cp.sum(self.brain_mask)
        else:
            self.n_voxels = x * y * z

    def preprocess_inputs_RHA(self, save=False, output_dir=None):
        """
        Preprocess fMRI data for RHA: reshape, mask, and normalize.

        Parameters
        ----------
        normalize_method (str): "zscore" or "euclidean" (default: "zscore").

        Returns
        -------
        cupy.ndarray: Preprocessed data of shape (n_subjects, n_timepoints, n_voxels).
        """

        # VALIDATE INPUTS #
        valid_modes = {"spatial"}
        if self.hyp_mode not in valid_modes:
            raise ValueError(f"hyp_mode must be {valid_modes} for RHA")
        
        # Ensure dir exists
        os.makedirs(output_dir, exist_ok=True)
            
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
            method="zscore",
            within="columns"
        )

        # SAVE
        if save:
            for subj in range(self.n_subjects):
                subj_str = f'{subj+1:02d}'
                prep_path = os.path.join(output_dir, f'prep_subj{subj_str}_{self.hyp_mode}.h5')
                with h5py.File(prep_path, 'w') as f:
                    f.create_dataset('prep_data', data=data_normalized[subj, :, :])
        else:
            self.preprocessed_data = data_normalized

        del self.data_batch

    
    def preprocess_inputs_CHA(self, normalize_method="fisher_z", save=False, output_dir=None):
        """
        Preprocess fMRI data for CHA: reshape, mask, normalize (zscore), compute connectivity, normalize (zscore or fisher_z)
        Computes voxel-to-voxel or target-to-voxel (using an atlas) connectivity matrices and applies final normalization to the resulting matrices.

        Parameters
        ----------
        normalize_method (str): Normalization method: "zscore" or "fisher_z" (default: "fisher_z").

        Returns
        -------
        cupy.ndarray: Preprocessed connectivity matrices (n_subjects, targets, voxels) or (n_subjects, voxels, voxels)
        """

        # VALIDATION normalize methods
        valid_modes = {"parcellation", "voxel_correlation"}
        if self.hyp_mode not in valid_modes:
            raise ValueError(f"hyp_mode must be one of {valid_modes} for CHA")
        
        valid_methods = {"zscore", "fisher_z"}
        if normalize_method not in valid_methods:
            raise ValueError(f"normalize_method must be one of {valid_methods}")
        
        # Ensure dir exists
        os.makedirs(output_dir, exist_ok=True)

        # Step 1: Reshape data
        if self.data_batch[0].ndim == 4:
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
        if self.hyp_mode == "parcellation":
            if self.atlas is None:
                raise ValueError("Please provide atlas for parcellation method (alignment input is connectivity matrix with shape targetxvoxel)")
            else:
                target_batch = define_targets(data_normalized, self.atlas, brain_mask=self.brain_mask)
                preprocessed_data = calculate_connectivity_matrix(data_normalized, target_batch)

        elif self.hyp_mode == "voxel_correlation":
            if self.atlas is not None:
                print("Input for alignment is the connectivity matrices of voxel correlation. Atlas will not be used.")
            preprocessed_data = calculate_connectivity_matrix(data_normalized, target_batch=None)


        # Step 5: Normalize connectivity matrix
        data_normalized2 = normalize(preprocessed_data, method=normalize_method, within="columns")

        # SAVE: 
        if save:
            for subj in range(self.n_subjects):
                subj_str = f'{subj+1:02d}'
                prep_path = os.path.join(output_dir, f'prep_subj{subj_str}_{self.hyp_mode}.h5')
                with h5py.File(prep_path, 'w') as f:
                    f.create_dataset('prep_data', data=data_normalized2[subj, :, :])
        else:
            self.preprocessed_data = data_normalized2
        
        del self.data_batch

    def align(self, cal_perf_metrics=True, preprocessed_data=None, # for using inside searchlight 
              svd_mode="truncated", svd_max_components=100, svd_variance_threshold=0.8):
        """
        Perform hyperalignment across subjects.

        Parameters
        ----------
        cal_perf_metrics (bool) If True, computes alignment quality metrics. Default is True.
        preprocessed_data (array) Preprocessed input data to align. If None, uses self.preprocessed_data.
        svd_mode (str) SVD mode for dimensionality reduction ("truncated" or "full").
        svd_components (int) Number of components to retain if using truncated SVD. Default is 30.
        svd_variance_threshold (int) Variance threshold for adaptive component selection. Default is 0.8.

        Returns
        -------
        dict: Dictionary containing:
        - 'aligned_data': aligned fMRI data
        - 'Rs': transformation matrices
        - 'common_model': shared model reference
        - 'perf_metrics': performance metrics (if calculated)
        """

        if preprocessed_data is None:
            preprocessed_data = cp.array(self.preprocessed_data)
            n_subjects, n_voxels = int(self.n_subjects), int(self.n_voxels)
        else:
            n_subjects, _, n_voxels = preprocessed_data.shape

        # PREPARE STORAGE
        Rs = cp.empty((n_subjects, n_voxels, n_voxels))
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
                                       max_components=svd_max_components, 
                                       variance_threshold=svd_variance_threshold)
                aligned_data[i+1,:,:] = data @ R
                
            # SUBSEQUENT ITERATIONS: Refine alignment by aligning each subject to the mean of all previously aligned data
            for iter in range(2):
                reference = cp.mean(aligned_data, axis=0)

                for i, data in enumerate(preprocessed_data):
                    R = calculate_transmat(data, reference, svd_mode,
                                           max_components=svd_max_components, 
                                           variance_threshold=svd_variance_threshold)
                    aligned_data[i,:,:] = data @ R
                    
                    # Store transformation matrix if last iteration
                    if iter == 1:
                        Rs[i] = R 
                        
            # COMMON MODEL as the last iteration's reference
            common_model = reference
        
        # HYPERALIGNMENT TO A SPECIFIC SUBJECT
        else:
            reference = preprocessed_data[self.reference, :, :]
            for i, data in enumerate(preprocessed_data):
                R = calculate_transmat(data, reference, svd_mode,
                                       max_components=svd_max_components,
                                       variance_threshold=svd_variance_threshold)
                aligned_data[i,:,:] = data @ R
                Rs[i] = R

            common_model = reference
        
        # CALCULATE PERFORMANCE METRICS
        perf_metrics = {}
        if cal_perf_metrics:
            # disparity 
            perf_metrics["initial_disparity"] = calculate_disparity_matrix(preprocessed_data).get()  
            perf_metrics["final_disparity"] = calculate_disparity_matrix(aligned_data).get()

            # isc
            perf_metrics["initial_isc"] = calculate_isc(preprocessed_data, isc_type="row", ref_subject=self.reference, fisher_z=False).get()
            perf_metrics["final_isc"] = calculate_isc(aligned_data, isc_type="row", ref_subject=self.reference, fisher_z=False).get()
            
            if self.hyp_mode == "spatial":
                perf_metrics["initial_isc_rep_geo"] = calculate_isc_rep_geometry(preprocessed_data, ref_subject=self.reference, fisher_z=False).get()
                perf_metrics["final_isc_rep_geo"] = calculate_isc_rep_geometry(aligned_data, ref_subject=self.reference, fisher_z=False).get()

        # Pull data to CPU and clean
        aligned_data = aligned_data.get()
        Rs = Rs.get()
        common_model = common_model.get()

        clean_gpu_memory(keep_vars=None)

        return {
            'aligned_data': aligned_data,
            'Rs': Rs,
            'common_model': common_model,
            'perf_metrics': perf_metrics
        }
    
class SL_HyperAlign(HyperAlign):   

    """
    Searchlight-based Hyperalignment.

    Extends HyperAlign to apply alignment within local spherical regions
    defined by a given radius and stride.
    """

    def __init__(self, data_batch, reference, stride, radius, 
                 hyp_mode="spatial", brain_mask=None, atlas=None, image_shape=None):
        """
        Initialize the SL_HyperAlign class.
        """
        super().__init__(data_batch, reference=reference, hyp_mode=hyp_mode, 
                        brain_mask=brain_mask, atlas=atlas, image_shape=image_shape)
        self.stride = stride
        self.radius = radius 
        self.n_t = data_batch.shape[-1]            

    def sl_align(self, correct_R=True, cal_perf_metrics=True, svd_mode="truncated", 
                 svd_max_components=100, svd_variance_threshold=0.8, 
                 prep_data_dir=None, output_dir=None):
        """
        Run searchlight-based hyperalignment across the brain.

        Applies local alignment within spherical searchlights, aggregates transformation
        matrices, and saves aligned data, transformation matrices, common model and local performance metrics.

        Parameters
        ----------
        correct_R (bool) Whether to zscore within columns for R.
        cal_perf_metrics (bool) Whether to compute and save local performance metrics. Default is True.
        svd_mode (str) SVD strategy for dimensionality reduction. Default is "truncated".
        svd_components (int) Number of SVD components to retain. Default is 30.
        svd_variance_threshold (float) Variance threshold for adaptive SVD. Default is 0.8.
        """

        # Ensure dir exists
        os.makedirs(output_dir, exist_ok=True)

        # SET UP STORAGE
        # transformation matrices and open preprocessed data 
        prep_files = []
        R_files = []

        for subject in range(self.n_subjects):
            subj_str = f"{subject+1:02d}"

            # --- Preprocessed input files ---
            prep_path = os.path.join(prep_data_dir, f'prep_subj{subj_str}_{self.hyp_mode}.h5')
            prep_files.append(h5py.File(prep_path, 'r'))

            # --- Transformation matrix output files ---
            ref_str = f"{self.reference+1:02d}" if self.reference != "common" else "common_model"
            R_path = os.path.join(output_dir, f'R_subj{subj_str}_{self.hyp_mode}_ref{ref_str}.h5')
            
            R_file = h5py.File(R_path, 'w')
            R_file.create_dataset('R', data=np.eye(int(self.n_voxels), dtype='float32'))
            R_files.append(R_file)

        # common model
        if self.reference == "common":
            shape = prep_files[0]['prep_data'].shape
            common_model_path = os.path.join(output_dir, f'commonmodel_{self.hyp_mode}.h5')
            common_model_file = h5py.File(common_model_path, 'w')
            common_model_file.create_dataset('common_model', data=np.zeros(shape=shape, dtype='float32'))


        # performance metrics
        perf_metrics = {}

        # SEARCHLIGHT ALIGNMENT

        # Generate searchlight centers
        x, y, z = cp.meshgrid(cp.arange(self.image_shape[0]), 
                              cp.arange(self.image_shape[1]),
                              cp.arange(self.image_shape[2]), indexing="ij")
        centers = cp.column_stack((x.ravel(), y.ravel(), z.ravel()))[::self.stride]
        total_centers = len(centers)
        print("Number of centers: ", total_centers)

        # Hyperalign each searchlight
        last_printed = 0
        for center_idx, center in enumerate(centers):

            # Print progress
            progress = (center_idx) / total_centers * 100
            if progress - last_printed >= 5:
                last_printed += 5
                print(f"Processed {progress:.2f}% searchlights")

            # Get neighboring voxels and keep only brain coordinates
            local_image_coords = get_searchlight_indices(center, self.image_shape, self.radius)
            local_image_indices = [voxel_tracking(tuple(coord), self.image_shape, "coord_to_index")
                                    for coord in local_image_coords] #before masking
            index_mapping = create_index_mapping(self.brain_mask)  # Map before and after masking
            local_image_indices = map_indices(local_image_indices, index_mapping).get()  # Apply mapping

            # Remove -1 values - correspond to non-brain voxels, then skip loop if no indices found 
            local_image_indices = [idx for idx in local_image_indices if idx != -1]
            if not local_image_indices:
                continue 

            # Extract local data
            if self.hyp_mode in ["spatial", "parcellation"]:
                data_shape = prep_files[0]['prep_data'][:, local_image_indices].shape
            else:  # voxel_correlation
                i, j = np.ix_(local_image_indices, local_image_indices)
                data_shape = prep_files[0]['prep_data'][i, j].shape

            local_image_data = cp.empty((self.n_subjects, *data_shape), dtype=cp.float32)

            for subj in range(self.n_subjects):
                if self.hyp_mode in ["spatial", "parcellation"]:
                    preprocessed_data = prep_files[subj]['prep_data'][:, local_image_indices]
                elif self.hyp_mode == "voxel_correlation":
                    i, j = np.ix_(local_image_indices, local_image_indices)
                    preprocessed_data = prep_files[subj]['prep_data'][i, j]
                
                local_image_data[subj] = cp.asarray(preprocessed_data)


            # Perform local hyperalignment
            local_results = self.align(preprocessed_data=local_image_data, 
                                       cal_perf_metrics=cal_perf_metrics,
                                       svd_mode=svd_mode,
                                       svd_max_components=svd_max_components,
                                       svd_variance_threshold=svd_variance_threshold)
            
            del local_image_data

            # Update transformation matrices and common model
            for subj in range(self.n_subjects):
                current_R = R_files[subj]['R'][:]

                for i, idx in enumerate(local_image_indices):
                    for j, jdx in enumerate(local_image_indices):
                        current_R[idx, jdx] += local_results['Rs'][subj, i, j]
                        
                R_files[subj]['R'][:] = current_R

            if self.reference == "common":
                for i, idx in enumerate(local_image_indices):
                    common_model_file['common_model'][:, idx] += local_results['common_model'][:, i]
            

            # Store local performance metrics
            if cal_perf_metrics: 
                mask = ~np.eye(local_results['perf_metrics']['initial_disparity'].shape[0], dtype=bool)
                
                for key in ['initial_local_disparity', 'final_local_disparity']:
                    base_key = key.replace('local_', '')
                    mean_value = local_results['perf_metrics'][base_key][mask].mean()
                    perf_metrics.setdefault(key, []).append(mean_value)
                
                if self.hyp_mode == "parcellation":
                    for key in ['initial_local_isc', 'final_local_isc']:
                        base_key = key.replace('local_', '')
                        metric = local_results['perf_metrics'][base_key]
                        mean_value = np.nanmean(metric) if metric.size != 0 and np.any(~np.isnan(metric)) else np.nan
                        perf_metrics.setdefault(key, []).append(mean_value)

                elif self.hyp_mode == "spatial": 
                    for key in ['initial_local_isc', 'final_local_isc', 'initial_local_isc_rep_geo', 'final_local_isc_rep_geo']:
                        base_key = key.replace('local_', '')
                        metric = local_results['perf_metrics'][base_key]
                        mean_value = np.nanmean(metric) if metric.size != 0 and np.any(~np.isnan(metric)) else np.nan
                        perf_metrics.setdefault(key, []).append(mean_value)

        print(f"Processed 100% searchlights")


        # CALCULATE AND SAVE FINAL RESULTS
        for subj in range(self.n_subjects):
            # normalize transformation matrices
            R = R_files[subj]['R'][:]
            if correct_R:
                R = normalize(cp.array(R), within="columns").get()
            
            # normalize common model
                if self.reference == "common":
                    common_model = common_model_file['common_model'][:]
                    common_model = normalize(cp.array(common_model), within="columns").get()

            # save 
            R_files[subj]['R'][:] = R
            common_model_file['common_model'][:] = common_model

            # perform alignment and save aligned data
            preprocessed_data = prep_files['prep_data'][:]
            aligned_data = preprocessed_data @ R
            
            subj_str = f"{subj+1:02d}" 
            ref_str = f"{self.reference+1:02d}" if self.reference != "common" else "common_model"
            aligned_path = os.path.join(output_dir, f'aligned_subj{subj_str}_{self.hyp_mode}_refsubj-{ref_str}.h5')
            with h5py.File(aligned_path, 'w') as f:
                f.create_dataset('aligned_data', data=aligned_data)

        # save performance metrics 
        if cal_perf_metrics:
            metrics_file_path = os.path.join(output_dir, f'perf_metrics_{self.hyp_mode}.h5')
            with h5py.File(metrics_file_path, 'w') as f:
                for key, value in perf_metrics.items():
                    f.create_dataset(key, data=value)

        # Close all transformation files
        for f in R_files:
            f.close()

        # Close all input HDF5 files
        for f in prep_files:
            f.close()

        # Close common model file if used
        if self.reference == "common":
            common_model_file.close()

        clean_gpu_memory(keep_vars=None)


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