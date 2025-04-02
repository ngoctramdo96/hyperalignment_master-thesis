import matplotlib.pyplot as plt
import numpy as np
import torch
from hyperalign_searchlight import voxel_tracking

def plot_aligned_matrices(signal_list_before, signal_list_after, common_model=None, n_voxels=100, input_type="voxelxvoxel"):
    """
    Directly visualizes the data matrices before and after alignment using imshow.
    Works with PyTorch tensors.
    
    Args:
        signal_list_before (list): List of PyTorch tensors before alignment
        signal_list_after (list): List of PyTorch tensors after alignment
        common_model (torch.Tensor): Common model tensor if available
        n_voxels (int): Number of voxels to include in visualization
        input_type (str): "voxelxvoxel" or "timexvoxel"
    """
    n_subjects = len(signal_list_before)
    
    # Convert tensors to numpy for visualization
    signal_list_before = [tensor.detach().cpu().numpy() for tensor in signal_list_before]
    signal_list_after = [tensor.detach().cpu().numpy() for tensor in signal_list_after]
    if common_model is not None:
        common_model = common_model.detach().cpu().numpy()
    
    # Select subset of voxels if data is too large
    if signal_list_before[0].shape[1] > n_voxels:
        voxel_indices = np.random.choice(signal_list_before[0].shape[1], n_voxels, replace=False)
        data_subsets = {}
        for i in range(n_subjects):
            data_subsets[f'normalized_data{i}'] = signal_list_before[i][:, voxel_indices]
            data_subsets[f'aligned_data{i}'] = signal_list_after[i][:, voxel_indices]
    else:
        data_subsets = {}
        for i in range(n_subjects):
            data_subsets[f'normalized_data{i}'] = signal_list_before[i]
            data_subsets[f'aligned_data{i}'] = signal_list_after[i]

    # Create figure
    if common_model is not None:
        fig, axes = plt.subplots(2, n_subjects+1, figsize=(6*(n_subjects+1), 10))
    else:
        fig, axes = plt.subplots(2, n_subjects, figsize=(6*n_subjects, 10))
    
    fig.suptitle('Data Matrices Before and After Alignment')

    # Find global min and max for consistent color scaling
    all_data = np.concatenate([arr for arr in data_subsets.values()])
    vmin, vmax = np.min(all_data), np.max(all_data)

    # Plot data matrices
    images = []
    for j in range(n_subjects):
        # Before alignment
        im = axes[0,j].imshow(data_subsets[f'normalized_data{j}'], 
                            cmap='autumn', aspect='auto', vmin=vmin, vmax=vmax)
        axes[0,j].set_title(f'Subject {j} - Before')
        
        if input_type == "timexvoxel":
            axes[0,j].set_xlabel('Voxel')
            axes[0,j].set_ylabel('Time')
        elif input_type == "voxelxvoxel":
            axes[0,j].set_xlabel('Voxel')
            axes[0,j].set_ylabel('Voxel')
            
        images.append(im)
        
        # After alignment
        im = axes[1,j].imshow(data_subsets[f'aligned_data{j}'], 
                            cmap='autumn', aspect='auto', vmin=vmin, vmax=vmax)
        axes[1,j].set_title(f'Subject {j} - After')
        
        if input_type == "timexvoxel":
            axes[1,j].set_xlabel('Voxel')
            axes[1,j].set_ylabel('Time')
        elif input_type == "voxelxvoxel":
            axes[1,j].set_xlabel('Voxel')
            axes[1,j].set_ylabel('Voxel')
            
        images.append(im)
        
    if common_model is not None:
        # Plot common model in the last column
        im = axes[0,n_subjects].imshow(common_model,
                            cmap='autumn', aspect='auto', vmin=vmin, vmax=vmax)
        axes[0,n_subjects].set_title('Common Model')
        images.append(im)
        
        # Duplicate common model plot in bottom row for visual balance
        im = axes[1,n_subjects].imshow(common_model,
                            cmap='autumn', aspect='auto', vmin=vmin, vmax=vmax) 
        axes[1,n_subjects].set_title('Common Model')
        images.append(im)

    # Add colorbars
    fig.colorbar(images[0], ax=axes.ravel().tolist(), orientation='vertical', shrink=0.8, pad=0.02, aspect=30)
    
    plt.show()

def plot_disparity_matrices(initial_disparity_mat, final_disparity_mat):
    """
    Plot initial and final disparity matrices side by side.
    Works with PyTorch tensors.
    
    Args:
        initial_disparity_mat (torch.Tensor): Initial disparity matrix before alignment
        final_disparity_mat (torch.Tensor): Final disparity matrix after alignment
    """
    # Convert tensors to numpy for visualization
    initial_disparity_mat = initial_disparity_mat.detach().cpu().numpy()
    final_disparity_mat = final_disparity_mat.detach().cpu().numpy()
    
    n_subjects = initial_disparity_mat.shape[0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)

    # Find global min and max for consistent color scaling
    vmin = min(initial_disparity_mat.min(), final_disparity_mat.min())
    vmax = max(initial_disparity_mat.max(), final_disparity_mat.max())

    im1 = ax1.imshow(initial_disparity_mat, cmap='autumn', vmin=vmin, vmax=vmax)
    im2 = ax2.imshow(final_disparity_mat, cmap='autumn', vmin=vmin, vmax=vmax)

    fig.colorbar(im1, ax=(ax1, ax2))

    ax1.set_title('Initial Disparity')
    ax1.set_xlabel("Subject")
    ax1.set_xticks(np.arange(n_subjects))
    ax1.set_ylabel("Subject") 
    ax1.set_yticks(np.arange(n_subjects))
    ax2.set_title('Final Disparity')
    ax2.set_xlabel("Subject")
    ax2.set_xticks(np.arange(n_subjects))
    ax2.set_ylabel("Subject")
    ax2.set_yticks(np.arange(n_subjects))
    plt.show()

def plot_isc_matrices(initial_isc_mat, final_isc_mat):
    """
    Plot initial and final ISC matrices side by side.
    Works with PyTorch tensors.
    
    Args:
        initial_isc_mat (torch.Tensor): Initial ISC matrix before alignment
        final_isc_mat (torch.Tensor): Final ISC matrix after alignment
    """
    # Convert tensors to numpy for visualization
    initial_isc_mat = initial_isc_mat.detach().cpu().numpy()
    final_isc_mat = final_isc_mat.detach().cpu().numpy()
    
    n_subjects = initial_isc_mat.shape[0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)

    # Find global min and max for consistent color scaling
    vmin = min(initial_isc_mat.min(), final_isc_mat.min())
    vmax = max(initial_isc_mat.max(), final_isc_mat.max())

    im1 = ax1.imshow(initial_isc_mat, cmap='autumn', vmin=vmin, vmax=vmax)
    im2 = ax2.imshow(final_isc_mat, cmap='autumn', vmin=vmin, vmax=vmax)

    fig.colorbar(im1, ax=(ax1, ax2))

    ax1.set_title('Initial ISC')
    ax2.set_title('Final ISC')
    ax1.set_xlabel("Subject")
    ax1.set_xticks(np.arange(n_subjects))
    ax1.set_ylabel("Subject")
    ax1.set_yticks(np.arange(n_subjects))
    ax2.set_xlabel("Subject")
    ax2.set_xticks(np.arange(n_subjects))
    ax2.set_ylabel("Subject")
    plt.show()

def plot_aligned_signals_voxelwise(signal_list_before, signal_list_after, image_shape=None, voxel_indices=None, 
                         common_model=None, n_voxels=5, input_type="voxelxvoxel"):
    """
    Plots example voxel timecourses before and after alignment.
    Works with PyTorch tensors.
    
    Args: 
        signal_list_before (list): List of PyTorch tensors before alignment
        signal_list_after (list): List of PyTorch tensors after alignment
        image_shape (tuple): Shape of the brain volume (x, y, z, timepoints)
        voxel_indices (list): List of voxel indices to plot
        common_model (torch.Tensor): Common model tensor if available
        n_voxels (int): Number of example voxels to plot
        input_type (str): "voxelxvoxel" or "timexvoxel"
    """
    
    # Convert tensors to numpy for visualization
    signal_list_before = [tensor.detach().cpu().numpy() for tensor in signal_list_before]
    signal_list_after = [tensor.detach().cpu().numpy() for tensor in signal_list_after]
    if common_model is not None:
        common_model = common_model.detach().cpu().numpy()
    
    n_subjects = len(signal_list_before)
    
    # Handle case where n_voxels is greater than number of available voxels
    max_voxels = signal_list_before[0].shape[1]
    if n_voxels > max_voxels:
        n_voxels = max_voxels
        print(f"Warning: Requested {n_voxels} voxels but only {max_voxels} available. Using {max_voxels} voxels.")
    
    # Set up the figure
    fig, axes = plt.subplots(n_voxels, 2, figsize=(10, 10), sharex=True, sharey=True)
    fig.suptitle('Alignment Results: Before vs After')
    
    # Handle case of single voxel plot
    if n_voxels == 1:
        axes = np.array([[axes[0], axes[1]]])
    
    if voxel_indices is None:
        voxel_indices = np.random.choice(signal_list_before[0].shape[1], n_voxels, replace=False)
    
    for i, vox_idx in enumerate(voxel_indices):
        # track location of voxel
        if image_shape is not None:
            voxel_location = voxel_tracking(vox_idx, image_shape, "index_to_coord")
        # Before alignment
        for j in range(n_subjects):
            try:
                color = plt.cm.tab10(j)
                axes[i,0].plot(signal_list_before[j][:,vox_idx], '-', 
                             color=color, label=f'Subject {j}', alpha=0.7)
                
                if input_type == "timexvoxel":
                    axes[i,0].set_xlabel('Time')
                    axes[i,0].set_ylabel('Signal')
                elif input_type == "voxelxvoxel":
                    axes[i,0].set_xlabel('Voxel')
                    axes[i,0].set_ylabel('Correlation')
                    axes[i,0].set_ylim(-1, 1)
                    
            except IndexError as e:
                print(f"Error plotting subject {j} data: {e}")
                continue
        if image_shape is not None: 
            axes[i,0].set_title(f'Before Alignment - Voxel {voxel_location}')
        else:
            axes[i,0].set_title('Before Alignment')

        axes[i,0].legend()
        
        # After alignment  
        for j in range(n_subjects):
            try:
                color = plt.cm.tab10(j)
                axes[i,1].plot(signal_list_after[j][:,vox_idx], '-',
                             color=color, label=f'Subject {j}', alpha=0.7)
                
                if input_type == "timexvoxel":
                    axes[i,1].set_xlabel('Time')
                    axes[i,1].set_ylabel('Signal')
                elif input_type == "voxelxvoxel":
                    axes[i,1].set_xlabel('Voxel')
                    axes[i,1].set_ylabel('Correlation')
                    axes[i,1].set_ylim(-1, 1)
                    
            except IndexError as e:
                print(f"Error plotting aligned subject {j} data: {e}")
                continue
        
        if common_model is not None:
            axes[i,1].plot(common_model[:,vox_idx], '-',
                         color='black', label='Common Model', alpha=0.7)
            axes[i,1].legend()
        
        if image_shape is not None: 
            axes[i,1].set_title(f'After Alignment - Voxel {voxel_location}')
        else:
            axes[i,1].set_title('After Alignment')
        
        axes[i,1].legend()
    
    plt.tight_layout()
    plt.show()

def plot_aligned_signals_timewise(signal_list_before, signal_list_after, image_shape=None, 
                                time_indices=None, common_model=None, n_timepoints=5, 
                                input_type="timexvoxel"):
    """
    Plots example timepoint signals before and after alignment across subjects.
    Works with PyTorch tensors.
    
    Args: 
        signal_list_before (list): List of PyTorch tensors before alignment
        signal_list_after (list): List of PyTorch tensors after alignment
        image_shape (tuple): Shape of the brain volume (x, y, z, timepoints)
        time_indices (list): List of timepoint indices to plot
        common_model (torch.Tensor): Common model tensor if available
        n_timepoints (int): Number of example timepoints to plot
        input_type (str): "voxelxvoxel" or "timexvoxel"
    """
    
    # Convert tensors to numpy for visualization
    signal_list_before = [tensor.detach().cpu().numpy() for tensor in signal_list_before]
    signal_list_after = [tensor.detach().cpu().numpy() for tensor in signal_list_after]
    if common_model is not None:
        common_model = common_model.detach().cpu().numpy()
    
    n_subjects = len(signal_list_before)
    
    # Handle case where n_timepoints is greater than number of available timepoints
    max_timepoints = signal_list_before[0].shape[0]
    if n_timepoints > max_timepoints:
        n_timepoints = max_timepoints
        print(f"Warning: Requested {n_timepoints} timepoints but only {max_timepoints} available. Using {max_timepoints} timepoints.")
    
    # Set up the figure
    fig, axes = plt.subplots(n_timepoints, 2, figsize=(10, 10), sharex=True, sharey=True)
    fig.suptitle('Alignment Results: Before vs After (Time-wise)')
    
    # Handle case of single timepoint plot
    if n_timepoints == 1:
        axes = np.array([[axes[0], axes[1]]])
    
    if time_indices is None:
        time_indices = np.random.choice(signal_list_before[0].shape[0], n_timepoints, replace=False)
    
    for i, time_idx in enumerate(time_indices):
        # Before alignment
        for j in range(n_subjects):
            try:
                color = plt.cm.tab10(j)
                axes[i,0].plot(signal_list_before[j][time_idx,:], '-', 
                              color=color, label=f'Subject {j}', alpha=0.7)
                
                if input_type == "timexvoxel":
                    axes[i,0].set_xlabel('Voxel')
                    axes[i,0].set_ylabel('Signal')
                elif input_type == "voxelxvoxel":
                    axes[i,0].set_xlabel('Voxel')
                    axes[i,0].set_ylabel('Correlation')
                    axes[i,0].set_ylim(-1, 1)
                    
            except IndexError as e:
                print(f"Error plotting subject {j} data: {e}")
                continue
                
        axes[i,0].set_title(f'Before Alignment - Timepoint {time_idx}')
        axes[i,0].legend()
        
        # After alignment  
        for j in range(n_subjects):
            try:
                color = plt.cm.tab10(j)
                axes[i,1].plot(signal_list_after[j][time_idx,:], '-',
                              color=color, label=f'Subject {j}', alpha=0.7)
                
                if input_type == "timexvoxel":
                    axes[i,1].set_xlabel('Voxel')
                    axes[i,1].set_ylabel('Signal')
                elif input_type == "voxelxvoxel":
                    axes[i,1].set_xlabel('Voxel')
                    axes[i,1].set_ylabel('Correlation')
                    axes[i,1].set_ylim(-1, 1)
                    
            except IndexError as e:
                print(f"Error plotting aligned subject {j} data: {e}")
                continue
        
        if common_model is not None:
            axes[i,1].plot(common_model[time_idx,:], '-',
                          color='black', label='Common Model', alpha=0.7)
            axes[i,1].legend()
        
        axes[i,1].set_title(f'After Alignment - Timepoint {time_idx}')
        axes[i,1].legend()
    
    plt.tight_layout()
    plt.show() 