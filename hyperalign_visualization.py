#%%
import matplotlib.pyplot as plt
import numpy as np

#%%
def plot_aligned_signals(signal_list_before, signal_list_after, n_voxels=5, input_type="voxelxvoxel"):
    """
    Plots example voxel timecourses before and after alignment.
    
    Args: 
        signal_list_before (list): List of signal data before alignment
        signal_list_after (list): List of signal data after alignment
        n_voxels (int): Number of example voxels to plot
        input_type (str): "voxelxvoxel" or "timexvoxel"
    """
    
    n_subjects = len(signal_list_before)
    
    # Handle case where n_voxels is greater than number of available voxels
    max_voxels = signal_list_before [0].shape[1]
    if n_voxels > max_voxels:
        n_voxels = max_voxels
        print(f"Warning: Requested {n_voxels} voxels but only {max_voxels} available. Using {max_voxels} voxels.")
    
    # Set up the figure
    fig, axes = plt.subplots(n_voxels, 2, figsize=(10, 10), sharex=True, sharey=True)
    fig.suptitle('Alignment Results: Before vs After')
    
    # Handle case of single voxel plot
    if n_voxels == 1:
        axes = np.array([[axes[0], axes[1]]])
    
    # Randomly select voxels to plot
    voxel_indices = np.random.choice(signal_list_before[0].shape[1], n_voxels, replace=False)
    
    for i, vox_idx in enumerate(voxel_indices):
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
                    
            except IndexError as e:
                print(f"Error plotting subject {j} data: {e}")
                continue

        axes[i,0].set_title(f'Before Alignment - Voxel {vox_idx}')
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
                    
            except IndexError as e:
                print(f"Error plotting aligned subject {j} data: {e}")
                continue
                
        axes[i,1].set_title(f'After Alignment - Voxel {vox_idx}')
        axes[i,1].legend()
    
    plt.tight_layout()
    plt.show()

#%%
def plot_aligned_matrices(signal_list_before, signal_list_after, n_voxels=100, input_type="voxelxvoxel"):
    """
    Directly visualizes the data matrices before and after alignment using imshow.
    
    Args:
        result (dict): Results from procrustes_hyperalign
        n_voxels (int): Number of voxels to include in visualization (to keep plot manageable)
        input_type (str): "voxelxvoxel" or "timexvoxel"
    """
    n_subjects = len(signal_list_before)
    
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

    # Add colorbars
    for ax, im in zip(axes.flat, images):
        plt.colorbar(im, ax=ax)

    plt.tight_layout()
    plt.show()
