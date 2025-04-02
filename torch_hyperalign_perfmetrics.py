import torch

def cal_isc(data_list, mode='feature'):
    """
    Calculate the ISC between all pairs of subjects in the data list using PyTorch tensors.
    
    Parameters:
    data_list : list of torch.Tensor
        Each entry is a subject's fMRI data matrix (shape: time points x voxels).
    mode : str, optional (default='feature')
        The mode of ISC calculation:
        - 'feature': Calculate ISC between features (voxels) across time points
        - 'timepoint': Calculate ISC between time points across features
    
    Returns:
    isc_mat : torch.Tensor
        A matrix (n_subjects x n_subjects) containing ISC values.
    """
    n_subjects = len(data_list)
    isc_mat = torch.zeros((n_subjects, n_subjects), device=data_list[0].device)
    
    for i in range(n_subjects):
        for j in range(n_subjects):
            if mode == 'feature':
                # Calculate feature-wise ISC
                num_features = data_list[i].shape[1]
                isc = torch.zeros(num_features, device=data_list[0].device)
                for k in range(num_features):
                    x = data_list[i][:, k]
                    y = data_list[j][:, k]
                    x_centered = x - x.mean()
                    y_centered = y - y.mean()
                    corr = torch.sum(x_centered * y_centered) / (torch.sqrt(torch.sum(x_centered**2)) * torch.sqrt(torch.sum(y_centered**2)))
                    isc[k] = corr
                isc_mat[i,j] = torch.mean(isc)  # Average over all features/voxels
                
            elif mode == 'timepoint':
                # Calculate timepoint-wise ISC
                num_timepoints = data_list[i].shape[0]
                isc = torch.zeros(num_timepoints, device=data_list[0].device)
                for t in range(num_timepoints):
                    x = data_list[i][t, :]
                    y = data_list[j][t, :]
                    x_centered = x - x.mean()
                    y_centered = y - y.mean()
                    corr = torch.sum(x_centered * y_centered) / (torch.sqrt(torch.sum(x_centered**2)) * torch.sqrt(torch.sum(y_centered**2)))
                    isc[t] = corr
                isc_mat[i, j] = torch.mean(isc)  # Average over time points
            else:
                raise ValueError("Mode must be either 'feature' or 'timepoint'")
    
    return isc_mat

def cal_disparity_matrix(data_list):
    """
    Calculate the disparity (Frobenius norm between two matrices) between all pairs of subjects in the data list using PyTorch tensors.
    
    Parameters:
    data_list : list of torch.Tensor
        Each entry is a subject's fMRI data matrix (shape: time points x voxels).
    
    Returns:
    disparity_mat : torch.Tensor
        A matrix (n_subjects x n_subjects) containing disparity values.
    """
    n_subjects = len(data_list)
    disparity_mat = torch.zeros((n_subjects, n_subjects), device=data_list[0].device)
    
    for i in range(n_subjects):
        for j in range(n_subjects):
            # Calculate Frobenius norm using PyTorch
            disparity_mat[i,j] = torch.norm(data_list[i] - data_list[j], p='fro')
    
    return disparity_mat 