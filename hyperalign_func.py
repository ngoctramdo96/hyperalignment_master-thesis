import numpy as np



























######################################
########### ARCHIEVED ################
######################################

# def NormalizeVoxel(signal):
#     """
#      This function normalizes the input signal to have 0 mean and unit variance within each voxel over time.
#      Formula: (Signal-Mean)/Sqrt(Sum(Square of Signal)) - denominator is Euclidean norm for 2D vector
#      Effect: Mean of signal within each voxel is 1, unit variance but variance is not 1
     
#      signal: voxel x time 
#      normed_signal: voxel x time  
#      mean_vector: mean for each voxel
#      norm_vector : norm for each voxel
     
#     """

#     if np.any(np.isnan(signal)):
#         print('there are NaNs in the data matrix. Replacing with 0')
        
#     signal[np.isnan(signal)] = 0
    
#     #reshape to time x voxel for ease the handling:
#     signal = signal.T
#     mean_vector = np.mean(signal, axis=0, keepdims=True)
#     normed_signal = signal - mean_vector
#     norm_vector = np.linalg.norm(normed_signal, axis=0, keepdims=True)
#     norm_vector[norm_vector == 0] = 1e-116
#     normed_signal = normed_signal / norm_vector

#     return normed_signal.T


# # TEST
# array = np.arange(12).reshape(4,3)
# array_transpose = array.T
# mean_vector = np.mean(array_transpose, axis=0, keepdims=True)
# normed_signal_1 = array_transpose - mean_vector
# normed_signal_2 = normed_signal_1 / 2
# normed_signal_2.T
