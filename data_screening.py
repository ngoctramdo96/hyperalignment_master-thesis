#%%
# LOAD PACKAGES AND DEFINE PATH
import numpy as np
import matplotlib.pyplot as plt
import nibabel as nib
from nilearn import plotting, image
import os

base_path = os.getcwd()
data_dir = os.path.join(base_path, "natural-scenes-dataset", "nsddata_timeseries")
norm_dir = os.path.join(base_path, "natural-scenes-dataset", "nsddata_timeseries_MNInormalized")
transform_dir = os.path.join(base_path, "natural-scenes-dataset", "nsddata", "ppdata")

#%%
# DEFINE DATA
sub = "01"
sess = "21"
run = "01"
transform_dir = os.path.join(base_path, "natural-scenes-dataset", "nsddata", "ppdata", f'subj{sub}', "transforms")

# resting_path =nib.load(os.path.join(
#     data_dir, f"subj{sub}", f"timeseries_session{sess}_run{run}.nii.gz"
#     ))

#%%
# LOAD DATA
resting_path =nib.load(os.path.join(
    norm_dir, f"subj{sub}_timeseries_session{sess}_run{run}-func1pt8-to-MNI-cubic.nii.gz"
    ))


print(resting_path.shape)
print(resting_path.header.get_zooms())
print(resting_path.header.get_xyzt_units())


#%%
# PLOT SOME SLICES

slices = image.index_img(resting_path, np.arange(0, 8, 2))

for slice in image.iter_img(slices):
    plotting.plot_img(slice, display_mode="ortho")

#%% 
# PLOT SOME TIMESERIES
resting_df = resting_path.get_fdata()
for x in np.arange(50, 200, 1):
    voxel = resting_df[x, 30, 20, :]
    plt.plot(voxel)#, label=f"X={x}")
    plt.legend()
plt.show()

for y in np.arange(0, 10, 1):
    voxel = resting_df[y, 35, 40, :]
    plt.plot(voxel)
    # plt.legend()
plt.show()

for z in np.arange(20, 40, 1):
    voxel = resting_df[35, 35, z, :]
    plt.plot(voxel)
    # plt.legend()
plt.show()


# TEST: check voxel with no activity --> conclusion: outside of the brain
# plt.imshow(resting_df[:, :, 50, 100])
# plt.scatter(2, 40, color='red', label="Voxel (2, 50, 40)", marker='x', s=100)
# plt.show()

# plt.imshow(resting_df[:, 40, :, 100])
# plt.scatter(2, 50, color='red', label="Voxel (2, 50, 40)", marker='x', s=100)

#%%
# NORMALIZED AND PLOT TIMESEIRES, INSPECT CORRELATION

#check the variance of voxel activity over time
timeseries = resting_df.reshape(-1, resting_df.shape[-1]).T

mean = timeseries.mean(axis=0)
std = timeseries.std(axis=0)
std_safe = np.where(std == 0, 1, std) #deal with voxel with constant activity or no activity at all

timeseries_norm = (timeseries - mean) / std_safe


#TEST reshape
# array_4d = np.arange(24).reshape(2, 2, 2, 3)
# print(f'Original array: {array_4d}')
# print(f'Original array shape: {array_4d.shape}')
# array_4d_reshaped = array_4d.reshape(-1, array_4d.shape[-1]).T
# print(f'Original array - fist element of the last dim: {array_4d[:,:,:, 0]}')
# print(f'Reshaped array shape: {array_4d_reshaped.shape}')
# print(f'Reshaped array - fist element of the last dim: {array_4d_reshaped[:, 0]}')

for i in np.arange(50000, 60000, 1000):
    plt.plot(timeseries[:, i], label=f'Voxel {i}')
    plt.title('Original timeseries')
    plt.legend()
plt.show()

for i in np.arange(50000, 60000, 1000):
    plt.plot(timeseries_norm[:, i], label=f'Voxel {i}')
    plt.title('Normalized timeseries')
    plt.legend()
plt.show()

#check correlation of activity pattern 
corr_matrix = np.corrcoef(timeseries_norm)
plt.imshow(corr_matrix, cmap="coolwarm")
plt.colorbar()
plt.title("Voxel Activity Correlation Matrix")
plt.xlabel("Voxel Index")
plt.ylabel("Voxel Index")


#%%
#check the frequence that contribute the most to the signal
TR = resting_path.header.get_zooms()[3]

#transfer time domain signal to frequency domain 
# return trieout frequency (wrapping rate around the circle), f component in the formula 
# return magnitude and amplitude of f 

test_voxel=timeseries_norm[:, 59000]
fft_result = np.fft.fft(test_voxel)

# gives the frequencies (f) in Hz (cycles per second) that the FFT will "try out"
# f(k) = k/(N*TR) for k=0, 1, 2, ..., N/2
# f(k) = k/(N*TR) for k=0, -1, -2, ..., -N/2
# N is the number of timepoins 
freq = np.fft.fftfreq(test_voxel.shape[0], d=TR)

#magnitude show the contribution of each tried out f 
magnitude = np.abs(fft_result)

plt.plot(freq, magnitude)
plt.show()

plt.plot(freq, fft_result.real, freq, fft_result.imag)
plt.show()

#%%
# Screen tranformation files 
data =nib.load(os.path.join(
    transform_dir, "func1pt8-to-MNI.nii.gz"
    ))


print(data.shape)
print(data.header.get_zooms())
print(data.header)
print(data.affine)

#%%
## TEST AREA ##
import numpy as np
affine = np.diag([1]*3 + [1])
