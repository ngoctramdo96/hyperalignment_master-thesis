#%%
import os 
import nibabel as nib
from hyperalign_searchlight import *
from hyperalign_procrustes import *
from hyperalign_visualization import *
from hyperalign_perfmetrics import *
# Check where warnings are coming from, if from conn_mat, it's ok since the nan or inf values are set to 0 later 
# import warnings
# warnings.filterwarnings("error")


#%%
##### PATH AND SETUP #####
#########################

base_path = "D:/nsd_tram/natural-scenes-dataset"
nds_MNInorm_dir = os.path.join(base_path, "nsddata_timeseries_MNInormalized")

output_dir = os.path.join(base_path, "output")
os.makedirs(output_dir, exist_ok=True)

#%%
##### LOAD DATA #####
#####################

res = 5 
sess = 21
run = 1
subj0 = 1
subj1 = 2 

img0 = nib.load(
        os.path.join(nds_MNInorm_dir, f"subj{subj0:02d}_timeseries_session{sess:02d}_run{run:02d}-MNI{res}mm-masked.nii.gz")
    )

img1 = nib.load(
        os.path.join(nds_MNInorm_dir, f"subj{subj1:02d}_timeseries_session{sess:02d}_run{run:02d}-MNI{res}mm-masked.nii.gz")
    )

#%%
##### HYPERALIGNMENT 2 SUBJECTS with SUBJECT 1 as REFERENCE #####
#################################################################

fr = 15
to = 25
img0 = img0.slicer[fr:to, fr:to, fr:to, :]
img1 = img1.slicer[fr:to, fr:to, fr:to, :]

results = searchlight_hyperalign(
    [img0, img1],
    image_shape=img1.shape, 
    radius=1,
    stride=2,
    method="RHA",
    iterations=3,
    normalize_method="euclidean",
    ref_subject=0,
    save_transmat=False
)
#%%

normalized_data = []
for img in [img0, img1]:
    data_mat = create_data_matrix(img)
    data_mat_normalized = euclidean_normalize(data_mat)
    normalized_data.append(data_mat_normalized)

aligned_data = []
for i, img in enumerate([img0, img1]):
    img_aligned = normalized_data[i] @ results['transformation_matrices'][i]
    aligned_data.append(img_aligned)
    
plot_aligned_signals(normalized_data, aligned_data)
plot_aligned_matrices(normalized_data, aligned_data)

#%%
# plot initial and final local ISC
plt.plot(results['initial_local_isc'], label="initial")
plt.plot(results['final_local_isc'], label="final")
plt.title("Local ISC")
plt.legend()
plt.show()

# plot initial and final local disparity
plt.plot(results['initial_local_disparity'], label="initial")
plt.plot(results['final_local_disparity'], label="final")
plt.title("Local Disparity")
plt.legend()
plt.show()

print('Initial mean of all local disparity: ', np.mean(results['initial_local_disparity']))
print('Final mean of all local disparity: ', np.mean(results['final_local_disparity']))

print('Initial mean of all local ISC: ', np.mean(results['initial_local_isc']))
print('Final mean of all local ISC: ', np.mean(results['final_local_isc']))

#%%
# whole brain ISC and disparity

# FIX ME: print seem to give all 0 
disparity_matrix_before = calculate_disparity_matrix(normalized_data)
disparity_matrix_after = calculate_disparity_matrix(aligned_data)
isc_matrix_before = calculate_isc_matrix(normalized_data)
isc_matrix_after = calculate_isc_matrix(aligned_data)

print("Disparity before: ", disparity_matrix_before[0, 1])
print("Disparity after: ", disparity_matrix_after[0, 1])
print("ISC before: ", isc_matrix_before[0, 1])
print("ISC after: ", isc_matrix_after[0, 1])

# First plot for disparity matrices
fig1, axs1 = plt.subplots(1, 2, figsize=(12, 5))
all_data1 = [disparity_matrix_before, disparity_matrix_after]
vmin1 = min([np.min(data) for data in all_data1])
vmax1 = max([np.max(data) for data in all_data1])

im0 = axs1[0].imshow(disparity_matrix_before, cmap='autumn', vmin=vmin1, vmax=vmax1)
axs1[0].set_title("Disparity before")

im1 = axs1[1].imshow(disparity_matrix_after, cmap='autumn', vmin=vmin1, vmax=vmax1)
axs1[1].set_title("Disparity after")

plt.tight_layout()
cbar1 = fig1.colorbar(im0, ax=axs1, orientation='vertical', fraction=0.02, pad=0.04)
plt.show()

# Second plot for ISC matrices
fig2, axs2 = plt.subplots(1, 2, figsize=(12, 5))
all_data2 = [isc_matrix_before, isc_matrix_after]
vmin2 = min([np.min(data) for data in all_data2])
vmax2 = max([np.max(data) for data in all_data2])

im2 = axs2[0].imshow(isc_matrix_before, cmap='viridis', vmin=vmin2, vmax=vmax2)
axs2[0].set_title("ISC before")

im3 = axs2[1].imshow(isc_matrix_after, cmap='viridis', vmin=vmin2, vmax=vmax2)
axs2[1].set_title("ISC after")

plt.tight_layout()
cbar2 = fig2.colorbar(im2, ax=axs2, orientation='vertical', fraction=0.02, pad=0.04)
plt.show()
#%%















