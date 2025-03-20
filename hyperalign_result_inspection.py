#%%

# INSPECT EACH METHOD INDIVIDUALLY
# COMPARE RESULTS BETWEEN METHODS

normalized_data = []
for img in [img0, img1]:
    data_mat = create_data_matrix(img)
    data_mat_normalized = euclidean_normalize(data_mat)
    normalized_data.append(data_mat_normalized)

aligned_data = []
for i, img in enumerate([img0, img1]):
    img_aligned = normalized_data[i] @ results['transformation_matrices'][i]
    aligned_data.append(img_aligned)
    
common_model = np.mean(aligned_data, axis=0)
    
plot_aligned_signals(normalized_data, aligned_data, common_model=common_model, input_type="voxelxvoxel")
plot_aligned_matrices(normalized_data, aligned_data, common_model=common_model, input_type="voxelxvoxel")

# plot initial and final local ISC
# plt.figure(figsize=(10, 5))
# plt.plot(results['initial_local_isc'], label="initial")
# plt.plot(results['final_local_isc'], label="final")
# plt.title("Local ISC")
# plt.legend()
# plt.show()

# # plot initial and final local disparity
# plt.figure(figsize=(10, 5))
# plt.plot(results['initial_local_disparity'], label="initial")
# plt.plot(results['final_local_disparity'], label="final")
# plt.title("Local Disparity")
# plt.legend()
# plt.show()

# print('Initial mean of all local disparity: ', np.mean(results['initial_local_disparity']))
# print('Final mean of all local disparity: ', np.mean(results['final_local_disparity']))

# print('Initial mean of all local ISC: ', np.mean(results['initial_local_isc']))
# print('Final mean of all local ISC: ', np.mean(results['final_local_isc']))

# whole brain ISC and disparity

disparity_matrix_before = calculate_disparity_matrix(normalized_data)
disparity_matrix_after = calculate_disparity_matrix(aligned_data)
isc_matrix_before = calculate_isc_matrix(normalized_data)
isc_matrix_after = calculate_isc_matrix(aligned_data)

print("Disparity before: ", disparity_matrix_before[0, 1])
print("Disparity after: ", disparity_matrix_after[0, 1])
print("ISC before: ", isc_matrix_before[0, 1])
print("ISC after: ", isc_matrix_after[0, 1])

plot_disparity_matrices(disparity_matrix_before, disparity_matrix_after)
plot_isc_matrices(isc_matrix_before, isc_matrix_after)

