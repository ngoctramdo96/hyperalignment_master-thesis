


    
#%%
###### CROSS-VALIDATION
transmat = []
for i in subject_list:
    if reference == "common":
        reference_str = reference
    else:
        reference = f'{reference+1:02d}'

    file_path = os.path.join(output_dir, f'transmat_subj{i+1:02d}_parcellation_refsubj{reference_str}.h5')
    with h5py.File(file_path, 'r') as f:
        # print("Keys: %s" % f.keys())
        transmat.append(f['transmat'][:])

test_data = [nib.load(
        os.path.join(input_path, 
                     f"subj{subject+1:02d}_timeseries_session{sess:02d}_run{run_test:02d}_prep.nii.gz")
                     ).get_fdata() for subject in subject_list]

preprocessed_test_data = HyperAlign(test_data, 
                                    reference=reference, 
                                    hyp_mode=hyp_mode, 
                                    brain_mask=brain_mask,
                                    atlas=atlas).preprocess_inputs_CHA(normalize_method=normalize_method)

aligned_data_list_test = [preprocessed_test_data[subj] @ transmat[subj] for subj in range(len(transmat))]

#%%
############
# ISC before and after alignment
data_bef_test = preprocessed_test_data
data_aft_test = aligned_data_list_test

if len(subject_list) > 2:
    isc_before = calculate_isc(data_bef_test, isc_type="row", ref_subject = reference, fisher_z=False)
    isc_after = calculate_isc(data_aft_test, isc_type="row", ref_subject = reference, fisher_z=False)
    title = f"ISC before and after between one subject and the reference: {reference}"
else:
    isc_before = calculate_matrix_correlation(data_bef_test[0], data_bef_test[1], mode="row")
    isc_after = calculate_matrix_correlation(data_aft_test[0], data_aft_test[1], mode="row")
    title = f"ISC before and after between 2 subjects"


plt.figure(figsize=(10, 6))
plt.scatter(isc_before, isc_after, label='Before vs After', color='purple', marker='o', s=1)
plt.plot([-1,1], [-1,1], color='red', linestyle='--')
plt.title('ISC Before vs ISC After Alignment')
plt.xlabel('ISC Before')
plt.ylabel('ISC After')
plt.legend()
plt.show()

print("Mean ISC before", np.mean(isc_before))
print("Mean ISC after", np.mean(isc_after))

#%%
# Check correlation between train and test
all_isc = []
for subject in subject_list:
    isc_train_test = calculate_matrix_correlation(data_bef_train[subject], data_bef_test[subject], mode="row")
    all_isc.append(np.mean(isc_train_test))