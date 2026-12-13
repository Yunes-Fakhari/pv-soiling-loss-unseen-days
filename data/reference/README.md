# Paper inputs

- `paper_features.csv.gz` contains 72 cell shares for each of the 11,632 sampled images, with timestamps and loss labels. The `stable` flag identifies the 9,902 labels that pass the temporal checks. Fixed LODO and the repeated splits fit PBI-Loss from these features.
- `sensitivity_shares.npz` contains matching per-image cell shares for the CLAHE and mask variants. The nested evaluation selects settings and fits coefficients again.
- `no_clahe_features.csv.gz` supplies shares for the ablation of contrast enhancement.
- `paired_train.csv.gz` preserves the original 9,596 training rows used in the CNN comparison. The comparison script checks the uncompressed SHA-256 digest.
- `paired_extra_features.csv.gz` supplies the 688 additional image records needed to join that split with the main cell-share table.
- `paired_test_predictions.csv.gz` records the measured losses and predictions of both estimators on the 2,526 shared images. It supports recalculation of the paired comparison.

Raw DeepSolarEye images are distributed by the dataset authors. JSON sidecars identify extraction settings.
