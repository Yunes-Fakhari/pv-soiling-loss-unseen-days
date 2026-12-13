# Reproduction details

The default configuration implements the fixed PBI-Loss method in the manuscript. Training uses ordinary least squares on `[PBI^0.7, PBI^0.7 * sun(hour), 1]`; predictions are clipped to [0, 1]. Coefficients are fitted separately inside each training split.

## Processing convention

- Full input frame: 192×192 pixels; nominal corners in `configs/paper.json`.
- Frame localization: Pillow grayscale and Gaussian blur 0.8, followed by the two-stage endpoint search described in the manuscript.
- Perspective mapping: corner destinations (0,0), (191,0), (191,191), (0,191), OpenCV linear interpolation.
- CLAHE: 8-bit OpenCV CIELAB lightness, clip limit 2, 4×4 tiles.
- Blue excess: `(B - max(R,G)) / (max(R,G,B) + 1)` in floating point.
- Reference: the 95th percentile excluding the six-pixel margin.
- Morphology: grayscale opening of the loss-degree map with the 3×3 cross-shaped element, followed by threshold ≥0.7. At a fixed threshold this is equivalent to opening the binary mask.
- Cell shares: soiled pixels divided by valid pixels of each 16-row by 32-column cell, excluding the margin.
- The historical cell-share archive used float16 storage. The default rounds shares to float16 before returning to float64 for regression, preserving that convention. The RGB and degree calculations do not use float16.

The six fixed module columns form three adjacent pairs. Each region contains 24 cells; its score is the mean of the two largest `min(1, cell_share/0.9)` values. PBI is the mean of the three regional scores. Relative power loss is defined with respect to a clean reference. Inference uses only the panel image and local capture time.

## Exact splits

Dates are sorted before applying NumPy `default_rng(seed).permutation`. Random-day splits hold out the first three permuted dates. Image splits hold out the first `round(0.2 * N)` permuted chronological rows.

| Protocol | Test days |
|---|---|
| Random days, seed 42 | June 22, 23, 25 |
| Random days, seed 7 | June 16, 22, 26 |
| Random days, seed 123 | June 15, 23, 30 |
| Explicit dates on the 30-second sample | June 13, 15, 22 |

LODO pools all held-out predictions before calculating metrics. For the three-seed protocols, each metric is calculated per seed before averaging; therefore mean RMSE is not defined as the square root of mean MSE. MSE standard deviations use `ddof=1`.

`results/paper/expected_metrics.csv` records the previously audited manuscript values. The reference cell-share reproduction should match within 1e−10. Raw-image preprocessing can differ slightly across imaging-library versions; compare those scores at manuscript precision, with an initial absolute tolerance of 5e−5. For extraction use Python 3.12 and `requirements-tested.txt`. A run with a different OpenCV build can yield slightly different segmentation near threshold boundaries. Use the same feature source for the baseline and the sensitivity calculations.

## Nested LODO and sensitivity

In each outer split, hold out one entire day. On the other 14 days, compare all 60 combinations of CLAHE clip limit (1–4), tile grid (2×2, 4×4, 8×8), and the full-blockage threshold (0.5–0.9). The mask threshold remains 0.7. For each combination, hold out each of the 14 days in turn and pool the inner validation squared errors. Select the lowest pooled inner MSE and then fit on all 14 outer training days. The two clean-label checks are used only to score the resulting test predictions on a subset.

The sensitivity command also recalculates the fixed-configuration sweeps for the mask and CLAHE settings. The ablation command accepts the included no-CLAHE reference cache or matching shares rebuilt with `configs/no_clahe.json`.

## Paired MobileNet comparison

The comparison uses 9,596 training images from 12 days. All 2,526 test images are from June 13, 15 and 22, held out by date. Model A uses MobileNet v1 and learns a residual correction to an initial regression estimate. Its inputs include a cropped RGB image, irradiance, a 72-cell map, and that initial estimate. The two methods are compared on the same images. Pooled MSE weights every image equally.

The compressed training list preserves the bytes of the original 9,596-row file. The comparison script checks its SHA-256 digest, verifies the disjoint dates and joins features by image path. It fits PBI-Loss anew, compares all 2,526 test predictions with the stored reference and reports daily and pooled MSE. The CNN is scored from its previously generated outputs. The fixed settings were developed using the same acquisition campaign. The nested protocol evaluates date holdout within this campaign.
