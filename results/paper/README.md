# Results for the paper

The fixed and nested LODO predictions were recalculated from cell shares. The paired comparison refits PBI-Loss on the same 9,596 training images as the CNN. It scores the predictions against the CNN outputs saved for the same 2,526 test images. The CNN was not retrained. The extra fixed-date rows in the protocol summary use the main 30-second sample.

The raw-image audit scanned 45,754 original filenames, reprocessed the 11,632 sampled camera frames and the 688 additional comparison frames, and matched every temporal-consistency flag. Two dependency environments were checked. The initial extraction produced small cell-share differences on 344 images. Reprocessing those frames with the pinned versions reproduced the reference shares. For repeatability use Python 3.12 with requirements-tested.txt.

All 11,632 source image hashes matched the original sensitivity run. The nested search refits the models from the stored feature variants. We re-extracted all 17 image processing variants for six images on each of 15 days. All variants matched for those 90 images. See verification.json for precision and scope.
