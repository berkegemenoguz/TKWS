# Verified current model bundles

v0 float and v1 float/int8 meet the assigned development-validation recall/FA targets. The default final bundle is v1 in full-int8 mode, seed 44, epoch 17. Keep each complete directory with the shared tkws_demo/ source. Actual int8 weights are21,568 bytes; file size is 47,536 bytes.

All 1,631 v1 int8 CPU decisions match the GPU receipt. Float results can change near thresholds, while still meeting the assigned targets on this Mac. See results/local_full_validation.json and docs/VALIDATION_LIMITATIONS.md. These are development-validation models; shared physical live calibration and acceptance remain unmeasured.
