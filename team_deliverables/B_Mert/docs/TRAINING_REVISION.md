# Training and selection history

The initial uniform-shuffled weighted-loss recipe failed command recall. The next balanced_systematic_batches_v1 run preserved the expected weighted objective using systematic stratified batches with importance correction. Its loss-selected v1 checkpoints still failed some command targets.

The completed balanced_batches_task_metric_v2 run retains the same DS-CNN, frontend, prepared PCM, data membership, labels, optimizer, precision, seeds, batch size, epoch limit, patience and augmentation. Each v1 epoch is evaluated by worst-command recall, then mean recall under the unchanged shared 10% other-class FA cap; ties use lower FA/loss. Early stopping monitors minimum recall plus 0.001 times mean recall with patience 8. The checkpoint callback restores its best recorded weights. Threshold calibration first prefers a feasible all-command 80% solution when one exists. All three seeds are exported and compared in float/int8 on primary validation only.

Seed44, epoch 17, is selected; all three candidates pass both formats. Existing historical v0 checkpoints were only re-ranked; seed 43 passes. Because within-seed v0 checkpoint selection used loss, v0/v1 comparisons are descriptive and cannot isolate TTS/noise benefit. No test data or new split was used. The engineering iterations reused development-validation data, so reported scores are subject to selection optimism.

The final receipt source is preserved in results/gpu/revision_source/ and the model bundles were not modified during verification. Prior failures remain under results/history/ and results/initial_weighted_loss/. Primary command-speaker concentration, epoch variation and FA headroom are reported in docs/VALIDATION_LIMITATIONS.md. A's speaker exception remains unresolved.
