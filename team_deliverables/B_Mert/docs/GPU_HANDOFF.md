# Completed GPU execution

Berk returned the balanced_batches_task_metric_v2 job executed on Tesla T4. v1 seeds 42/43/44 completed 13/24/25 epochs; selected epochs 5/16/17. All three candidates meet the fixed validation targets in float/int8. Seed44 is the prescribed validation-only winner. v0 seed 43 was re-ranked from existing loss-selected checkpoints without retraining.

The returned manifest matches the frozen prepared-input manifest. Returned source/model hashes, primary predictions, calibration provenance, seed ranking and epoch-selection records were checked independently. Available returned manifest members were rehashed; omitted private prepared inputs are not falsely claimed to be in the result directory. Mert also ran all primary clips on the Mac; default v1 int8 decisions match all 1,631 receipt decisions.

The original free-GPU quota blocker is historical. There is no pending B training run for the reported development targets. No subscription or Colab access is needed for current local verification/reporting. Reproduction instructions and the saved notebook are retained under reference/training/. Private input is excluded from public delivery.

Current results do not certify unseen-speaker accuracy or live acceptance. See docs/VALIDATION_LIMITATIONS.md. D integration, physical gain/threshold calibration and rehearsal remain shared work.
