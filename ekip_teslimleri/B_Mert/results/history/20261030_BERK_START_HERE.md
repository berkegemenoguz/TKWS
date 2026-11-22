# Part B handoff to Berk

Mert Kiyar · 30 October 2026

## Acceptance status

This is the latest saved work, with the remaining task stated explicitly. Part B is not fully accepted yet.

| Included model | Dur recall | Soyle recall | Bekle recall | Other false accepts | Fixed validation targets |
|---|---:|---:|---:|---:|---|
| v0 float | 95.00% | 80.00% | 87.50% | 7.69% | Passed |
| v1 float | 75.00% | 87.50% | 75.00% | 3.45% | Not met |
| v1 int8 | 72.50% | 87.50% | 75.00% | 4.08% | Not met |

Required: each command recall at least 80%, shared other-class false accepts at most 10%. These are development-validation results on 1,631 actual-speaker clips, not untouched test results or live microphone acceptance.

## What is included

- Genuine complete v0 and v1 model bundles, labels, matching thresholds and hashes.
- Shared frontend/inference API, training/export source, configuration and tests.
- Three fixed-seed checkpoints per stage, epoch histories, validation reports and predictions.
- English progress report in the supplied B template; source and license references.
- Task-metric checkpoint correction and the GPU continuation notebook. All 67 software tests passed; genuine new v1 training with this correction has not completed.

## What remains

1. Provide available GPU compute and restore the same authorized private prepared inputs.
2. Run the corrected v1 training with the fixed seeds 42/43/44, unchanged DS-CNN, frontend, splits and acceptance targets. The current code and notebook document the selection policy explicitly.
3. Verify the genuine new float/int8 outputs before replacing models/v1, updating current_summary.json and the report, or declaring v1 accepted.
4. Integrate with D's application and perform joint microphone calibration and live rehearsal. Mert confirmed D's application had not yet been supplied.

Colab refused the next allocation due to GPU usage limits. Previous results are preserved. No paid service was purchased.

## Private data prerequisite

The continuation notebook expects TKWS_B_GPU_Final_Private_Input.zip in the owner's temporary runtime. That private prepared speech archive is intentionally NOT in this Drive handoff, and no MDC key is included. The notebook cannot train from the public ZIP alone. Restore inputs using your authorized A/C source data and the included data/streaming helpers; check docs/DATA_HANDOFF.md and docs/GPU_HANDOFF.md and preserve the recorded split/input audits. Do not publish private corpus audio on the shared Drive.

The existing v0 seed selection re-ranks historical loss-selected checkpoints. Comparisons with a newly task-selected v1 are descriptive, not a controlled estimate of TTS benefit. A's speaker exception remains unresolved; the existing 7600 Hz frontend limit is retained.

Current status authorities: README.md, results/TRAINING_STATUS.json and results/current_summary.json. Historical GPU receipts remain under results/gpu/; later v0 re-ranking is under results/v0_task_rerank/.
