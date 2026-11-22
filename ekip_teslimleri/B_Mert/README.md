# TKWS PC Demo Part B

Mert Kiyar · verified 31 October 2026

**The v0 baseline and the final v1 float/int8 models meet the fixed development-validation targets. All three v1 seed candidates pass in both formats.** The final v1 is seed 44, epoch 17; its int8 decisions were reproduced for all 1,631 primary-validation clips on the Mac. B's model and training deliverables are ready. Shared integration, gain/threshold calibration and physical live acceptance with D remain pending.

## Current validation results

The unchanged A-assigned primary validation has 1,631 actual-speaker clips: 40 dur, 40 söyle, 16 bekle, 1,275 other and 260 silence. Thresholds, checkpoints and seeds were selected using this development split. These are not untouched test scores. Required: recall at least 80% for each command and shared other-class false accepts at most 10%.

| Model | Dur recall | Söyle recall | Bekle recall | Other false accepts | Overall accuracy | Targets |
|---|---:|---:|---:|---:|---:|---|
| v0 float | 95.00% | 80.00% | 87.50% | 7.69% | 92.77% | Pass |
| v1 float | 95.00% | 92.50% | 100.00% | 9.41% | 90.62% | Pass |
| v1 int8 | 95.00% | 97.50% | 100.00% | 9.25% | 90.68% | Pass |

| v1 seed | Float command recalls | Float FA | Int8 command recalls | Int8 FA | Both formats |
|---|---|---:|---|---:|---|
| 42 | 95.00%/87.50%/87.50% | 9.49% | 95.00%/85.00%/93.75% | 9.96% | Pass |
| 43 | 97.50%/90.00%/93.75% | 9.18% | 97.50%/90.00%/93.75% | 9.65% | Pass |
| 44 | 95.00%/92.50%/100.00% | 9.41% | 95.00%/97.50%/100.00% | 9.25% | Pass |

The int8 model has 21,568 actual weight bytes and a 47,536-byte complete TFLite file; the 100,000-byte weight budget passes. The DS-CNN remains 24,453 parameters and 20,823,360 conv/dense MACs per window. Raw argmax int8 accuracy minus float is -0.245 percentage points; 27 of 1,631 raw winners differ. Raw argmax, int8 at frozen float thresholds and each format's own operating point are reported separately.

## Important limits

80 of 96 command-validation clips come from one speaker. For the final seed, only 5 of 25 epochs met every command target, and adjacent epochs vary sharply. Float uses 120 of the 127 permitted other-class false accepts; int8 uses 118. The secondary speaker-unverified ISSAI diagnostic has 10.69% other false accepts, compared with 5.44% in the previous loss-selected v1. It was not used for selection or threshold tuning.

These results demonstrate acceptance on the assigned development split. They do not establish at least 80% recall for unseen speakers or physical live acceptance. The v0 checkpoint policy differs from current v1, so their comparison is descriptive rather than a controlled TTS/noise ablation. Full counts, illustrative confidence intervals, epoch stability and subgroup failures are in docs/VALIDATION_LIMITATIONS.md and results/validation_limitations.json. A's speaker exception remains unresolved.

## Local runtime verification

All 1,631 primary clips were evaluated in each supplied format using both batched and single-window CPU frontend calls, with unchanged models and thresholds. All three bundles still meet the fixed targets on this Mac. v1 int8 decisions match the returned GPU receipt exactly. The float single-window paths have small score differences near thresholds: v0 changes one decision and yields 95%/80%/81.25% recall; v1 changes three and yields 92.5%/90%/93.75%. Their other FA rates remain 7.69% and 9.41%.

Probabilities are not bit-identical across GPU and CPU. Four int8 examples exceed the earlier 20-example score-difference tolerance; the largest difference is 0.0546875, with no change in their final decisions. That strict probability tolerance is not claimed to pass globally. LiteRT and TensorFlow interpreters agree for identical CPU features on all tested clips. See results/local_full_validation.json and results/local_runtime_decisions.csv. No thresholds or data were changed during verification.

## Files and inference

Send this whole public package to the team. D uses the complete models/v1/ bundle in int8 mode with tkws_demo/. Labels, config, matching thresholds, calibration IDs, model hashes and validation reports must remain together. The v0 float baseline is also included. The supplied English report retains the original B template.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py status
```

```python
from tkws_demo.runtime import WindowClassifier
classifier = WindowClassifier('models/v1', quantized=True)
result = classifier.predict_window(pcm)
```

pcm is exactly 16,000 normalized mono float32 samples in [-1, 1]. Construct the classifier once, then invoke it sequentially from a worker. LogMelFrontend is shared between training and inference. The loader checks model hashes and uses thresholds_int8.json or thresholds_float.json as appropriate. Low-confidence winning commands are rejected; negative winners are never promoted to commands. D owns capture, conversion, gain, smoothing, cooldown and GUI behavior. Model setup still requires the pinned Python packages; offline rehearsal requires those packages to be installed in advance.

## Preserved data and training rules

v0 has 18,782 corpus rows. v1 adds 1,590 accepted training-only TTS clips, for 20,372 rows, and six attributed Speech Commands training-noise WAVs. Ten ambiguous durdur clips remain excluded. C reported 0/48 faulty listening samples; B checked WAV properties and references, not pronunciation. TTS never enters validation/test. The 641 speaker-unverified validation rows remain diagnostics only. Metadata checks found no known real-speaker, recording or clip-ID overlap across train/val. Unknown ISSAI identities cannot certify full speaker independence; A's pending exception is not approved by these checks. No test audio was loaded.

The pinned Week 4 MLPerf Tiny DS-CNN, five-label order, 16 kHz one-second input, 40 mel bands, 25 ms periodic Hann, 10 ms hop, FFT 512, natural-log power features, floor 1e-12, 20–7600 Hz and 98×40×1 input are unchanged. The proposed 7500 Hz limit was not adopted. TensorFlow 2.20.0, NumPy 2.2.6, float32, Adam 0.001, batch 32, seeds 42/43/44, maximum 60 epochs, patience 8 and the assigned augmentation are retained. Balanced sampling uses importance correction to preserve the original expected class/other-subgroup weighted objective.

The balanced_batches_task_metric_v2 checkpoint policy prioritizes worst-command recall, then mean recall under the fixed FA cap. Early stopping uses the same recall score with patience 8; all three seeds are exported and compared in float/int8 using validation only. The completed v1 runs have 13/24/25 epochs and best epochs 5/16/17. No selected weights or thresholds were altered during this receipt audit.

## Completion and remaining shared work

Berk executed the frozen job on his Tesla T4 Colab runtime and reported approximately 25 minutes including setup. Mert's workflow, verification, report and packaging were completed with OpenAI Codex assistance. The returned manifest equals the frozen input manifest; all available returned source entries and model hashes were verified. This receipt was supplied as an extracted directory, so no original result-ZIP CRC is claimed. The final public delivery ZIP has its own CRC and file-hash checks.

The current software tests and full real-model verification are recorded under results/. Results/gpu/ contains the received logs, seed checkpoints, candidates and final selection. Results/history/ clearly preserves prior failed runs; they are not the deployment path. Reference/training/ is for authorized reproduction only, not a required step for current inference. No further GPU training is needed to establish the reported B validation acceptance.

The next shared step is D integration and physical rehearsal: at least 8/10 detections per command, at most 2/20 idle false accepts, trigger-to-screen delay below one second, offline startup, gain/threshold calibration, smoothing/cooldown and backup video. D's application and those measurements were not supplied in this handoff. The recorded joint session is 4 November; freeze 6 November. Board peak RAM and deployment latency remain unmeasured. Further training is only a possible later action if new evidence or the team calls for it.

## Privacy and provenance

Private prepared corpus PCM, source archives and MDC credentials are excluded from this public delivery. Only the six licensed background-noise WAVs are included. Quantization representative clips come from train. Source/licenses and team references are retained under docs/, reference/ and licenses/. PACKAGE_CHECKS.json records current public file hashes. No data was uploaded or sent to teammates by this verification process.
