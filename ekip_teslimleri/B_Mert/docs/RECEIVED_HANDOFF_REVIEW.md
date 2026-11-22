# Historical provider handoff review

This preserves the original provider review. Current training/model status is in README.md and results/TRAINING_STATUS.json.

# Received A and C handoff review

Mert Kiyar, 29 October 2026. Integration and archive streaming are ready; genuine training and deployment models remain pending authorized access and execution.

## Egemen A

The received list has 18,782 rows. The existing B metadata validator accepts the v0 list and the combined v1 list. No supplied test-speaker, test-recording, assigned-partition, known held-out sentence or train/validation speaker/group/recording conflict was found. This result relies on A's registry; it does not approve a research-split exception or certify pronunciation.

The A package intentionally contains no audio. It requires 5,901 unique Common Voice source recordings and the assigned ISSAI recordings. No local Common Voice download was supplied. The streaming adapter imports A's unchanged cutting functions. Both corpora are read without saving the archives or original source recordings; only listed crops are written. The original integration audit preceded corpus access; see execution logs for any subsequent run.

Primary validation remains the actual Common Voice speakers: dur 40, söyle 40, bekle 16, diğer 1,275 and sessizlik 260 clips. ISSAI's 641 validation rows remain secondary diagnostics, including its five söyle examples. There are 452 shared train/validation sentences; they are reported, not moved between partitions. A's listening results are provider-reported, and its corrections stay in the supplied list.

A explicitly marks two retained speakers who also read held-out forms as an exception awaiting a team decision. The split is preserved and the exception remains visible. Do not describe it as an approved final research split. A also proposes lowering the mel upper limit from 7,600 to 7,500 Hz. This integration retains the existing B config until one shared frontend setting is recorded; no independently changed frontend is introduced.

The large negative pool would dominate an unweighted loss. As requested in A's data card, loss weights now give each training class equal total weight and each other-class subgroup equal weight within that class. The weights use training metadata only. No clips are moved or removed from validation; checkpoint loss and reported metrics remain unweighted on A's actual validation distribution. The architecture, optimizer, fixed seeds and acceptance criteria are preserved. The weighting choice is stored in the single config and each training run.

## Caner C

All 1,600 supplied WAVs were decoded and checked: 16 kHz, mono, PCM16, exactly 16,000 samples, nonempty finite audio. All file hashes are distinct. The manifest has exactly 200 examples for each assigned word. The reported engine licenses are Apache-2.0; B retains this as supplied provenance, not a fresh upstream license audit.

Ten Freya `durdur` clips have ASR text `Dur,dur` rather than a single `durdur` token. C's normalization removes punctuation and can merge that distinction. This is ambiguous evidence, not proof of an incorrect pronunciation. Those ten files remain unchanged in C's source folder and are listed in `results/tts_quarantine.csv` for listening review. B imports 1,590 clips: 200 for each command and each other word except durdur, which has 190. No command quota is reduced. Do not automatically relabel these as positive `dur`.

All accepted TTS enters v1 training only. The suggestion to split synthetic data by voice_seed is not used because both task sheets exclude TTS from validation and test. EMA is one synthetic voice even when generation seeds differ; Freya has 146 reported seeds, which are not real speaker identities. Original and speed-varied utterances retain shared lineage.

The supplied listening CSV references 48 matching source files and reports zero invalid clips. Caner performed the listening check; B did not repeat it. The supplied D calibration file is mono 16 kHz PCM16 and 11.25 seconds long. It is separate from the training manifests. B did not remeasure its claimed LUFS level or use it as validation data.

C's generation scripts require external GPU tools, model weights and, for exact reuse, original cached utterances. The supplied flat scripts folder also differs from the `scripts/demo_tts/` paths shown in C's note. This does not block using the supplied checked WAVs, but the small script package alone is not a self-contained exact regeneration environment.

## Continue

Use `scripts/configure_mdc.py` for local hidden key entry, then the single `scripts/continue_training.py` command in the README. It streams both archives, imports A's original cutting functions unchanged, verifies every assigned crop, imports C's accepted examples, and calls the existing prepare/train/export workflow for v0 and v1. It never asks anyone to crop files manually. Raw and cropped corpus audio stays local. The delivery contains no genuine v0/v1 weights and no measured Turkish recall or false-accept result yet.

Four parallel workers execute A’s original cutting functions on distinct recordings. Only the main process commits crop checksums; the final manifest retains A’s original order. Serial and parallel output bytes match in regression tests. This execution setting changes throughput, not the frontend or model.

## Local CPU timing and training deferral

The 30 October non-speech throughput probe ran concurrently with cropping: 1.10 seconds per augmented 32-example training batch, roughly 9–10 minutes per epoch. The full upper bound of three seeds and 60 epochs for v0 and v1 is about 60 training hours at that probe rate; early stopping can shorten it, and actual isolated training may differ. This is not a recognition result or a guaranteed ETA. The isolated TensorFlow Metal 1.2.0 probe failed to load with the fixed TensorFlow 2.20 runtime; the working environment was not changed.

For the current local run, `.local/team_training/defer_training` intentionally blocks training after corpus preparation. Do not remove it until the execution environment is settled. Model architecture, data rules and training settings are unchanged. GPU training and its measured ETA remain pending; no multi-day CPU training was started.
