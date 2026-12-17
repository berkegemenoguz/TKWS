# Validation scope and limitations

The supplied models meet the unchanged acceptance rule on A's primary development-validation split: every command recall at least 80%, with shared other-class false accepts at most 10%. This section records why that result must not be presented as a generalization guarantee or live-demo certification. No data, threshold, seed or weight was changed to address these observations.

## Speaker concentration

The 96 command clips comprise 40 dur, 40 söyle and 16 bekle. One speaker contributes 80 clips: 32 dur, 35 söyle and 13 bekle, or 83.33% of the command observations. There are 15 distinct actual speakers across command clips, but most contribute very few clips. All 16 command clips from other speakers are correctly classified by the selected v1 in both formats; that small count cannot establish broad robustness.

Illustrative 95% Wilson intervals treat clips as independent trials:

| Format | Command | Correct | Illustrative interval |
|---|---|---:|---|
| float | dur | 38/40 | 83.50% to 98.62% |
| float | söyle | 37/40 | 80.14% to 97.42% |
| float | bekle | 16/16 | 80.64% to 100.00% |
| int8 | dur | 38/40 | 83.50% to 98.62% |
| int8 | söyle | 39/40 | 87.12% to 99.56% |
| int8 | bekle | 16/16 | 80.64% to 100.00% |

These are per-clip illustrations, not valid confidence bounds for performance on new speakers. Shared-speaker dependence and reuse for epoch/seed/threshold selection violate that interpretation. In particular 16/16 bekle is compatible with a wide interval near 80.64%–100% even before those extra limitations. No claim of guaranteed recall above 80% on unseen speakers is made.

## Epoch variation and model selection

| v1 seed | Selected epoch | Epochs run | Epochs passing all targets |
|---|---:|---:|---:|
| 42 | 5 | 13 | 1 |
| 43 | 16 | 24 | 7 |
| 44 | 17 | 25 | 5 |

For seed 44, minimum command recall at epochs 15–19 is 62.5%,62.5%,92.5%,56.25%,82.5%. The selected epoch is 17. For seed42, epoch 5 is 87.5% and epoch 6 is 25%. The best-checkpoint procedure is applied as recorded, but captures a variable development-validation maximum. All three exported candidates pass; that does not remove selection optimism or measure unseen-speaker behavior. A new split was not introduced during the audit.

![Primary-validation minimum recall by epoch; outlined points mark selected checkpoints](../results/analysis/checkpoint_recall_history.png)

## False-accept trade-off

The primary other class has 1,275 clips, allowing at most 127 false accepts at the 10% cap. Selected v1 float uses 120 (9.41%), leaving 7; int8 uses 118 (9.25%), leaving 9. Raw argmax has 153 float false accepts (12.00%) and 156 int8 false accepts (12.24%). Calibration is therefore material to acceptance. For float, dur recall falls from 97.5% raw to 95% after rejection thresholds.

Float false accepts are 42 dur, 64 söyle and 14 bekle. The random-word subgroup has 72/520 false accepts (13.85%); int8 has 71/520 (13.65%). The assigned contract caps the pooled other class, not each subgroup. This subgroup weakness remains visible rather than being treated as a passed independent subgroup criterion.

The 641 speaker-unverified ISSAI diagnostic has 496 other clips with 53 false accepts (10.69%), compared with 5.44% in the previous loss-selected v1. These rows were not used for checkpoint selection or thresholds, and do not have verified speaker identities. This is an observed robustness limitation, not a new primary acceptance test. The recall gain is accompanied by more false accepts; the current model is not described as uniformly better on every metric.

## Mac runtime reproducibility

All 1,631 primary PCM clips were run through each bundle with frozen thresholds using both CPU batched and single-window frontend calls. Both paths meet the fixed recall/FA targets. v1 int8 reproduces all returned decisions. Float scores differ near thresholds: v0 changes one command decision and has 95%/80%/81.25% recall; v1 changes three and has 92.5%/90%/93.75%. Float score differences are at most about 1.18e-5. No threshold adjustment was made.

Four int8 clips exceed the earlier 20-example 0.008 score-difference tolerance; the maximum difference is 0.0546875. Final int8 decisions remain unchanged for all 1,631 clips. The expanded strict probability comparison therefore did not pass globally; probability identity is not claimed or silently obtained by widening its tolerance. LiteRT/TensorFlow comparisons on identical CPU features pass at 1e-6. Full evidence is in results/local_full_validation.json and results/local_runtime_decisions.csv.

## Split and live scope

Assigned metadata shows no train/val overlap in known real-speaker IDs, original-recording IDs or clip IDs. All accepted TTS and int8 representative clips are training-only. No test audio is present or used. Unknown ISSAI speakers prevent certification of complete speaker independence, and A's retained-speaker exception remains a pending team research decision. These checks do not approve that exception.

D's application and physical rehearsal results were not supplied. Shared gain/threshold calibration, at least 8/10 live detections per command, at most 2/20 idle false accepts, under-one-second trigger-to-screen delay and offline startup remain unmeasured. Board RAM and deployment latency are also unmeasured. Any future data/split change or retraining is a team decision, not an undocumented alteration in this delivery.
