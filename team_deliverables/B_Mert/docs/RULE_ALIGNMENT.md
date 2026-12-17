# Alignment with the supplied Part B sheet

| Requirement | Verified state |
|---|---|
| Shared 16 kHz one-second 40-band log-mel | Frozen frontend shared by training and runtime; CPU batch/single paths checked |
| Pinned five-class DS-CNN | 24,453 parameters; 20,823,360 conv/dense MACs |
| Corpus-only v0 | Historical seed 43 re-ranked; float validation targets pass |
| v1 with training-only TTS/noise/gain/SpecAugment | Three completed fixed-seed runs; all pass float/int8 validation |
| Full-int8 PTQ and 100 kB weight budget | 21,568 actual weight bytes; budget passes |
| Validation-only selection and thresholds | Recorded task-metric policy; seed 44 epoch 17; no test data used |
| Recall, pooled otherFA, confusion and learning curves | Genuine reports/CSV and every seed history retained |
| Float/int8 comparison | Raw argmax, frozen float thresholds and own-format operating points separated |
| Local runtime verification | All 1,631 primary clips per format; current CPU targets pass; int8 decisions reproduce receipt |
| Known metadata split guards | No known speaker/recording/clip overlap; TTS and representative calibration train-only |
| Research uncertainty | Unknown ISSAI speakers and A's retained-speaker exception explicitly unresolved |
| Joint threshold/gain calibration and live acceptance | Pending D integration/rehearsal; no physical results supplied |

The fixed development-validation contract passes. Unseen-speaker generalization, physical live behavior and board RAM/latency remain unmeasured. The assigned splits, labels, frontend and acceptance caps were not changed to make this audit pass. Detailed limitations are documented separately.
