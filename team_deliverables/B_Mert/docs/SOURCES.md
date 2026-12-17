# Sources and continuity

Team sources read for this handoff:

- TKWS DEMO / Mert / Computer Demo B Task Sheet and Completion Report template, approved 26 October 2026.
- TKWS DEMO / Egemen / Computer Demo A Task Sheet: clip list, source cutting, fixed train/validation assignments and scenario.
- TKWS DEMO / Caner / Computer Demo C Task Sheet: training-only TTS and calibration clip.
- TKWS DEMO / Basak / Computer Demo D Task Sheet: shared frontend, model integration and live criteria.
- TKWS Week 4 / Mert Kiyar / TKWS_Hafta04_B_E0: existing TensorFlow 2.20.0/NumPy 2.2.6 setup and MLPerf reference provenance.
- TKWS Week 4 change log and Egemen's alignment note: Common Voice 27.0, ISSAI speaker-ID limitation, held-out families and board change.
- Turkish KWS Proposal Revision 1.1 and the supplied Guidebook: validation-speaker selection, three seeds, parameter/MAC accounting and training augmentation. Pending gate decisions are not represented as approved measurements.

The model follows `mlcommons/tiny` commit `4addd0fa08d216e20637637874e084895f289da4`, `benchmark/training/keyword_spotting/keras_model.py`. A retained reference copy and Apache-2.0 license are included. The copied file is provenance only and is not imported or offered as an alternative model. Adaptations are the B-sheet log-mel input, five-class head and Keras 3's `depthwise_regularizer` argument spelling; the fixed DS-CNN block structure remains.

Official implementation references:

- MLPerf Tiny DS-CNN source: https://github.com/mlcommons/tiny/blob/4addd0fa08d216e20637637874e084895f289da4/benchmark/training/keyword_spotting/keras_model.py
- TensorFlow log-mel matrix API: https://www.tensorflow.org/api_docs/python/tf/signal/linear_to_mel_weight_matrix
- TensorFlow post-training quantization: https://www.tensorflow.org/model_optimization/guide/quantization/post_training

Dependencies retain their own licenses: TensorFlow/Keras Apache-2.0, NumPy/SciPy BSD, SoundFile BSD and Matplotlib's published license. Only the six attributed public Speech Commands training background-noise recordings are included. Raw Turkish corpora, voice models, credentials and the old English test data are not included. Source/license terms supplied by A/C travel with the actual training inputs.

OpenAI Codex assisted with code, English documentation, tests and this report. No human labor time, Turkish recognition result, real listening audit, live demonstration, board RAM measurement or advisor approval is invented.

## Received A and C handoffs on 29 October 2026

A: klip_listesi.csv, split_registry.json, ozet.json, kes.py, manual corrections and the supplied data card. C: demo_tts/manifest.csv and 1,600 actual WAVs, generation_config.json, rejected.csv, yoklama_v2.csv, TTS note, completion report, generation scripts and D calibration WAV. Source manifest hashes are recorded in results/received_handoff_audit.json. Provider listening marks and reported licenses are distinguished from B's actual file checks. No Common Voice or ISSAI audio was supplied or downloaded during this integration.

## Streaming access

Mozilla official REST documentation: https://mozilladatacollective.com/api-reference/docs (download POST returns a temporary downloadUrl; dataset requirements are completed in the website). Exact pinned dataset: https://mozilladatacollective.com/datasets/cmu5wkah500c2o10719lem8m8. Verified 29 October 2026. A Week 4 archive record pins CV size 2,992,390,702 bytes and SHA256 10becdc2fb112f8cf7ffd983e269dd2013aef5cb3f747b7e5f455146a21d6c8e. A's unchanged cut functions are imported and their source hash is checked. No SDK dependency or competing frontend was added. Streaming parity and interruption checks use generated non-speech archives only.
