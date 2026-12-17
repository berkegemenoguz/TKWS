# A and C input handoff

This adapter consumes the team's assigned split; it does not choose a new split, vocabulary or held-out definition.

## Manifest fields

The first six fields are A's promised list. Extra fields support the same leakage rules and can be joined from a metadata CSV/TSV using `--metadata`.

| Field | Meaning |
|---|---|
| clip_id | Unique clip identifier across the combined A/C lists |
| source_file | Local source audio path relative to `--audio-root` |
| start, end | Segment bounds in seconds in the ORIGINAL recording; a prepared one-second clip may use 0 and 1 |
| label | dur, söyle, bekle, diğer or sessizlik; other/silence input aliases are accepted |
| split | A's train or val; Turkish eğitim/doğrulama aliases are accepted; test/reserved rows are rejected before opening audio |
| source | common_voice, issai or tts; provenance is explicit, not guessed from a filename |
| speaker_id | Actual Common Voice client_id or verified real speaker ID; leave ISSAI unknown IDs empty; synthetic voices must not be represented as real speakers |
| group_id | A's ISSAI split group when its actual speaker is unknown |
| recording_id | Original recording identity; source_file is the fallback; two crops from one source may not cross partitions |
| transcript | Complete ORIGINAL source sentence; C's one-word utterance for TTS; required to check held-out forms outside the crop |
| form | Actual selected token; must equal the exact bare stem for a positive class; C's exact generated word |
| license | Supplied source/voice license; keep C's detailed voice and permission note with the input |

Common Voice `validated.tsv` can supply path/client_id/sentence via the metadata join. Its source/license provenance must also be supplied; split/source are not silently guessed. Keep corpus-specific clip IDs unique. A filename-only join rejects ambiguous metadata matches.

## Split exclusion registry

A must supply `test_speaker_ids`, `test_recording_ids` and known `test_sentences` from the ACTUAL split, and set `complete` only after the handoff is complete. Test identities are checked exactly as supplied; A must use the same ID representation in the manifest and registry. This file contains identity codes, not names or credentials. It is metadata, not test audio. The received A registry now replaces the original empty template. It records A's current demo split, including its explicitly pending speaker exception.

Known held-out forms are excluded for all eight retained lemmas, including full source sentences. Positive commands use only dur/söyle/bekle. The assigned negative examples such as durma/durum/durdur remain `diğer`. This lexical guard complements A's form annotation and listening audit; it is not a replacement morphological analyzer. If W5 changes the held-out families, update the recorded rule before importing data.

C's TTS words are restricted to the assigned three bare commands and durma, söyleme, bekleme, durum, durdur, durdu, söylüyor, bekliyor. TTS enters v1 training only. Every command needs at least 200 rows; C also supplies its under-5% invalid-pronunciation listening check and license note. File counts cannot verify pronunciation or independent voice diversity.

## Audio preparation

Non-silent selected segments shorter than 0.10 s or longer than 1 s are rejected. Source audio is decoded, mixed to mono, resampled to 16 kHz when necessary, and center-padded to one second without per-clip loudness normalization. C's output must already be mono 16 kHz PCM16. Prepared speech PCM hashes may not cross train/validation or conflicting labels. Identical numerical zero silence is permitted across independent source recordings because it carries no identity content.

Actual speaker, split-group and original-recording overlap is rejected. Shared source sentences across the development partitions are counted for A's review; they are not silently moved to another split. ISSAI groups remain groups, not fabricated speakers. Unknown-speaker validation data is retained as diagnostic-only, outside primary checkpoint/threshold selection.

The prepared data and run copy record hashes of the manifest, optional metadata, registry, TTS list, actual PCM and row metadata. No sample from the old Week 4 English TEST archive is reused as training noise or calibration data.

## Received 29 October inputs

See `RECEIVED_HANDOFF_REVIEW.md` and `results/received_handoff_audit.json` for the actual A/C checks. `scripts/continue_training.py` streams both corpus archives through A's unchanged cutting functions and uses C's actual local paths, and supplies the same prepare/train/export API. The portable TTS manifest uses `tts/` paths; use the continuation runner to resolve the received C folder. Ten ASR-ambiguous durdur clips are quarantined without editing C's source data. All accepted TTS remains train-only. The `alt_grup` field is retained for A's requested training-only loss balancing.

Raw archives are not required locally. `.local/` holds only selected cropped corpus audio, prepared PCM, checkpoints and the separately protected local MDC key. Archive access uses the official API and the exact pinned dataset ID. Key material and temporary signed URLs are never included in reports or model bundles.
