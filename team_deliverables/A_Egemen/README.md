# Demo clip list and clip cutter (A · Egemen, 28 Oct 2026)

PC demo, Task Sheet A, Task 1. Mert's package (TKWS_DEMO_B_Mert_Kiyar) reads these files directly.

> **Language note.** This README is the English translation of the original `OKUBENI.md`, which is kept at commit [`e4d3d63`](https://github.com/berkegemenoguz/TKWS/blob/e4d3d6312605c7acd0cd4752aa6f4e1e86c981c5/ekip_teslimleri/A_Egemen/OKUBENI.md). The data files and the two scripts in this folder are kept byte-identical, with their original Turkish file, field and option names. Team B's pipeline runs `kes.py` only if its SHA-256 matches `a_cutter_sha256` in `team_deliverables/B_Mert/config/corpus_sources.json`, and Team B's handoff records store the SHA-256 of `klip_listesi.csv` and `split_registry.json`. The tables below and [GLOSSARY.md](../../GLOSSARY.md) explain every Turkish name.

## Files

| File | English name | Contents |
|---|---|---|
| `klip_listesi.csv` | clip list | 18,782 clips: dur, söyle, bekle, diğer (other), sessizlik (silence); train/val. Mert's manifest columns plus `alt_grup`, `kelime_bas`, `kelime_bit`, `sure`, `bitisik` |
| `split_registry.json` | split registry | Mert's exclusion registry: 311 test speakers (CV client_id), CV test recordings and ISSAI Test utterances. `complete: true` |
| `konusmaci_ayrimi.csv` | speaker split | The split of every CV speaker and the reason |
| `ozet.json` | summary | Counts per class, split, source and speaker; leakage check (0 errors) |
| `elle_duzeltmeler.csv` | manual corrections | Boundary corrections from the listening check (see the [data card](A_Data_Card.md)) |
| `kes.py` | cut | Cuts the clips in the list with one command |
| `klip_listesi_olustur.py` | build clip list | Rebuilds the list from the alignments (same seed, same result) |
| [`A_Task_Sheet.md`](A_Task_Sheet.md) | | Task sheet A (translated) |
| [`A_Data_Card.md`](A_Data_Card.md) | | Data card (translated) |

## For Mert: one command

```bash
# 1) Cut (CV from your own MDC download; the ISSAI archive is streamed, not written to disk, ~21 GB of traffic)
python kes.py klip_listesi.csv .local/kesim --cv-kok <cv-corpus-27.0-.../tr>
#    To start with CV only: --sadece cv   (add ISSAI later with the same command; finished clips are skipped)

# 2) In Mert's package
cp split_registry.json data/split_registry.json
python run.py prepare --manifest .local/kesim/manifest_kesilmis.csv --registry data/split_registry.json \
    --audio-root .local/kesim/audio --stage v0 --out .local/prepared_v0
```

Options of `kes.py` (Turkish names kept): the positional arguments are `liste` (the clip list) and `cikti` (output folder); `--cv-kok` is the Common Voice 27.0 `tr` folder that contains `clips/`; `--issai-kaynak` is the ISSAI source (URL, local `.tar.gz` or extracted folder; by default the Hugging Face archive is streamed); `--sadece cv|issai` processes one source only; `--zincir site|ham` selects the audio chain (`site`, the default, is the recording site's chain; `ham` is raw, resampling only). Outputs: `<cikti>/audio/<class>/<clip_id>.wav`, `<cikti>/manifest_kesilmis.csv` (the cut manifest in Team B's columns) and `<cikti>/kes_ozet.json` (cutting summary: clips produced, skipped and failed per class).

Requirements: Python 3.9+, numpy, ffmpeg (or soundfile with libsndfile >= 1.1). The cut clips are 16 kHz, mono, PCM16 WAV. A 0.03 s margin is added to the word boundary only on the silent side; there is no margin on the side that touches a neighbouring word (in the 28 Oct listening check the margin pulled in sound from the neighbouring word). The `bitisik` column shows which side is adjacent. Clips are at most 1 s long; Mert's loader centres each clip and pads it to 1 s.

## Counts (ozet.json)

| Class | Train | Val | Train CV speakers | Val CV speakers |
|---|---|---|---|---|
| dur | 152 (CV 62, ISSAI 90) | 40 (CV) | 18 | 7 |
| söyle | 138 (CV 55, ISSAI 83) | 45 (CV 40, ISSAI 5) | 18 | 6 |
| bekle | 49 (CV 22, ISSAI 27) | 16 (CV) | 9 | 4 |
| diğer (other) | 14,171 | 1,771 | 1,074 | 232 |
| sessizlik (silence) | 2,000 | 400 | 706 | 139 |

"Other" was kept broad so that no extra round of clips would be needed. Sampling is balanced with the `alt_grup` (subgroup) column: in train G3 6,357, G4a durum 3,426, G4a durdur 275, G2 113, random words 4,000; in val G3 729, G4a durum 202, G4a durdur 19, G2 21, random 800.

## Rules and decisions

- Positives are bare stems only. No sentence containing an H1 or H2 form of the 8 verbs was taken (189 rows); the rule is identical to Mert's `held_out_forms()` list. Negative questions (durmaz mısın "won't you stop?" etc., group A) were not taken.
- Alignments shorter than 0.10 s were dropped (K3, 28), as were words longer than 1 s (301, mostly long G3 words).
- The split is by speaker. CV: the 61 speakers who read a held-out form go to test; the rest are assigned by a fixed salted SHA-256 to 15% test, 15% val and 70% train.
- **Exception (awaiting approval):** about half of the CV bare stems are read by two speakers who also read held-out forms. Had they gone to test, validation would have kept only 3 clips for bekle and 8 for dur. One was left in training (6cf4dea5) and one in validation (ba25f19f); their held-out sentences are still excluded. Cost: in the research test, CV H1 drops from 183 tokens / 50 speakers to 116 / 48 (the K6 threshold of 100 / 30 is still met). To undo: `--birak ""`.
- ISSAI has no speaker IDs: official Train goes to train, Dev to val (Mert reports it for diagnosis only), and Test is excluded. `group_id` is the 1,000-utterance group of the Week 4 pipeline, not a speaker.
- No sentence split was applied: short sentences such as "Dur." are read by many speakers, and excluding the test speakers' sentences removed most positives. Rows that share a sentence with test speakers: dur 49, söyle 37, bekle 23, other 1,289. Sentences shared between train and val: 452 (Mert's report counts them too).

## Bandwidth note (for Mert and Başak)

The cutter passes the audio through the recording site's chain (`--zincir site`, the default): 20 Hz DC removal, then downsampling to 16 kHz with a Blackman-windowed sinc, cutoff 7,500 Hz. This is exactly the computation of `dcGider` (DC removal) and `yenidenOrnekle` (resampling) in `sablon.html`, the recording site's page template (difference < 1e-8, tested). In Mert's `config/demo.json` the upper mel limit is 7,600 Hz, so the top mel band (7.5–7.6 kHz) is always empty for audio from this chain. Suggestion: set `upper_hz` to 7,500 so that the same bands are filled in training and live. ISSAI arrives at 16 kHz, so, as on the site, it stays unfiltered (DC removal only).

## Known limitations

- bekle is weak: train 49, val 16, 9 training speakers. In v1, Caner's TTS clips (at least 200 per command) make up for this.
- Most CV positives in validation come from one speaker (ba25f19f). Recall depends on this speaker, which the report should state.
- CV recordings may start with digital zeros: in the trial cut, 2 of 40 silence clips are entirely zero. Mert's noise mixing covers this.
- Listening check (28 Oct, 20 clips per class): 89/100 correct; dur 3, söyle 2, bekle 2 and other 2 clipped; söyle 1 and other 1 wrong; silence 20/20. All clipped cases came from the margin on the adjacent-word side; the margin was fixed and 15 clips are being checked again.

## Licence and privacy

CV: CC0; attempting to identify speakers and re-publishing the data are forbidden, and neither raw audio nor cut clips are put on Drive. The list contains only CV's pseudonymous client_ids, file names and CV's public sentence texts. ISSAI: MIT on the data card, CC BY 4.0 on the website; attribution is given. The code was written with AI assistance (Claude); the held-out and test-speaker checks were also done separately in the script and in Mert's validator.
