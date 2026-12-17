# PC demo · A · Data card

> English translation of the original Turkish [`A_Veri_Karti.pdf`](https://github.com/berkegemenoguz/TKWS/blob/e4d3d6312605c7acd0cd4752aa6f4e1e86c981c5/ekip_teslimleri/A_Egemen/A_Veri_Karti.pdf) (kept at commit e4d3d63). File and field names are kept as delivered; see [GLOSSARY.md](../../GLOSSARY.md).

Prepared by: A · Berk Egemen Oğuz · Date: 28 Oct 2026 · Version: demo split v1 (seed 2026, salt `tkws-demo-ayrim-v1`)

Package: `TKWS_DEMO_A_Egemen_klip_listesi.zip` (`klip_listesi.csv`, `split_registry.json`, `konusmaci_ayrimi.csv`, `ozet.json`, `kes.py`, `klip_listesi_olustur.py`, `OKUBENI.md`). No audio: Common Voice raw audio and the cut clips are not put on Drive; each member produces them from their own download with `kes.py`.

## 1. Clips and speakers per class

| Class | Train clips | Val clips | Train CV speakers | Val CV speakers |
|---|---|---|---|---|
| dur | 152 (CV 62, ISSAI 90) | 40 (CV 40) | 18 | 7 |
| söyle | 138 (CV 55, ISSAI 83) | 45 (CV 40, ISSAI 5) | 18 | 6 |
| bekle | 49 (CV 22, ISSAI 27) | 16 (CV 16) | 9 | 4 |
| diğer (other) | 14,171 (CV 4,459, ISSAI 9,712) | 1,771 (CV 1,275, ISSAI 496) | 1,074 | 232 |
| sessizlik (silence) | 2,000 (CV 1,300, ISSAI 700) | 400 (CV 260, ISSAI 140) | 706 | 139 |

ISSAI has no speaker IDs, so ISSAI rows are not included in the speaker counts (K6).

"Other" subgroups (`alt_grup` column): train G3 6,357, G4a durum 3,426, G4a durdur 275, G2 113, random words 4,000; val G3 729, G4a durum 202, G4a durdur 19, G2 21, random 800. The pool was kept broad so that no extra round of clips would be needed; B balances it with `alt_grup`.

Duration: bare-stem medians are dur 0.27 s, söyle 0.50 s and bekle 0.48 s. Clips are the word boundary ± 0.03 s, at most 1 s.

## 2. Split and leakage check

- Split by speaker. CV (1,720 speakers): the 61 speakers who read a held-out form go to test; the rest are assigned by SHA-256 bucket to 15% test, 15% val and 70% train. Result: train 1,149, val 260, test 311.
- Exception awaiting approval: about half of the CV bare stems are read by two speakers who also read held-out forms. One was left in training and one in validation (their held-out sentences are still excluded). Without this, validation would have kept only 3 bekle and 8 dur clips. Cost: in the research test, CV H1 drops from 183 tokens / 50 speakers to 116 / 48; the K6 threshold (100 tokens, 30 speakers) is still met.
- ISSAI: official Train goes to train, Dev to val (diagnosis only), Test is excluded (3,481 utterances in the registry).
- Held-out: 189 sentence rows containing H1 or H2 forms of the 8 verbs (identical to B's list) were rejected. Group A (negative questions) was not taken. 28 alignments under 0.10 s and 301 words over 1 s were dropped.
- Script check: held-out forms 0, test speakers 0, test recordings 0, speaker / group / recording overlap between splits 0. B's `validate_records()` function accepted the list for v0 without errors; 20 cut clips were read without problems by B's `load_segment()` function.
- No sentence split was applied (the counts do not allow it): rows sharing a sentence with test speakers are dur 49, söyle 37, bekle 23 and other 1,289; train and val share 452 sentences.

## 3. Listening check (20 clips per class)

Status: round 1 done (Egemen, 28 Oct 2026): 89 of 100 clips correct. dur 17 correct / 3 clipped; söyle 17 correct / 2 clipped / 1 wrong; bekle 18 correct / 2 clipped; other 17 correct / 2 clipped / 1 wrong; silence 20/20 correct. In all 15 problem clips the target word touched a neighbouring word, and the 0.03 s margin had pulled in sound from the neighbour (for example "Bekle burada" -> a "b" at the end). Fix: the margin is now only on the silent side, and on the adjacent side the cut is exactly at the word boundary; a `bitisik` column was added to the list. The 15 clips were cut again. Round 2 (28 Oct): 10 correct, 5 clipped (boundary 0.005–0.02 s too early or too late). The boundaries of these 5 clips were corrected by hand following the listener's notes (`elle_duzeltmeler.csv`, `elle_duzeltme` column in the list). Round 3 (28 Oct): 4 of 5 clips correct; the end of the remaining söyle clip was extended by 0.015 s in total, and it was marked correct in round 4. Result: all 100 listened clips are correct with the corrections (Egemen, 28 Oct 2026). The 2 clips counted as wrong in round 1 were marked correct in round 2; these were söyle ("yirmiyi söyle diye") and other ("geliyor", very quiet). The 20 clips per class were selected from the CV trial cut: `tkws_veri/demo_A/deneme_kesim/dinleme_listesi.csv` (trial cut, listening list). Automatic check: the 198 trial clips are 16 kHz mono PCM16 with durations of 0.20–1.00 s; 2 of 40 silence clips are entirely digital zeros.

| Class | Listened | Correct | Wrong / clipped | Note |
|---|---|---|---|---|
| dur | 20 | 20 | | |
| söyle | 20 | 20 | | |
| bekle | 20 | 20 | | |
| diğer (other) | 20 | 20 | | |
| sessizlik (silence) | 20 | 20 | | |

## 4. Audio chain

`kes.py` passes the audio through the recording site's chain: 20 Hz DC removal, then downsampling to 16 kHz with a Blackman-windowed sinc, cutoff 7,500 Hz (difference from `sablon.html` < 1e-8). B's front end has an upper mel limit of 7,600 Hz, so the top band stays empty for live audio. Suggestion: `upper_hz = 7500`.

## 5. Sources and licences

| Source | Licence / limit | Use |
|---|---|---|
| Common Voice Scripted Speech 27.0 Turkish (validated) | CC0; speaker identification and re-publishing forbidden; raw audio is not put on Drive | Positives, other, silence; train and val |
| ISSAI Turkish Speech Corpus (186,170 utterances) | MIT on the data card, CC BY 4.0 on the website; attribution is given | Train (Train partition), val for diagnosis (Dev) |
| MFA 3.4.3, turkish_mfa v3.0.0 alignments (Week 4) | Team internal | Word boundaries |

## 6. Known limitations

- bekle is weak (49 training clips, 9 CV speakers); in v1, C's TTS clips make up for it.
- Most validation positives come from a single CV speaker; recall depends on this speaker, which the report should state.
- It was not verified that ISSAI Train and Dev are speaker-disjoint; ISSAI val is for diagnosis only.

The code was written with AI assistance (Claude); the held-out and test-speaker checks were also done separately in the script and in B's validator.
