# Glossary of Turkish terms

The project is about Turkish speech, so Turkish words remain in the data: the spoken commands, transcripts, class labels, and the file and field names of records that are kept byte-identical. This page explains them.

## Command words and class labels

| Turkish | English | Where it appears |
|---|---|---|
| dur | stop (intransitive: "stop!") | demo command; final-study verb |
| söyle | say, tell | demo command; final-study verb |
| bekle | wait | demo command; final-study verb |
| aç | open, turn on | final-study verb |
| kapat | close, turn off | final-study verb |
| durdur | stop (something), halt | final-study verb; G4a neighbour of dur in the demo |
| başla | start, begin | final-study verb |
| geç | pass, skip | final-study verb |
| diğer | other (the non-command class) | class label |
| sessizlik | silence | class label |
| rastgele | random (random-word negatives) | `alt_grup` value |

The demo recognises dur, söyle and bekle; the final study covers all eight verbs.

## Word-form groups

| Code | Meaning | Examples |
|---|---|---|
| G1 (`G1_cıplak_kök`) | bare stem (*çıplak kök*), the plain imperative; the only positive form used in training | dur, söyle, bekle |
| G2 | negative imperative | durma "don't stop", söyleme "don't say", bekleme "don't wait" |
| G3 | non-command inflections | durdu "stopped", söylüyor "is saying", bekliyor "is waiting" |
| G4a | neighbouring or sound-alike words | durum "situation", durdur "stop (it)" |
| H1 | held-out polite or plural imperative -(y)In | durun, söyleyin, bekleyin |
| H2 | held-out forms -(y)InIz, -sAnA, -(y)Iver, aorist + mI, -(y)AbIlIr + mI | durunuz, dursana, duruver, durur musun, durabilir misin |
| group A | negative questions, not used | durmaz mısın "won't you stop?" |

Held-out forms are never used for training or validation; they are kept for the test.

## Team A file names (kept as delivered)

| File | English |
|---|---|
| `klip_listesi.csv` | clip list |
| `klip_listesi_olustur.py` | build the clip list |
| `kes.py` | cut (the clip cutter) |
| `konusmaci_ayrimi.csv` | speaker split |
| `ozet.json` | summary |
| `elle_duzeltmeler.csv` | manual corrections |
| `manifest_kesilmis.csv` | cut manifest (written by `kes.py`) |
| `kes_ozet.json` | cutting summary (written by `kes.py`) |

The same files appear under `team_deliverables/B_Mert/data/team_a/` as the copies Team B received.

## Fields in Team A's records

**`klip_listesi.csv`** (also `team_deliverables/B_Mert/data/manifest.csv`). The first 13 columns are Team B's manifest format and already have English names (`clip_id`, `source_file`, `start`, `end`, `label`, `split`, `source`, `speaker_id`, `group_id`, `recording_id`, `transcript`, `form`, `license`). The added columns:

| Column | English |
|---|---|
| `alt_grup` | subgroup: `G1_cıplak_kök`, `G2`, `G3`, `G4a_durum`, `G4a_durdur`, `rastgele` (random word), `sessizlik` (silence) |
| `kelime_bas`, `kelime_bit` | word start and word end in the source recording (s) |
| `sure` | duration (s) |
| `bitisik` | side that touches a neighbouring word: `once` = before, `sonra` = after, `iki_yan` = both sides; empty = none |
| `elle_duzeltme` | manual correction applied (see `elle_duzeltmeler.csv`) |

The `license` value of the Common Voice rows reads "… yeniden yayımlama ve konuşmacı tanıma yasak", that is, "re-publishing and speaker identification are forbidden".

**`konusmaci_ayrimi.csv`**: `client_id` (Common Voice's pseudonymous speaker ID), `ayrim` = split, `neden` = reason. Reasons: `SHA-256 kovası` = assigned by SHA-256 bucket; `held-out biçim okudu` = read a held-out form (sent to test); `held-out okudu, çıplak kök için demoya bırakıldı` = read a held-out form but kept for the demo's bare stems.

**`elle_duzeltmeler.csv`**: `clip_id`, `bas_kaydir_s` = shift of the start (s), `bit_kaydir_s` = shift of the end (s), `kaynak` = source of the correction (listening round and listener).

**`ozet.json`**: `satir` = rows; `sayim` = counts per split, class and source (`…/diğer_alt` = the subgroups of "other"); `cv_konusmaci_sayisi_sinif_basina` = CV speakers per class; `cv_ayrim` = CV speakers per split; `cv_held_out_okuyan_konusmaci` = CV speakers who read a held-out form; `cv_demoya_birakilan_konusmaci` = CV speakers kept for the demo; `test_konusmacilariyla_ortak_cumleli_satir` = rows that share a sentence with test speakers; `reddedilen` = rejected rows (`held_out_cumle` = held-out sentence, `1s_ustu` = over 1 s, `K3_0.10s_alti` = under 0.10 s, `elle_duzeltilen` = manually corrected); `sizinti_hatalari` and `sizinti_hata_sayisi` = leakage errors and their count; `tohum` = seed; `tuz` = salt; `kenar_s` = boundary margin (s).

**`split_registry.json`**: Team B's exclusion registry. Its free-text fields are in Turkish:

- `provided_by`: "A - Berk Egemen Oğuz, demo split v1 (28 Oct 2026); to be approved at the data gate together with the research split".
- `split_rule`: "CV: speakers who read held-out forms go to test (except the 2 speakers kept for the demo's bare stems; their held-out sentences are still rejected); the rest by SHA-256('tkws-demo-ayrim-v1:' + client_id) into 15% test, 15% val, 70% train. ISSAI: Train -> train, Dev -> val (no speakers, diagnosis only), Test -> excluded."
- `test_sentences_note`: "The demo split is by speaker; no sentence split was applied (the counts do not allow it). The number of sentences shared with test speakers is in ozet.json. Every sentence containing a held-out form is rejected by rule."
- `note`: "The IDs are CV's pseudonymous client_ids and ISSAI file names; there are no names or audio. CV test recordings are excluded through test_speaker_ids. Sentences containing held-out forms are also rejected by rule."

## Options of Team A's scripts

`kes.py liste cikti [options]`: `liste` = the clip list; `cikti` = output folder; `--cv-kok` = Common Voice root folder (`.../cv-corpus-27.0-*/tr`, containing `clips/`); `--issai-kaynak` = ISSAI source (URL, local `ISSAI_TSC_218.tar.gz` or extracted folder; by default the Hugging Face archive is streamed); `--sadece cv|issai` = this source only; `--zincir site|ham` = audio chain. `site` (the default) is the recording site's chain: 20 Hz DC removal, then Blackman-windowed sinc resampling to 16 kHz with cutoff min(7500 Hz, 0.47·fs). `ham` (raw) only resamples, without DC removal.

`klip_listesi_olustur.py veri cikti [options]`: `veri` = data folder containing `ham/cv/cv-corpus-27.0-*/tr` (raw Common Voice), `hizalama/{cv,issai}` (alignments) and `korpus/issai_metinler.tsv` (ISSAI texts); `cikti` = output folder; `--tohum` = seed (default 2026); `--rastgele-egitim` and `--rastgele-dogrulama` = number of random-word clips for training and validation; `--sessizlik-egitim` and `--sessizlik-dogrulama` = number of silence clips for training and validation; `--issai-yok` = no ISSAI (CV only); `--birak` = speakers kept for the demo, as `speaker:split` pairs (`--birak ""` undoes the exception).

Turkish identifiers in these scripts: `TUZ` = salt, `KOMUTLAR` = commands, `LISANS_*` = licence texts, `KENAR` = margin, `MIN_SURE` and `MAX_SURE` = minimum and maximum duration, `SESSIZLIK_*` = silence settings, `DOSYA_BASI_PAY` = margin at the start of a file, `BIRAKILAN` = speakers kept for the demo, `HELD_OUT_KOKLER` = held-out forms per stem, `dc_gider` = DC removal.

## Final-study files and options

The scripts, records and archive names of [`final_study/`](final_study/README.md) are kept as they were run, so some of them are Turkish.

| Name | English |
|---|---|
| `dondurma_kaydi.json` | freeze record: protocol, data hashes and, for all 25 runs, weight hash, best epoch, dev score and thresholds, written before the test was opened |
| `test_acildi.json` | "test opened": one line per opening of the held-out test |
| `s1_bolme.py` | Step 1 split (*bölme*): clip and stream lists, speaker split, leakage checks |
| `s1_kes_paketle.py` | Step 1 cut and package (*kes, paketle*): cuts the clips and builds the two archives |
| `klip_listesi_s1.csv`, `akis_listesi_s1.csv` | clip list and stream (*akış*) list of Step 1 |
| `ozet_s1.json`, `senaryolar_s1.csv` | split summary (*özet*) and scenarios (counts per verb for other split shares) |
| `TKWS_S1_gelistirme.zip` | development (*geliştirme*) archive: train, dev, dev streams, noise |
| `paket_ozeti.json` | package summary: archive hashes and cutting checks |
| `klipler.flac/.json`, `akislar.flac/.json` | clips and streams inside the archives (audio and index) |
| `araclar/` | tools: `notebook_yap.py` = make the notebook from its source, `ciktilari_goster.py` = show the outputs of a notebook |
| `testler/` | tests: `notebook_birim_testleri.py` = notebook unit tests, `sahte_veri.py` = fake data, `zincir_esitligi.py` = equality of the audio chain with `kes.py` |
| `OKUBENI.md` | "read me": the original Turkish guide of `step1/`, translated as `final_study/step1/README.md` |

Keys the notebook reads from the archives: `alt_grup` = subgroup, `gurultu` = noise, `akis_saat` = stream hours, `test_konusmaci_sayisi` = number of test speakers, `liste_sha256` = SHA-256 of the lists.

**`s1_bolme.py veri cikti [options]`**: `veri` = data folder, `cikti` = output folder; `--test-pay`, `--dev-pay` = test and dev share of the Common Voice speakers; `--tohum` = seed; `--yalniz-senaryo` = scenarios only (counts for other shares, no lists); `--issai-yok` = without ISSAI; `--g3-kota`, `--g4a-kota` = G3 and G4a clips per verb and part; `--rastgele` = random-word clips per part; `--sessizlik` = silence clips per part; `--issai-oran` = ISSAI share of the random words and silence; `--train-zorla` = number of held-out readers with the most recordings forced into train (their held-out sentences are dropped); `--issai-dev-pay` = share of the ISSAI Train shards moved to dev (whole shards, fixed salted bucket); `--akis-saat` = target hours of the negative streams (CV dev, CV test, ISSAI test); `--akis-konusmaci-sinir` = at most this many recordings per speaker in a stream.

**`s1_kes_paketle.py s1_cikti paket [options]`**: `s1_cikti` = output folder of `s1_bolme.py`, `paket` = output folder for the archives; `--cv-kok` = Common Voice root folder; `--issai-kaynak` = ISSAI source (URL, archive or folder); `--cp1-veri` = Checkpoint 1 data archive (TTS clips and noise); `--gurultu` = noise folder; `--issai-yok` = without ISSAI.

**`testler/sahte_veri.py cikti [options]`**: `--konusmaci` = number of fake speakers, `--issai` = number of fake ISSAI recordings, `--tohum` = seed, `--cp1-gurultu` = noise for a fake Checkpoint 1 archive.

Messages: `UYARI` = warning, `TAMAM` = done, `HATA` = error, `BÜTÜN TESTLER GEÇTİ` = all tests passed, `TEST BAŞARISIZ` = test failed, `fark` = difference, `özgün` = original, `hızlı` = fast.

## Demo log (`demo/rehearsal_log.csv`)

Columns: `zaman` = time, `olay` = event, `etiket` = label, `guven` = confidence, `gecikme_ms` = latency (ms).

| Event (`olay`) | English |
|---|---|
| `start` | application started |
| `tetik` | trigger |
| `esik_alti` | an attempt that stayed below the threshold |
| `yanlis_kabul` | false accept marked with F |
| `yanlis_kabul_geri_alindi` | false-accept mark undone (Z) |
| `sifirla` | counters reset (R) |
| `deneme_basla` | rehearsal trial started (1/2/3 or 0) |
| `deneme_iptal` | running trial cancelled (U) |
| `deneme_geri_alindi` | result of the last trial removed (U) |
| `deneme_sonuc` | trial result |
| `ozet` | summary line written on exit |

Trial results: `dogru` = correct, `kacirdi` = missed, `yanlis_kelime` = wrong word, `temiz` = clean (no trigger during a silent trial), `yanlis_kabul` = false accept. The expected label `bos` ("empty") marks a silent trial.

## Other names

- `demo/demo_config.json`, `"device": "Mikrofon Dizisi"`: the Turkish Windows name of the laptop's microphone array.
- `calibration_dur_soyle_bekle.wav`: the calibration clip, with three of each of dur, söyle and bekle.
- `TKWS DEMO › Egemen` and similar paths in the translated documents are folders on the team's Google Drive. `VERI` = data, `ham` = raw, `hizalama` = alignment, `Hafta` = week (`TKWS_Hafta04_B_E0` = Week 4 work of B, experiment E0).
- Speaker IDs in the records are Common Voice's own pseudonymous `client_id` values; Common Voice's terms forbid attempting to identify speakers.
