> **In this repository:** this is the step-by-step guide of the Step 1 folder, translated from the original Turkish `OKUBENI.md` ("read me") of the submitted code package. The executed final notebook is in the parent folder ([`../TKWS_S1_HeldOut.ipynb`](../TKWS_S1_HeldOut.ipynb); Sections 15 and 16 were added for Checkpoint 3); `TKWS_S1_HeldOut.py` is the source of its Sections 1–14 (with `TEST_OPEN = False`). When you run the commands from `final_study/`, put `step1/` in front of the script paths. English summary and quick start: [`../README.md`](../README.md). Statements that the Checkpoint 3 reviews showed to be inaccurate are corrected under [Corrections after the Checkpoint 3 reviews](#corrections-after-the-checkpoint-3-reviews); the rest of the text is the translation as submitted. The scripts keep their Turkish names, options and messages because they are the code that produced the recorded split; [`../../GLOSSARY.md`](../../GLOSSARY.md#final-study-files-and-options) translates them.

---

# Step 1 · Eight verbs and the one-time held-out test

Data scripts, the Colab notebook and tests prepared for review points A, B, C and J of Checkpoint 2. This folder holds no audio. The audio stays only on the Mac and in the Colab session.

## Contents

| File | What it does | Where it runs |
|---|---|---|
| `s1_bolme.py` ("split") | Builds the clip and stream lists of the eight verbs and splits the speakers into train/dev/test. It opens no audio; it reads the transcripts and the MFA alignments. | Mac |
| `s1_kes_paketle.py` ("cut and package") | Cuts the audio in the lists and makes two archives: `TKWS_S1_gelistirme.zip` (development: train, dev, dev streams, noise) and `TKWS_S1_test.zip` (test clips and test streams). | Mac |
| `TKWS_S1_HeldOut.ipynb` | Training, thresholds on dev, freeze record, test gate, Table 10 and the secondary analyses. Its source is `TKWS_S1_HeldOut.py`. | Colab (T4 GPU) |
| `araclar/notebook_yap.py` ("tools/make notebook") | Builds the `.ipynb` from the `.py` source. | any |
| `testler/` ("tests") | Fake-data generator, audio-chain equality test and notebook unit tests. | any |

## Split design

* **Three parts, disjoint by speaker** (Common Voice only; see [Corrections](#corrections-after-the-checkpoint-3-reviews)). Common Voice speakers who read a held-out form (H1, H2) go to test. The only exception is the two speakers with the most recordings: they go to train, and the held-out sentences they read are dropped entirely (`--train-zorla 2`, "force into train"). The remaining speakers are assigned by a fixed salted SHA-256 bucket: 10 % test, 20 % dev, 70 % train. The salt is the same as in Week 6.
* **Why two speakers in train.** The 61 speakers who read held-out forms hold 67 % of the Common Voice recordings. If all of them went to test, 103 bare stems would remain for training, and the two largest test speakers would carry 36 % of the held-out tokens. The two were chosen by their recording counts alone, before any model was trained.
* **ISSAI** keeps its own partitions: Train → train, Dev → dev, Test → test. ISSAI Dev holds only 14 bare stems of the eight verbs, so a quarter of the ISSAI Train shards (folders) moves to dev as whole shards (`--issai-dev-pay 0.25`, "ISSAI dev share"; fixed salted bucket). Sentences with a held-out form are dropped entirely from ISSAI Train and Dev. ISSAI has no speaker IDs; each of its recordings counts as a separate cluster in the bootstrap.
* **Held-out forms** (‑(y)In, ‑(y)InIz, ‑sAnA, ‑(y)Iver, and the aorist and ‑(y)Abilir with the question particle) appear only in test. As commands, training and dev contain only the bare stem.
* **Dev** is used for epoch selection and thresholds. **Test** is used only for reporting and is opened once per final model. No seed is selected: all 10 seeds of B0 and E1 and all 5 of E2 are reported.
* **Streams.** The negative streams are all recordings that contain no command form of any verb; negations, other forms of the same verb and neighbouring forms remain at their natural frequency. Default durations: dev 4.1 hours, test 5 hours (Common Voice) + 1 hour (ISSAI); at most 60 recordings per speaker in a stream. Dev must be at least 4 hours long: F\* = 2 FA/hour allows one dev event per verb (⌊2/8 × 4.1⌋ = 1). The 0.1-hour margin keeps the small length differences that arise when MP3 files are decoded from pushing dev below 4 hours.
* **Step 2 pre-training** (whole sentences of Common Voice and ISSAI) follows the same rule: no test speaker, no test recording and no sentence with a held-out form enters pre-training. The lists are in `split_registry_s1.json`.

## Actual numbers (2 December, on the Mac with the default settings)

* **Speakers.** Common Voice: train 1,150, dev 340, test 230. 2 of the 61 speakers who read held-out forms are in train (20,271 and 16,011 recordings; 90 held-out sentences dropped). ISSAI: 46 of the 180 Train shards are in dev; 99 held-out sentences were dropped from ISSAI train and dev.
* **Clip list.** 25,890 rows: train 16,485, dev 4,220, test 5,185. The leakage check returned 0 errors.
* **Negative streams.** Dev 4.1 hours (3,498 recordings, 323 speakers), Common Voice test 5.0 hours (4,720 recordings, 225 speakers), ISSAI test 1.0 hour (798 recordings). At most 60 recordings per speaker enter a stream; the largest speaker's share of the duration is 2.2 %.
* **Held-out test.** 157 tokens, 58 clusters (57 Common Voice speakers and 1 ISSAI recording). The two largest clusters hold 12.7 % and 11.5 %; Kish's effective number of clusters is 16.9. The H1 family (119 tokens, 48 speakers) is reported inferentially; the H2 family (38 tokens with the question forms, 20 speakers) is descriptive only under the sample-size rule.

| Verb | aç | kapat | dur | durdur | başla | bekle | geç | söyle | Total |
|---|---|---|---|---|---|---|---|---|---|
| Train bare stem (CV + ISSAI) | 180 | 38 | 162 | 5 | 54 | 53 | 285 | 155 | 932 |
| Dev bare stem | 43 | 8 | 32 | 6 | 14 | 13 | 66 | 30 | 212 |
| Test bare stem | 94 | 18 | 106 | 8 | 6 | 61 | 88 | 86 | 467 |
| Test held-out | 29 | 6 | 32 | 12 | 6 | 29 | 10 | 33 | 157 |

TTS clips are added to the training counts (for dur, söyle, bekle and durdur only). *durdur* has few natural training examples (5), so its results should be read with care.

## Test protocol (fixed in Section 2 of the notebook)

* Epoch selection on dev clips: for each verb, the mean recall over clip false-accept rates of 0–5 %, averaged over the verbs. Patience 8, at most 60 epochs.
* Thresholds on the dev negative streams: per verb, the lowest threshold that does not exceed ⌊F/8 × dev hours⌋ events. F\* = 2 FA/hour is the primary operating point; the points 0.5, 1, 5, 10 and 20 FA/hour and FRR 5 % and 10 % are for the DET curve.
* **Primary endpoint:** recall over all held-out tokens in the test clips (H1, H2 and the question forms together) at F\*; each token is first averaged over the seeds. The mean over the eight verbs (macro) is secondary, because the number of held-out tokens differs greatly between verbs (table above) and the macro mean gives a few tokens a large weight. The counts come from the transcripts and were fixed before any test audio was scored. (This changes the endpoint of the approved proposal; the date of the change is under [Corrections](#corrections-after-the-checkpoint-3-reviews).)
* Confirmatory comparison E1 − B0 on the primary endpoint: paired cluster bootstrap (10,000 resamples; the clusters are Common Voice speakers and ISSAI recordings), 95 % interval. E2 − B0, the macro mean, McNemar, recall by family and by verb, stream-level recall, test FA/hour (exact Poisson interval), false accepts by group, macro-F1 and DET are secondary.
* Sensitivity analyses (fixed in advance): Common Voice only, ISSAI only, and without the largest one and the largest two clusters.
* Sample-size rule: a family with fewer than 100 tokens or fewer than 30 speakers is reported descriptively only.
* **Schedule.** The test is opened at the end of Step 1, before 15 December, for B0, E2 and E1. The Step 2 models (parameter-matched B0, B0 with TTS, pre-trained E1, new grammar) are each evaluated once under the same protocol after their own freeze records. In Step 2 no choice is made by looking at test results. (After the reviews: such later evaluations are exploratory; see [Corrections](#corrections-after-the-checkpoint-3-reviews).)

## Corrections after the Checkpoint 3 reviews

Added in December 2026, after the two reviews of 14 December. The numbers come from `../results/` and `../records/`.

* **Speaker-disjointness holds for Common Voice only.** Common Voice speakers are split by their IDs. ISSAI has no speaker labels, so its Train, Dev and Test partitions and the Train shards moved to dev may share speakers. The ISSAI part of the test is small for the held-out forms (1 of 157 held-out tokens, 7 of 467 bare tokens) but large for the negatives (1,259 of 4,561 negative clips and the 1-hour ISSAI stream). On the Common Voice tokens alone, E1 − B0 is unchanged: +0.5 points [−0.2, +1.1] (`sensitivity.csv`).
* **ISSAI is broadcast speech.** ISSAI was compiled from YouTube broadcasts; only Common Voice is read speech. The dev negative streams that set the thresholds are Common Voice only; the test streams are 5 hours of Common Voice and 1 hour of ISSAI.
* **The primary endpoint was changed after the proposal.** The approved proposal (Rev. 1.3) named the mean over the eight verbs (macro) as the primary endpoint. This study uses the pooled recall for the reason given under Test protocol. The change is part of the protocol in Section 2 of the notebook (`../configs/protocol.json`). The freeze record fixed that protocol's hash (`protocol_sha256` `be2aab08…`) on 4 December 2026 at 01:31:46 UTC, and the test was opened afterwards, at 11:23:58 UTC. The macro result is reported as secondary and leads to the same conclusion: E1 − B0 = +0.3 points [−0.5, +1.3].
* **Further use of the test set is exploratory.** The confirmatory test was the single opening of 4 December 2026. Any later evaluation on the same test set, including the Step 2 models and the controls asked for in the reviews, is exploratory and is reported as such.
* **Labels and command intent.** Labels follow the written word, and bare *aç* and *geç* always count as commands (see Deviations). The study therefore measures detection of the verb form, not whether the speaker gave a command. The labels were checked once, by one listener (89 of 100 correct at Checkpoint 2).

## Running

### 1. Split (Mac, about 1 minute)

```bash
cd ~/tkws_s1                                   # a copy of this folder
python3 s1_bolme.py ~/tkws_veri s1_cikti --yalniz-senaryo   # counts per verb for other shares: s1_cikti/senaryolar_s1.csv
python3 s1_bolme.py ~/tkws_veri s1_cikti
# defaults: --train-zorla 2 --issai-dev-pay 0.25 --test-pay 0.10 --dev-pay 0.20
#           --akis-saat dev:4.1,test:5,test_issai:1 --akis-konusmaci-sinir 60
```

`~/tkws_veri` (the data folder) must contain `ham/cv/cv-corpus-27.0-*/tr/validated.tsv`, `hizalama/cv`, `hizalama/issai` and `korpus/issai_metinler.tsv` (the output of the Week 4 pipeline). `s1_cikti` is the output folder. If the script finds leakage it exits with code 1; `s1_cikti/ozet_s1.json` (summary) gives the counts, the speaker dominance, the stream durations, the recording counts of the two speakers moved to train and the number of ISSAI shards moved to dev. No speaker ID is printed. If a stream does not reach its target duration, the script prints `UYARI` ("warning"); dev may then be shorter than 4 hours and the threshold budget at F\* drops to 0, so fix this before cutting.

### 2. Cutting and packaging (Mac)

```bash
python3 s1_kes_paketle.py s1_cikti paket \
    --cv-kok ~/tkws_veri/ham/cv/cv-corpus-27.0-*/tr \
    --cp1-veri <path to TKWS_CP1_data.zip>
```

* If no ISSAI audio is given, it is read as a stream from the Hugging Face archive (21.4 GB is downloaded but not written to disk; if the connection drops, the download resumes where it stopped). If the archive is on disk, give it with `--issai-kaynak <ISSAI_TSC_218.tar.gz>` ("ISSAI source").
* `--cp1-veri` ("Checkpoint 1 data") takes the TTS clips (dur, söyle, bekle, durdur and their negations) and the noise recordings from the Checkpoint 1 data.
* Requirements: Python 3.9+, `numpy`, `soundfile` (libsndfile ≥ 1.1 for MP3; otherwise `ffmpeg`) and, if available, `scipy`.
* Result: `paket/TKWS_S1_gelistirme.zip`, `paket/TKWS_S1_test.zip` and `paket/paket_ozeti.json` (package summary). If the summary reports leakage or a cutting error, do not use the archives.

### 3. Development (Colab)

1. Runtime → T4 GPU. Open `TKWS_S1_HeldOut.ipynb`.
2. Upload `TKWS_S1_gelistirme.zip` to `/content` from the Files panel. Do not upload the test archive.
3. Runtime → Run all. Drive access is requested: models, thresholds and tables are written to `MyDrive/TKWS_S1_runs` (no audio). If the connection drops, run the same steps again; finished runs are loaded, not retrained.
4. Section 12 writes the **freeze record** (`dondurma_kaydi.json`) and prints its SHA-256. Before the test is opened, send this value to the advisor or commit it to the repository.

### 4. Test (Colab, once per final model)

1. Set `TEST_OPEN = True` in Section 13.
2. If the session in which the development was done is still open, upload `TKWS_S1_test.zip` to `/content` and run from Section 13 on. In a new session, upload both zips and choose Run all: nothing is trained, the runs are loaded from Drive. Section 12 must report that the runs match the freeze record (`matches it`); if it prints `DIFFERS`, do not open the test.
3. The notebook compares the SHA-256 of the archive with the value recorded at cutting time and every model with the freeze record, and writes the opening time to `test_acildi.json` ("test opened"). The results are saved to `MyDrive/TKWS_S1_runs/test_results`.
4. The opening of Step 1 is for B0, E2 and E1. For the Step 2 models, the same archive is opened once more after each model has written its own freeze record; every opening is appended to `test_acildi.json`.

## Duration

* Splitting takes about 1 minute. Cutting and packaging took 9 minutes on the Mac on 3 December; the ISSAI stream can take longer depending on the connection.
* Colab T4: 25 trainings, about 10 hours in total. The run of 3–4 December took 9 hours 50 minutes: 8–16 minutes per B0 or E2 run, 33–64 minutes per E1 run.
* A short test with fake data on a CPU (`TKWS_QUICK=1`): a few minutes.

## Testing

```bash
python3 testler/sahte_veri.py /tmp/sahte --cp1-gurultu <noise folder>         # fake Week 4 data (sahte = fake)
python3 s1_bolme.py /tmp/sahte /tmp/s1_cikti && python3 s1_kes_paketle.py /tmp/s1_cikti /tmp/paket --cv-kok ... --issai-kaynak ... --cp1-veri ...
TKWS_QUICK=1 TKWS_DEV_ZIP=/tmp/paket/TKWS_S1_gelistirme.zip TKWS_TEST_ZIP=/tmp/paket/TKWS_S1_test.zip TKWS_TEST_OPEN=1 \
    TKWS_RUNS=/tmp/runs TKWS_REPO=<TKWS repository> jupyter nbconvert --to notebook --execute TKWS_S1_HeldOut.ipynb
python3 testler/notebook_birim_testleri.py TKWS_S1_HeldOut.py                    # 20 checks, same environment variables
python3 testler/zincir_esitligi.py                                              # the cutting chain equals kes.py
```

`--cp1-gurultu` ("Checkpoint 1 noise") also makes a fake `TKWS_CP1_data.zip` with the given noise recordings. The noise folder needs WAV files and a `source.json` with their SHA-256, in the format of [`../../team_deliverables/B_Mert/data/noise/source.json`](../../team_deliverables/B_Mert/data/noise/source.json): the six Speech Commands background-noise recordings, or any WAV files for a code-path test if `source.json` lists their hashes. `TKWS_REPO` must be a clean checkout of commit `e4d3d63`, for example `git worktree add ../TKWS_e4d3d63 e4d3d63`. The notebook for this test is built from the source with `python3 araclar/notebook_yap.py TKWS_S1_HeldOut.py TKWS_S1_HeldOut.ipynb`; do not run the executed notebook of the study with these settings. `notebook_birim_testleri.py` ("notebook unit tests") prints `OK` or `FAIL` for each check and ends with `BÜTÜN TESTLER GEÇTİ` ("all tests passed"); `zincir_esitligi.py` ("chain equality") prints the largest difference for each case and ends with `TAMAM` ("done") or `HATA` ("error").

## Deviations from the proposal and from Checkpoint 2

* **No smoothing.** The PC demo averages the scores of the last two windows; here every window is scored on its own. This way a threshold set on the streams applies unchanged to the clips. The demo's thresholds must be recalibrated with its own smoothing.
* **Refractory period per verb.** The demo waits 1 s after any detection; here the 1 s applies to each verb separately.
* **Homographs.** Bare *aç* and *geç* can also be adjectives ("aç kalmak" = to go hungry, "geç kalmak" = to be late), and audio cannot tell them apart. The bare form counts as a positive, and no recording with a bare form enters a negative stream. The proposal's separate G4b scoring cannot be done on a read-speech corpus.
* **The E1 grammar** also includes the two-word questions, as the proposal specifies (*açar mısın*, *açabilir misiniz*); Checkpoint 2 used only the single-word forms.
* **Scores are float64 log-probabilities.** E1's score in Checkpoint 2 saturated at 1 (review point H). B0 and E2 now output logits instead of having a softmax layer; the softmax is applied in the loss and in the scoring.
* **Two Common Voice speakers in train, a quarter of the ISSAI Train shards in dev.** The reasons are given above under Split design. Because ISSAI gives no speaker IDs, speakers of the shards moved to dev may also appear in ISSAI train; this can make dev slightly optimistic but does not touch the test. (Correction: ISSAI test speakers may also appear in ISSAI train; see [Corrections](#corrections-after-the-checkpoint-3-reviews).)
* **The primary endpoint is pooled.** The verb mean of the proposal is reported as a secondary result; the reason is given under Test protocol.
* **Epoch selection** uses a threshold-free dev score; in Checkpoint 2 a threshold was tuned in every epoch on the same validation rows and the worst recall was selected.
* **durdur** was a G4 neighbour of *dur* in Checkpoint 2; with eight verbs it is a command of its own.
* **TTS** exists only for the four verbs of Checkpoint 1 (dur, söyle, bekle, durdur and their negations). The four new verbs (aç, kapat, başla, geç) have no TTS; the comparison uses the same data for every model, so this does not affect E1 − B0.
* **ISSAI and Common Voice.** ISSAI was compiled from YouTube broadcasts, while Common Voice is read by volunteers; no clip is identical across the two archives (Section 13 checks this). ISSAI has no speaker IDs, so the primary endpoint is also reported on the Common Voice test speakers alone.

## Privacy and licences

* Common Voice audio and the clips cut from it are not put on Drive, Classroom or e-mail; the archives stay only on the local disk and in the Colab session (Common Voice terms: no re-publishing and no speaker identification).
* The saved results contain no audio, no clip names and no speaker IDs; the token file carries only anonymous cluster numbers.
