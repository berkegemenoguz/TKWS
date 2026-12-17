# Final study: can compact keyword spotters recognize unseen Turkish command forms?

Code, notebook, checkpoints and records of the final project (Checkpoint 3), LCEN360 Deep Learning, İstanbul Arel University.

This folder holds the code package submitted for Checkpoint 3 (`BerkOguz_ProjectCode.zip`, 12 December 2026, SHA-256 `95fbbceb2aa435e0469238de2ace7ad14a28e10b99160dda1496a0d19d63e576`) and all 25 training runs from the shared Drive folder `TKWS_S1_runs/runs/`. After the Checkpoint 3 reviews of 14 December 2026, the set-up checks of the notebook and of `tkws_infer.py` were made strict; no model, threshold or result changed. [`CHANGES.md`](CHANGES.md) lists every change with the review comment it answers, and [Differences from the submitted ZIP](#differences-from-the-submitted-zip) at the end lists the files.

| Team member | Main part |
|---|---|
| Berk Egemen Oğuz (team lead) | data split and leakage checks, final-study design, all 25 training runs, freeze record and the one-time test |
| Mert Kiyar | Checkpoint 1 training code reused here: log-mel frontend, data loader, int8 converter ([`../team_deliverables/B_Mert/`](../team_deliverables/B_Mert/)) |
| Caner Aşılıoğlu | 1,590 synthetic training clips with listening checks; independent re-cut of the clips |
| Başak Erdağ | offline PC demonstration application, microphone calibration and rehearsals ([`../demo/`](../demo/)) |

- Paper: *Can Compact Keyword Spotters Recognize Unseen Turkish Command Forms? A Held-Out Evaluation of Three DS-CNN Models* (`BerkOguz_Project_Paper.pdf`, submitted together with the code package; it is not in this repository).
- Final notebook on Colab (shared with the course instructor): https://colab.research.google.com/drive/1bWgGzLUA4oawyCaL-i0LmFXmLjNE2dvW. The executed copy with all its outputs is [`TKWS_S1_HeldOut.ipynb`](TKWS_S1_HeldOut.ipynb) in this folder.
- The notebook clones this repository at commit [`e4d3d63`](https://github.com/berkegemenoguz/TKWS/tree/e4d3d6312605c7acd0cd4752aa6f4e1e86c981c5). That commit predates the English translation: the folder `team_deliverables/` was then named `ekip_teslimleri/`, and the code the notebook imports from it is unchanged.

**The study in one paragraph.** Turkish commands change their ending (*dur* "stop", *durun*, *durunuz*, *dursana*, *durabilir misiniz* ...). We trained three small DS-CNN keyword spotters on the bare verb only and tested them on new speakers saying forms they never heard: **B0** classifies whole surface forms (8 verbs + other + silence), **E2** adds 8 negation classes, and **E1** writes letters with CTC and scores each verb with a 72-form suffix grammar. 25 runs (B0 and E1 ten seeds each, E2 five) were trained on Colab, their thresholds were set on development data, everything was frozen and hashed, and only then the sealed test set was opened once. At 2 false alarms per hour all three models recognized under 1 % of the unseen forms (B0 0.4 %, E2 0.6 %, E1 0.9 %); E1 − B0 = +0.5 points, 95 % interval [−0.2, +1.1], so the grammar did not measurably help.

**Privacy.** This folder holds **no speech audio** except one synthetic calibration clip, and **no clip names or speaker IDs**. The Common Voice terms forbid re-hosting the audio and trying to identify speakers, so the final study's clip lists and audio archives stayed on the team's computer and in the Colab session, and the saved results carry only counts, scores and anonymous cluster numbers. The Checkpoint 1 lists elsewhere in this repository ([`../team_deliverables/`](../team_deliverables/), `../demo/models/v*/`) do name Common Voice clips and pseudonymous speaker IDs; they are not part of the final study.

## Contents

| Path | What it is |
|---|---|
| `TKWS_S1_HeldOut.ipynb` | **Final notebook with outputs**: Part A training and freeze (Sections 1–12), Part B one-time test (13–14), Part C saved results and inference (15–16) |
| `TKWS_S2_Exploratory.ipynb` | **Step-2 notebook, not run yet**: the four exploratory checks that the reviews asked for ([Step 2](#step-2-exploratory-checks-after-the-reviews)) |
| `inference/` | `tkws_infer.py` (standalone inference with a frozen checkpoint), a test input (`calibration_dur_soyle_bekle.wav`, synthetic) and its expected output |
| `checkpoints/` | The three dev-best checkpoints (`model.keras` + `summary.json`); **`E1_seed47` is the validation-selected checkpoint**; `selection.json` states the rule and hashes |
| `runs/` | **All 25 runs** (`<model>/seed_<n>/`: `model.keras`, `summary.json`, `history.csv`), copied from the Drive folder `TKWS_S1_runs/runs/` (Section 5) |
| `step1/` | Data split (`s1_bolme.py`), clip cutting and packaging (`s1_kes_paketle.py`), notebook source (`TKWS_S1_HeldOut.py`), tools (`araclar/`), tests (`testler/`), and [`README.md`](step1/README.md), the step-by-step guide |
| `step2/` | Source of the step-2 notebook (`TKWS_S2_Exploratory.py`), its tests (`tests/`) and [`README.md`](step2/README.md) |
| `configs/` | `protocol.json` (study protocol fixed before the test: split, seeds, training, selection, scoring, test analyses), `class_mapping.json`, `data_sources.json`, and `frontend_and_model.json` (the Checkpoint 1–2 configuration whose frontend and model sections the notebook uses; its label list and seeds are replaced by `protocol.json`) |
| `records/` | `dondurma_kaydi.json` (**freeze record**), `test_acildi.json` (test-opening log), `split_manifest.json` (split definition and hashes) |
| `results/` | All saved test results (Table 10, differences, sensitivity, per verb, DET points, per-token decisions of every run) |
| `logs/` | `runs_summary.csv` (all 25 runs) and epoch-by-epoch training logs of the three packaged checkpoints |
| `figures/` | The eight paper figures and the scripts that regenerate them from the files above |
| `requirements.txt` | Python packages for inference, figures and the notebook |
| `CHANGES.md` | Changes made after submission, each with the review comment it answers, and the checks that were run |
| [`../team_deliverables/B_Mert/`](../team_deliverables/B_Mert/) | The team code the notebook imports (`tkws_demo`: log-mel frontend, configuration, data rules), with licenses |
| [`../demo/`](../demo/) | Offline PC demonstration application from Checkpoint 1 (Windows; three-command int8 model) |

Several file and folder names are Turkish because they are part of the records and the code that produced them: *dondurma kaydı* = freeze record, *test açıldı* = test opened, *bölme* = split, *kes, paketle* = cut, package, *araçlar* = tools, *testler* = tests. [`../GLOSSARY.md`](../GLOSSARY.md) translates all of them.

## 1. Quick start: run the selected checkpoint (CPU, about 1 minute)

```bash
cd final_study
python3 -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python3 inference/tkws_infer.py checkpoints/E1_seed47/model.keras checkpoints/E1_seed47/summary.json \
        inference/calibration_dur_soyle_bekle.wav inference/outputs/demo_E1_seed47.npz
```

Expected output (also in `inference/expected_output/demo_E1_seed47.txt` and in Section 9 of the paper; TensorFlow may print a few information lines first, hide them with `TF_CPP_MIN_LOG_LEVEL=2`):

```
weights SHA-256 matches the freeze summary: True 9846b6f799e6552c
parameters: 47726 | output (49, 30)
11.25 s input, 123 windows, 115 above the gate; thresholds (2 FA/h): aç -0.25, kapat -0.63, dur -0.30, durdur -1.15, başla -1.86, bekle -3.05, geç -0.27, söyle -2.46
event at   1.8 s: söyle  score  -0.685 (P = 0.5042) best form "söyle" | greedy letters "söyle"
event at   3.2 s: bekle  score  -1.553 (P = 0.2117) best form "bekle" | greedy letters "ekle"
event at   5.7 s: söyle  score  -0.420 (P = 0.6573) best form "söyle" | greedy letters "söyle"
event at   7.0 s: bekle  score  -1.328 (P = 0.2649) best form "bekle" | greedy letters "ekle"
event at   8.8 s: dur    score  -0.302 (P = 0.7391) best form "dur" | greedy letters "dur"
event at   9.5 s: söyle  score  -0.660 (P = 0.5166) best form "söyle" | greedy letters "söyle"
event at  10.7 s: bekle  score  -2.383 (P = 0.0923) best form "bekle" | greedy letters "ekl"
```

The clip is a synthetic voice saying *dur, söyle, bekle* three times each; it belongs to no data split, so it checks the end-to-end path, not accuracy. E1 finds 7 of the 9 commands with no false alarm; the two missed *dur* windows did pick *dur* (P = 0.66 and 0.63) but stayed under its threshold of 0.74.

**What the script does.** It loads the checkpoint, recomputes the SHA-256 of its weights and compares it with `summary.json` (the same hash as in the freeze record), stops with an error (exit status 1) if they differ, reads the WAV file (any channel count and sample rate; mixed to mono and resampled to 16 kHz), and applies the decision rule of the study: every 100 ms the last 1 s of audio becomes a 98 × 40 log-mel window; windows quieter than −65 dBFS are skipped; a verb fires when it is the winner and its score reaches that verb's threshold; the same verb cannot fire again within 1 s. Each event line gives the end time of the window, the verb, its log-probability score and probability, and for E1 the best grammar form and the letters of the most likely path. The `.npz` file keeps the traces (waveform, per-window scores, winners, gate, thresholds, events, raw outputs, features).

**Arguments.** `tkws_infer.py MODEL.keras SUMMARY.json INPUT.wav OUT.npz [OPERATING_POINT] [--allow-hash-mismatch]`. The operating point is one of `'0.5 FA/h'`, `'1 FA/h'`, `'2 FA/h'` (default, the primary one), `'5 FA/h'`, `'10 FA/h'`, `'20 FA/h'`, `'FRR 5%'`, `'FRR 10%'`; all thresholds were set on development data. `--allow-hash-mismatch` runs a model whose weights do not match its `summary.json` and prints a warning; its output then describes no frozen run, so use it only for debugging. The other checkpoints run the same way, and so does every run in `runs/`:

```bash
python3 inference/tkws_infer.py checkpoints/B0_seed43/model.keras checkpoints/B0_seed43/summary.json \
        inference/calibration_dur_soyle_bekle.wav inference/outputs/demo_B0_seed43.npz        # 5 of 9 events
python3 inference/tkws_infer.py checkpoints/E2_seed44/model.keras checkpoints/E2_seed44/summary.json \
        inference/calibration_dur_soyle_bekle.wav inference/outputs/demo_E2_seed44.npz        # 9 of 9 events
```

Any 16-bit WAV recording works as input. Results on other audio are not comparable with the paper, whose thresholds were set on the Common Voice dev streams (read speech).

## 2. The final notebook

`TKWS_S1_HeldOut.ipynb` runs on Colab with a T4 GPU and keeps models, thresholds and tables (never audio) in the Google Drive folder `MyDrive/TKWS_S1_runs`.

| Part | Sections | What happens | Saved outputs in this copy |
|---|---|---|---|
| A | 1–12 | setup, protocol, data loading and audits, labels and the E1 grammar, data exploration, speaker split and leakage checks, frontend, models, decision rule, training of all 25 runs, dev thresholds and results, freeze record | Colab T4 session of 3–4 December 2026: training lines of all 25 runs, dev tables and figures, the freeze-record check |
| B | 13–14 | the one-time held-out test: archive and freeze checks, Table 10, secondary analyses, DET points, saving | the test was opened once, on 4 December 2026 at 11:23:58 UTC; the Drive copy was saved right after the archive checks, so 13.1–13.5 show no printed output |
| C | 15–16 | read-only view of the saved test results; inference with the selected checkpoint (the same `tkws_infer.py` as above) | Colab T4 session of 12 December 2026: the saved tables and both test figures; the three checkpoints on the calibration clip (same text as `inference/expected_output/`) and the score plot |

**Running Part C (no data needed).** Open the notebook in Colab, run Section 1, then run Sections 15 and 16. **Do not run Section 13**: the test was opened once, and every opening is appended to `test_acildi.json`. Section 1 clones the team repository at commit `e4d3d63` and stops if an existing checkout is at another commit or has local changes. It installs TensorFlow 2.20.0 and Keras 3.15.1, checks that these versions are loaded, and mounts Google Drive. Section 1 is the only place that sets the runs folder: `TKWS_RUNS` if it is set, otherwise `MyDrive/TKWS_S1_runs`. If `TKWS_S1_runs` was shared with you rather than owned by you, add a shortcut to it in *My Drive* (Drive: right-click the folder → Organize → Add shortcut). Or run `import os; os.environ['TKWS_RUNS'] = '/content/drive/MyDrive/<folder>/TKWS_S1_runs'` in a new cell before Section 1. Section 15 stops with this advice if it does not find `test_acildi.json`. In the submitted notebook, the Section 15 cell began with three lines that set `RUNS` to the owner's own Drive folder; these lines were removed after the review ([`CHANGES.md`](CHANGES.md)). Without Drive access, the same results are in this folder: the inference in Section 1 of this README and the saved tables in `results/` (Section 6).

**Environment variables** (all optional on Colab):

| Variable | Default | Meaning |
|---|---|---|
| `TKWS_REPO` | `/content/TKWS` | team repository; cloned at `e4d3d63` if missing; an existing folder must be a checkout of that commit without local changes |
| `TKWS_RUNS` | `MyDrive/TKWS_S1_runs` (Colab), `./s1_runs` (elsewhere) | runs, thresholds, freeze record and results; Section 1 chooses the folder and the later sections use its choice |
| `TKWS_ALLOW_OTHER_VERSIONS` | `0` | `1` turns the set-up stops of Section 1 into warnings: another commit or local changes in `TKWS_REPO`, or TensorFlow 2.20.0 / Keras 3.15.1 not installed or not loaded. Numbers may then differ from the reported run |
| `TKWS_WORK` | `/content/s1_data` | where the archives are extracted |
| `TKWS_DEV_ZIP`, `TKWS_TEST_ZIP` | `/content/TKWS_S1_gelistirme.zip`, `/content/TKWS_S1_test.zip` | development (*geliştirme*) and test archives made by `s1_kes_paketle.py` |
| `TKWS_TEST_OPEN` | `0` | `1` opens the test (same as `TEST_OPEN = True` in Section 13) |
| `TKWS_QUICK` (+ `_EPOCHS`, `_PATIENCE`, `_STEPS`) | `0` | smoke test of the code path on tiny settings; never for reporting |

### Step 2: exploratory checks after the reviews

`TKWS_S2_Exploratory.ipynb` runs four checks that the Checkpoint 3 reviews asked for. **It has not been run yet.** Its test numbers will be exploratory: the test was opened once in step 1, and these checks were chosen after its results were known, so they can neither confirm nor overturn the step-1 result. As in step 1, the new runs, their thresholds and the analyses are written to a freeze record before the test archive is loaded, and the test pass is added to `test_acildi.json`.

| Check | Review comment it answers | What runs | T4 time (estimate) |
|---|---|---|---|
| C1 | The FA/h intervals counted the false alarms of all seeds on the same audio as independent | test FA/h of every run, with a 95 % interval from resampling the test streams (Common Voice speakers, ISSAI recordings) | part of the test pass |
| C2 | No parameter-matched baseline; E1 has about twice the parameters of B0 | **B0w**: B0 with 94 channels instead of 64 (47,668 parameters; E1 47,726), 10 seeds | 2–3.5 h |
| C3 | No run without the synthetic clips, which are 46 % of the command examples in training | **B0r** and **E1r**: B0 and E1 trained without the 1,590 synthetic clips, 5 seeds each | about 4 h |
| C4 | The grammar has no competing path for words that are not commands | **E1c**: the 10 frozen E1 runs, not retrained; a verb wins a window only if its best command form beats the best of up to 40 frequent negations and other forms of each verb from the train part; thresholds set again on dev | under 1 h |

**Running it on Colab.** Open https://colab.research.google.com/github/berkegemenoguz/TKWS/blob/main/final_study/TKWS_S2_Exploratory.ipynb, choose a T4 GPU, upload `TKWS_S1_gelistirme.zip` to `/content` and choose *Run all*. Part A (Sections 1–11) trains the new runs, sets their thresholds on dev and writes the step-2 freeze record. New runs are saved to `MyDrive/TKWS_S2_runs` and loaded instead of retrained when the notebook runs again, so after a disconnect *Run all* continues where it stopped. Part B (Section 12) runs only after `TEST_OPEN = True` is set in Section 12, with `TKWS_S1_test.zip` uploaded to `/content`. All four checks together need roughly 7–10 hours on a T4. The step-2 notebook reads the step-1 runs, uses the same code revision and accepts the same environment variables as the step-1 notebook, plus these:

| Variable | Default | Meaning |
|---|---|---|
| `TKWS_S1_RUNS` | `MyDrive/TKWS_S1_runs`; if that is missing, `final_study/` of a fresh clone of this repository | the frozen step-1 runs, freeze record and test log |
| `TKWS_RUNS` | `MyDrive/TKWS_S2_runs` (Colab), `./s2_runs` (elsewhere) | new runs, thresholds, the step-2 freeze record and results |
| `TKWS_S2_CHECKS` | `C1,C2,C3,C4` | the checks to run; C1 is always included, and `C1,C4` needs no training |

[`step2/README.md`](step2/README.md) lists the saved files and the smoke test with fake data.

## 3. Reproducing the study from the raw corpora

The audio cannot be redistributed, so a full rerun starts from the public corpora. Appendix D of the paper summarizes these steps, and [`step1/README.md`](step1/README.md) gives them with all options.

1. **Get the data** (`configs/data_sources.json`): Common Voice Scripted Speech 27.0 Turkish (`cv-corpus-27.0-2026-09-11`, Mozilla Data Collective dataset `cmu5wkah500c2o10719lem8m8`, 2,992,390,702 bytes, SHA-256 `10becdc2…`); the ISSAI Turkish Speech Corpus (`ISSAI_TSC_218.tar.gz` on Hugging Face, MIT); the six Speech Commands v0.02 background-noise recordings (CC BY 4.0); and the 1,590 synthetic training clips of Checkpoint 1.
2. **Align words**: Montreal Forced Aligner 3.4.3 TextGrids for Common Voice and ISSAI (the team's Week 4 pipeline), in the folder layout that `s1_bolme.py` reads: `<DATA>/ham/cv/cv-corpus-27.0-*/tr/validated.tsv`, `<DATA>/hizalama/cv`, `<DATA>/hizalama/issai`, `<DATA>/korpus/issai_metinler.tsv` (*ham* = raw, *hizalama* = alignment, *korpus* = corpus, *metinler* = texts).
3. **Split** (any computer, about 1 minute; reads text and alignments only, no audio):
   ```bash
   python3 step1/s1_bolme.py <DATA> s1_out --yalniz-senaryo    # counts per verb for other split shares
   python3 step1/s1_bolme.py <DATA> s1_out                     # defaults = the parameters of the study
   ```
   It writes `klip_listesi_s1.csv` (clip list), `akis_listesi_s1.csv` (stream list), `split_registry_s1.json` and a summary, and exits with code 1 if any leakage check fails. With the same inputs, the SHA-256 of the three files equals the values in `records/split_manifest.json`.
4. **Cut and package** (9 minutes on the team laptop; ISSAI is streamed from Hugging Face unless a local copy is given):
   ```bash
   python3 step1/s1_kes_paketle.py s1_out package --cv-kok <DATA>/ham/cv/cv-corpus-27.0-*/tr \
           --cp1-veri <TKWS_CP1_data.zip> [--issai-kaynak <ISSAI_TSC_218.tar.gz>]
   ```
   Result: `package/TKWS_S1_gelistirme.zip` (train, dev, dev streams, noise) and `package/TKWS_S1_test.zip` (test clips and streams), with their SHA-256 in `package/paket_ozeti.json`. Ours were `279a1d98…` and `8dc17b2f…`.
5. **Train** (Colab, T4 GPU, about 10 hours): upload only the development archive to `/content`, choose *Runtime → Run all*. Sections 10–12 train the 25 runs (runs already on Drive are loaded, not retrained), set thresholds on the dev negative streams and write the freeze record.
6. **Test** (once): set `TEST_OPEN = True` in Section 13, upload the test archive and run from Section 13. The notebook refuses a test archive whose hash differs from the one recorded at cutting time and checks every model against the freeze record before scoring.

Seeds and code are fixed, but GPU kernels are not bit-exact, so a rerun gives close rather than identical numbers. A **smoke test without real data** checks the whole code path in a few minutes on a CPU: `step1/testler/sahte_veri.py` builds a fake corpus, then the notebook runs with `TKWS_QUICK=1`; `step1/testler/notebook_birim_testleri.py` runs 20 unit checks and `step1/testler/zincir_esitligi.py` checks that the cutting chain equals the team's `kes.py` (commands in [`step1/README.md`](step1/README.md#testing)).

**Runtime and hardware.**

| Step | Hardware | Time |
|---|---|---|
| split, cutting | team laptop (macOS) | about 1 min; 9 min |
| training, 25 runs | Colab NVIDIA T4 | 9 h 50 min in total: 8–16 min per B0 or E2 run, 33–64 min per E1 run (`logs/runs_summary.csv`) |
| inference, one checkpoint on the 11-s clip | any CPU | under 1 min including TensorFlow start-up |
| latency per 1-s window (frontend + model + scoring) | one thread of an Intel Xeon at 2.1 GHz | median 2.4 ms (B0), 9.3 ms (E1); varies with the CPU (`figures/scripts/latency.py`) |

Software of the reported run: Python 3.13.16, TensorFlow 2.20.0, Keras 3.15.1, NumPy 2.4.6 (Colab). The inference and figure scripts were re-checked with Python 3.13.18 and NumPy 2.5.3 and gave identical outputs.

## 4. Data, labels and split

- **Classes** (`configs/class_mapping.json`): eight verbs (lemmas) *aç, kapat, dur, durdur, başla, bekle, geç, söyle* (open, close, stop, stop it, start, wait, skip, say). B0 has 10 outputs (8 verbs + *diğer* "other" + *sessizlik* "silence"); E2 has 18 (B0 + one negation class per verb); E1 has 30 outputs per 20-ms frame (CTC blank + 29 Turkish letters) and scores each verb by the best of its 9 allowed forms (72 forms in total).
- **Labels** follow the written word: G1 bare stem (the only command form in training); H1 *-(y)In* and H2 *-(y)InIz, -sAnA, -(y)Iver* and two-word questions (held-out forms, test only); G2 negated imperatives, G3 other forms of the same verb, G4a sound-alike words, random words and silence are negatives.
- **Preprocessing**: 1-s clips at 16 kHz centred on the aligned word; 512-point STFT with 25-ms window and 10-ms hop; log power of 40 mel bands from 20 to 7,600 Hz, giving 98 × 40 ([`../team_deliverables/B_Mert/tkws_demo/frontend.py`](../team_deliverables/B_Mert/tkws_demo/frontend.py), settings in `configs/frontend_and_model.json`; `tkws_infer.py` contains the same frontend). Only training clips are augmented: gain −45 to +6 dB, Speech Commands noise (p = 0.8, 5–20 dB SNR) and SpecAugment-style masks.
- **Split** (`records/split_manifest.json`): by speaker. Common Voice speakers who read a held-out form go to test, except the two with the most recordings, who go to train without their held-out sentences; the others are assigned by a salted SHA-256 bucket (70 / 20 / 10 % train / dev / test, salt `tkws-demo-ayrim-v1`). ISSAI keeps its partitions, and 46 of its 180 training shards move to dev. Result: 18,075 / 4,220 / 5,185 clips from 1,150 / 340 / 230 Common Voice speakers plus ISSAI; 467 bare and 157 held-out test tokens; negative streams of 4.1 h (dev) and 6.0 h (test). Every leakage check (shared speakers, shared recordings, identical audio, held-out forms in train or dev) returned zero.

## 5. Checkpoints and runs

| Folder | Role | Dev selection score | Best epoch / epochs run | Parameters | Weights SHA-256 |
|---|---|---|---|---|---|
| `checkpoints/E1_seed47` | **validation-selected**: highest dev score of all 25 runs | 0.870 | 43 / 51 | 47,726 | `9846b6f799e6552c…` |
| `checkpoints/B0_seed43` | dev-best B0 (baseline) | 0.762 | 31 / 39 | 24,778 | `168df43f688c7310…` |
| `checkpoints/E2_seed44` | dev-best E2 | 0.765 | 30 / 38 | 25,298 | `0619dbfcaf158a48…` |

- `model.keras` is the Keras 3 file (architecture and weights) of the epoch with the best dev selection score; `summary.json` gives the model kind, seed, epochs, dev score, weight and protocol hashes, the per-verb thresholds of all eight operating points (log-probabilities) and the dev metrics.
- **Architecture**: the MLPerf Tiny DS-CNN encoder (24,128 parameters; a 10 × 4 stride-2 convolution and four depthwise-separable blocks of 64 channels; notebook Section 8). B0 and E2 add average pooling and one dense layer; E1 keeps the 49 time steps and adds a 1 × 1 convolution to 16 channels, a 64-unit dense layer and a 30-way letter layer per step.
- **Selection rule**: for each run, the epoch with the highest dev selection score (mean over verbs with at least 5 dev positives of the mean recall at clip false-accept rates 0–5 %); patience 8, at most 60 epochs; thresholds on the dev negative streams (2 FA/h allows one dev event per verb). All 25 runs are reported in the paper; the highest-scoring run serves only the demonstration. No choice used test data.
- **All 25 runs** are in `runs/<model>/seed_<n>/` (`model.keras`, `summary.json`, `history.csv`), copied unchanged from the Drive folder `TKWS_S1_runs/runs/` that was shared with the course instructor. For every run the weights hash, best epoch, dev selection score, protocol hash and all thresholds in `summary.json` equal the freeze record, and the SHA-256 of the weights recomputed from `model.keras` equals the hash recorded there. The three packaged checkpoints are byte-identical to `runs/B0/seed_43`, `runs/E1/seed_47` and `runs/E2/seed_44`. `logs/runs_summary.csv` was written before this copy, so its `in_package` column still names the Drive folder for the other 22 runs.
- Training settings (`configs/protocol.json`): Adam, learning rate 0.001, batch 32, L2 weight decay 0.0001, class- and subgroup-balanced sampling; seeds B0 42–51, E2 42–46, E1 42–51.

## 6. Experiment evidence

- **Freeze record** `records/dondurma_kaydi.json` (written 4 December 2026, 01:31:46 UTC; file SHA-256 `f746d167c1aeab6fdd1372c63f9797dc8a1c028b5e63aa214819f090460bc42c`): the protocol and its hash, the hashes of the split lists and both archives, and for all 25 runs the weight hash, best epoch, dev score and thresholds. `records/test_acildi.json` logs the single opening of the test (11:23:58 UTC, same freeze hash). `sha256(json.dumps(protocol, sort_keys=True, ensure_ascii=False))` of `configs/protocol.json` gives the recorded `protocol_sha256` (`be2aab08…`).
- **Run IDs** are `<model>/seed_<n>` (for example `E1/seed_47`) in the freeze record, in `runs/` and in `logs/runs_summary.csv`, which lists for every run the best epoch, dev score, dev recall and false alarms, training minutes, per-seed test recall and weight hash.
- **Learning curves**: `runs/*/seed_*/history.csv` and `logs/history/*.csv` (train and dev loss, selection score and per-verb partial AUC per epoch) and Figure 5.
- **Test results** (`results/`): `results.json` (primary endpoint, intervals, paired differences, token counts, test hours), `table10.csv`, `table10_differences.csv`, `sensitivity.csv`, `per_lemma.csv`, `det_points.csv`, and `per_token_decisions.npz` (decision of every run at every operating point for each of the 5,185 test clips, with verb, group, family, source and an anonymous cluster number). `results/derived/per_seed_recall.json` is computed from it by `figures/scripts/per_seed_recall.py`.

Main results on the test set at 2 FA/h (means over seeds; 95 % cluster-bootstrap intervals, 10,000 resamples):

| Model | Seeds | Held-out recall (primary) | Seen bare-form recall | Test FA/h | Negations accepted | Macro-F1 |
|---|---|---|---|---|---|---|
| B0 | 10 | 0.4 % [0.1, 0.8] | 15.5 % | 3.91 | 0.36 % | 0.255 |
| E2 | 5 | 0.6 % [0.1, 1.3] | 18.8 % | 3.41 | 0.00 % | 0.271 |
| E1 | 10 | 0.9 % [0.2, 1.6] | 13.8 % | 3.17 | 0.12 % | 0.276 |

Confirmatory comparison E1 − B0: +0.5 points, 95 % interval [−0.2, +1.1], share of resamples ≤ 0: 0.10. E2 − B0: +0.3 points [−0.2, +0.8]. The approved proposal had named the mean over the eight verbs (macro) as the primary endpoint; here it is secondary (Section 8). It gives the same conclusion: B0 0.4 %, E2 0.8 %, E1 0.8 %; E1 − B0 = +0.3 points [−0.5, +1.3] (`results/results.json`, `table10_differences.csv`).

**Regenerating the figures** (fonts: Liberation Serif or Times New Roman):

```bash
python3 inference/tkws_infer.py checkpoints/E1_seed47/model.keras checkpoints/E1_seed47/summary.json \
        inference/calibration_dur_soyle_bekle.wav inference/outputs/demo_E1_seed47.npz
python3 inference/tkws_infer.py checkpoints/B0_seed43/model.keras checkpoints/B0_seed43/summary.json \
        inference/calibration_dur_soyle_bekle.wav inference/outputs/demo_B0_seed43.npz
python3 figures/scripts/per_seed_recall.py          # results/derived/per_seed_recall.json
for f in figures/scripts/fig[1-8]_*.py; do python3 "$f"; done   # PNG files in figures/generated/
python3 figures/scripts/latency.py                  # latency per window (B0, E1)
python3 figures/scripts/analyze_tokens.py           # error counts quoted in the paper
```

The regenerated PNG files are pixel-identical to `figures/fig1_problem.png` … `figures/fig8_demo.png` on the checked set-up (Section 3).

## 7. PC application

[`../demo/`](../demo/) is the offline Windows application of Checkpoint 1 (Başak Erdağ). It runs the Checkpoint 1 int8 model for three commands (*dur, söyle, bekle*) on microphone or file input and shows each detection with its confidence and latency (paper Figure 8c; 23–35 ms mean trigger-to-display latency in rehearsals; no audio stored). The eight-verb checkpoints are not integrated into it. Set-up and keys are in [`../demo/README.md`](../demo/README.md); in short, on Windows with Python 3.12: `1_download_packages_online_pc.bat` on a PC with internet, then `2_install_offline_demo_pc.bat` and `run_demo.bat` on the demo PC (`run_demo.bat --bundle models/v1 --int8 --wav calibration_dur_soyle_bekle.wav` for file input).

## 8. Known restrictions

- The audio, clip lists and alignments are not included (Common Voice terms), and the word-alignment step of Week 4 is not part of this folder; a full rerun needs the corpora, the alignments and the team's Checkpoint 1 archive with the synthetic clips and noise, which is not shared because it also holds Common Voice clips.
- GPU training is not bit-exact; reruns give close, not identical, numbers.
- **The test is spent.** The confirmatory test was its single opening on 4 December 2026. Any later evaluation on it, for example of new models or of the controls asked for in the review, is exploratory and must not inform any choice.
- Recall on unseen forms is below 1 % for all models; the models are research prototypes for read speech and must not control real devices.
- The eight-verb models exist as float32 Keras files only (no int8 or TFLite conversion) and are not in the PC application.
- In the notebook, Sections 13.1–13.5 show no printed output (see Section 2); Section 15 displays the results they saved.
- **Speakers are disjoint only in Common Voice.** ISSAI has no speaker labels, so its train, dev and test parts may share speakers. This concerns 1 of the 157 held-out test tokens, 7 of the 467 bare test tokens, 1,259 of the 4,561 negative test clips and the 1-hour ISSAI test stream. On the Common Voice tokens alone, E1 − B0 is unchanged: +0.5 points [−0.2, +1.1] (`results/sensitivity.csv`).
- **Speaking style.** Common Voice is read speech; ISSAI was compiled from YouTube broadcasts. Thresholds were set on Common Voice dev streams only, and the test streams are 5 h of Common Voice and 1 h of ISSAI.
- **Primary endpoint.** The approved proposal named the macro mean over verbs; this study uses the pooled recall, because the held-out token counts differ greatly between verbs. The change is part of `configs/protocol.json`, whose hash the freeze record fixed on 4 December 2026 at 01:31 UTC, before the test was opened at 11:23 UTC. The macro result is reported as secondary (Section 6).
- **Labels follow the written word.** Bare *aç* and *geç* always count as commands, although they are often adjectives ("hungry", "late") or not addressed to a device; the study measures detection of the verb form, not command intent. One listening check of 100 labels at Checkpoint 2 found 89 correct; there was no second annotator and no agreement measure.
- **Missing controls.** E1 has about twice the parameters of B0 (47,726 against 24,778) and no parameter-matched B0 was trained. Synthetic speech supplies 46 % of the command examples in training, with no run without it. The step-2 notebook prepares both controls (C2 and C3) and competing grammar paths for E1 (C4), but it has not been run, and its results will be exploratory ([Step 2](#step-2-exploratory-checks-after-the-reviews)). A B0 trained with synthetic inflected forms needs new text-to-speech clips and is not prepared.
- **False-alarm intervals.** The test FA/h intervals of the paper count the false alarms of all seeds on the same 6 h of audio as independent, so they are too narrow; per-seed rates with intervals over recordings would be correct. Check C1 of the step-2 notebook computes these from the saved models; it has not been run yet. Test FA/h (3.2–3.9) is also above the 2 FA/h set on dev.

## 9. Licenses and attribution

Common Voice: CC0, with Mozilla's terms (no re-hosting, no speaker identification). ISSAI Turkish Speech Corpus: MIT. Speech Commands noise: CC BY 4.0 ([`../team_deliverables/B_Mert/licenses/`](../team_deliverables/B_Mert/licenses/)). Text-to-speech models EMA-TTS, FreyaTTS-small and VoxCPM2: Apache-2.0. DS-CNN reference: MLCommons Tiny, Apache-2.0 ([`../team_deliverables/B_Mert/licenses/MLCOMMONS_LICENSE.md`](../team_deliverables/B_Mert/licenses/MLCOMMONS_LICENSE.md)). TensorFlow and Keras: Apache-2.0.

## 10. AI assistance

At the team lead's request, Claude Code (Anthropic, model Claude Opus 5.5) wrote the final-study scripts and notebook, `tkws_infer.py`, the analysis and figure scripts and this package, and drafted the paper; after the reviews it also wrote the step-2 notebook, which has so far run only on fake data ([`step2/README.md`](step2/README.md)). Claude and OpenAI Codex had helped with the reused Checkpoint 1 code. No AI output serves as evidence: the team lead ran every script on the real data, the leakage checks and 20 unit checks passed, the hashes match the freeze record, and every number was regenerated from the saved results (paper, Appendix B).

## Differences from the submitted ZIP

- **Unchanged files.** The test input of the inference script and its expected output, the checkpoints, configurations, records, results, logs, figures and figure scripts, and every script and test in `step1/` except the notebook source are byte-identical to the ZIP.
- **Changed after the review** ([`CHANGES.md`](CHANGES.md)): the notebook `TKWS_S1_HeldOut.ipynb` and its source `step1/TKWS_S1_HeldOut.py` (cell sources only; the saved outputs are unchanged), `inference/tkws_infer.py`, and one comment in `requirements.txt`.
- **Added:** `runs/`, the 25 run folders of the shared Drive folder (Section 5), `CHANGES.md`, and after the reviews the step-2 notebook `TKWS_S2_Exploratory.ipynb` with `step2/`.
- **Not duplicated:** the ZIP's `team_library/` is a copy of `ekip_teslimleri/B_Mert/` at commit `e4d3d63` (`tkws_demo/`, `config/`, `licenses/`, `requirements.txt`); these files are unchanged in [`../team_deliverables/B_Mert/`](../team_deliverables/B_Mert/). The ZIP's `demo/` is this repository's `demo/` at commit `e4d3d63` without four files that list Common Voice clip names (`models/v0|v1/validation_predictions.csv`, `models/v0|v1/calibration.json`), plus a `README.md`; its English version is now [`../demo/README.md`](../demo/README.md).
- **Documents:** this README is the ZIP's README with the student ID column removed and the paths changed to this repository. One command is corrected: for file input the ZIP gave `run_demo.bat --wav calibration_dur_soyle_bekle.wav`, which makes the application switch to the English reference model; Section 7 now adds `--bundle models/v1 --int8`. `step1/OKUBENI.md`, the Turkish step-by-step guide, is replaced by its English translation [`step1/README.md`](step1/README.md).
