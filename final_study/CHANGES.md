# Changes after submission

The code package was submitted for Checkpoint 3 on 12 December 2026 (`BerkOguz_ProjectCode.zip`, SHA-256 `95fbbceb2aa435e0469238de2ace7ad14a28e10b99160dda1496a0d19d63e576`). Two reviews of 14 December 2026 assessed it. This file lists what was changed afterwards in this folder and which review comment each change answers. No change touches a model, a threshold, the split, a result or a saved output of the notebook; [Checks](#checks) shows how this was verified.

## Code

| # | Where | Change | Review comment |
|---|---|---|---|
| 1 | `inference/tkws_infer.py` and the notebook cell that writes it (Section 16) | The script stops with exit status 1, before it reads the audio, when the SHA-256 of the model weights differs from `weights_sha256` in `summary.json`. `--allow-hash-mismatch` runs such a model anyway and prints a warning. A wrong number of arguments prints the usage. | Implementation: "tkws_infer.py only prints whether its checkpoint matches summary.json, then continues"; "Stop on a wrong checkpoint hash". |
| 2 | Notebook Section 1 (`TKWS_S1_HeldOut.ipynb`; source `step1/TKWS_S1_HeldOut.py`) | The full commit `e4d3d6312605c7acd0cd4752aa6f4e1e86c981c5` is pinned, and an existing `TKWS_REPO` folder must be a checkout of that commit without local changes to tracked files. | Reproducibility: the setup "does not verify an existing checkout's revision"; "validate the existing source revision". |
| 3 | Notebook Section 1 | If `pip` cannot install TensorFlow 2.20.0 and Keras 3.15.1, the notebook stops instead of going on with the preinstalled versions. After the import, it checks that these are the versions loaded. `TKWS_ALLOW_OTHER_VERSIONS=1` turns the stops of items 2 and 3 into warnings. | Reproducibility: "setup can silently fall back from pinned installs"; "validate ... actual package versions". |
| 4 | Notebook Sections 1 and 15 | The Section 15 cell began with three lines that set `RUNS` to the owner's own Drive folder (`My Drive/Deep Learning/TKWS/TKWS DEMO/TKWS_S1_runs`). They are removed. Section 1 is now the only place that sets the runs folder: `TKWS_RUNS`, or `MyDrive/TKWS_S1_runs` by default. It mounts Google Drive whenever that folder is on Drive. Section 15 stops with instructions if `test_acildi.json` is not in the runs folder. | Reproducibility: "Part C hard-codes a personal Drive path"; "Part C also overwrites the configured run directory"; "replace the hard-coded Drive path with one configured location". |
| 5 | Notebook text (title cell, Sections 15 and 16) | Notes on items 1–4. The saved outputs are still those of the submitted notebook. The first output line of Section 15, `True`, came from one of the removed lines. | — |
| 6 | `requirements.txt` | The comment on the PC application now points to `../demo/requirements_demo.txt`. The package had named a path that does not exist. | — |

## Files added to the repository

| Where | What | Review comment |
|---|---|---|
| `final_study/` (whole folder) | The submitted package: notebook, split and cutting scripts, `tkws_infer.py`, checkpoints, records, results and figures. Earlier, the public repository held only the Checkpoint 1 package. | Reproducibility: "the final-study scripts ..., notebook TKWS_S1_HeldOut and tkws_infer.py are only in the course ZIP/Colab"; "final split/cutting scripts, final run files/checkpoints and anonymous per-token results ... unavailable". |
| `runs/` | All 25 runs (`model.keras`, `summary.json`, `history.csv`), copied from the shared Drive folder and checked against the freeze record. | "Supply 25 run summaries/histories/checkpoints ... through a versioned reviewer-accessible location". |

## Documentation

| Where | Change | Review comment |
|---|---|---|
| `README.md` | Running instructions for items 1–4 and the new environment variable. Known restrictions now cover the points below and the controls that have not been run yet. | — |
| `README.md`, `step1/README.md` | Speaker-disjointness is stated for Common Voice only. ISSAI has no speaker labels, so its train, dev and test parts may share speakers. | Report: "speaker-disjointness is overstated". |
| `README.md`, `step1/README.md` | ISSAI is described as broadcast speech, not read speech. | Report: "ISSAI is broadcast speech". |
| `README.md`, `step1/README.md` | The change of primary endpoint is documented with its date. The approved proposal used the verb mean (macro) of held-out recall. The protocol of this study uses the pooled recall, and the freeze record fixed that protocol on 4 December 2026 at 01:31 UTC, before the test was opened. Macro results are given next to the pooled ones. | Report: "the proposal's endpoint was macro"; "document the dated amendment". |
| `README.md`, `step1/README.md` | The test was opened once, on 4 December 2026. Any later evaluation on it is exploratory. | Report: "future reuse of the test must be exploratory". |

## Step-2 notebook

Added on 17 December 2026: [`TKWS_S2_Exploratory.ipynb`](TKWS_S2_Exploratory.ipynb), with its source, tests and README in [`step2/`](step2/). It prepares four checks that the reviews asked for. **It has not been run**, and its test numbers will be exploratory, because the test was opened once in step 1 and the checks were chosen after its results were known ([README, Step 2](README.md#step-2-exploratory-checks-after-the-reviews)). The notebook leaves every step-1 file unchanged; its test pass adds an entry to the test-opening log `test_acildi.json`.

| Check | What the notebook runs | Review comment |
|---|---|---|
| C1 | Test FA/h of every run, step-1 and new, with a 95 % interval from resampling the Common Voice speakers and ISSAI recordings of the test streams; all runs use the same resamples. The Poisson interval of step 1 is shown next to it | Experiments: "FA/h intervals pooling repeated seeds on the same audio as independent exposure". |
| C2 | **B0w**: B0 with 94 channels instead of 64 (47,668 parameters; E1 47,726), 10 seeds, trained and calibrated like B0 | Experiments: "the missing parameter-matched baseline"; "Key controls are missing (parameter-matched B0, ...)". Implementation: "E1 has about twice B0's parameters". |
| C3 | **B0r** and **E1r**: B0 and E1 trained without the 1,590 synthetic clips, 5 seeds each; compared with the same five seeds of B0 and E1 | Experiments: "missing synthetic-data/training-data ablations"; "synthetic-data ablation". |
| C4 | **E1c**: the 10 frozen E1 runs with competing grammar paths. A window gives no command when one of up to 40 frequent negations and other forms of each verb, taken from the train clips, scores at least as high as the best command form. Thresholds are set again on dev | Implementation: "the grammar has no competing (non-command) path, which the error analysis shows causes most E1 false alarms". |

## Not changed here

These review points need new work, new data or a decision by the team, so they are not changed in this folder:

- a second label audit with an agreement measure;
- a parameter-matched B0 and runs without synthetic speech: prepared in the step-2 notebook (C2, C3), not run yet;
- a B0 trained with synthetic inflected forms: not prepared, because it needs new text-to-speech clips;
- false alarms per seed with intervals that resample recordings rather than seed-hours: prepared in the step-2 notebook (C1), not run yet;
- the rise of the false-alarm rate from 2 FA/h on dev to 3.2–3.9 FA/h on test, and the training stability (noisy dev loss of B0 and E2, two groups of E1 seeds);
- an int8 version of the eight-verb models and their use in the PC application;
- evidence that TensorFlow was approved for the project;
- publishing the 1,590 synthetic training clips.

The paper's statements on these points are revised separately.

## Checks

These checks were run after the changes, with Python 3.13.18, TensorFlow 2.20.0, Keras 3.15.1 and NumPy 2.5.5.

- **Notebook.** Only the source of seven cells changed: the title cell, and two cells each of Sections 1, 15 and 16. Cell ids, metadata, execution counts and all saved outputs are byte-identical to the submitted notebook. Every code cell parses. The cell that writes `tkws_infer.py` contains exactly the script in `inference/`. Cells 0–43 equal their source in `step1/TKWS_S1_HeldOut.py`, except `TEST_OPEN = True` in Section 13, which is how the notebook ran.
- **Inference.** For the three checkpoints in `checkpoints/`, the printed output is byte-identical to `inference/expected_output/`, and every array in the `.npz` traces equals the output of the submitted script. With a `summary.json` whose `weights_sha256` was altered, the script stops with exit status 1 and writes no output. With `--allow-hash-mismatch` it runs and prints the warning.
- **Section 1.** It was run in 12 situations. A clean checkout of `e4d3d63` passes and prints the same lines as before. Another commit, local changes and a folder that is not a repository each stop it. A failed `pip` install stops it, and so does a loaded version that differs from the pinned one (both simulated). With `TKWS_ALLOW_OTHER_VERSIONS=1`, the stops for another commit, a failed install and a different loaded version became warnings. In a simulated Colab session, Drive is mounted for the default runs folder and for a `TKWS_RUNS` path on Drive, but not for a local `TKWS_RUNS` path.
- **Section 15.** With a runs folder that holds the saved files, it prints the saved output without its first line. With an empty folder, it stops and explains how to set `TKWS_RUNS`.
- **Unit tests.** `step1/testler/notebook_birim_testleri.py` runs the new Section 1 and the following cells on a fake development archive. All 20 checks pass (`BÜTÜN TESTLER GEÇTİ`).
- **Step-2 notebook.** After a step-1 smoke run on fake data, the step-2 notebook ran end to end on the same data with `TKWS_QUICK=1` on a CPU in 8.2 minutes. It trained B0w, B0r and E1r, set the E1c thresholds, wrote the step-2 freeze record, logged its test pass in `test_acildi.json` and saved every result file. With `TKWS_S2_CHECKS=C1,C4` it trained nothing and ran in 2.3 minutes. In the test pass it scored the step-1 runs again: their decisions on all test clips at all eight operating points were identical to the saved step-1 decisions, and their test FA/h equalled the saved Table 10. `step2/tests/step2_checks.py` checks the E1c rule, the C1 resampling, seed subsets and the training rows of the new runs; all 17 checks pass (`ALL CHECKS PASSED`). These runs test the code path only; their numbers mean nothing.
