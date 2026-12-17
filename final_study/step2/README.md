# Step 2: exploratory checks after the Checkpoint 3 reviews

[`../TKWS_S2_Exploratory.ipynb`](../TKWS_S2_Exploratory.ipynb) runs four checks that the reviews of 14 December 2026 asked for: test false alarms per seed (C1), a parameter-matched B0 (C2), B0 and E1 trained without synthetic speech (C3) and E1 with competing grammar paths (C4). [Step 2 in the README of the final study](../README.md#step-2-exploratory-checks-after-the-reviews) says how to run it. **It has not been run yet.** Its test numbers will be exploratory: the test set was opened once in step 1, and these checks were chosen after its results were known.

## Contents

| File | What it is |
|---|---|
| `TKWS_S2_Exploratory.py` | Source of the notebook, in percent format (`# %%` starts a code cell, `# %% [markdown]` a text cell). Data loading, labels, frontend, models, scoring and training are the step-1 code, copied line for line from [`../step1/TKWS_S1_HeldOut.py`](../step1/TKWS_S1_HeldOut.py); the text cell of each section says what step 2 adds or changes there |
| `tests/run_notebook.py` | Runs every code cell of the source in one Python process, for computers without Jupyter |
| `tests/step2_checks.py` | 17 checks of what step 2 adds to the step-1 code (below) |

Build the notebook from its source with the step-1 tool:

```bash
python3 ../step1/araclar/notebook_yap.py TKWS_S2_Exploratory.py ../TKWS_S2_Exploratory.ipynb
```

## What the notebook writes

Into the step-2 runs folder (`TKWS_RUNS`, by default `MyDrive/TKWS_S2_runs`; models, thresholds and tables, never audio):

- `runs/B0w|B0r|E1r/seed_<n>/`: `model.keras`, `summary.json`, `history.csv`, as in step 1; `runs/E1c/seed_<n>/summary.json`: the thresholds of E1c, which reuses the frozen E1 weights;
- `dondurma_kaydi_s2_<checks>.json`: the step-2 freeze record (protocol and its hash, the step-1 freeze hash, the competing forms, and the weight hash, dev score and thresholds of every new run);
- `test_results_s2_<checks>/`: `c1_fa_per_hour.csv`, `c1_fa_per_run.csv`, `models.csv`, `differences.csv`, `per_lemma.csv`, `false_accepts_by_group.csv`, `per_token_decisions_s2.npz`, `c1_false_accepts_per_recording.npz` and `results_s2.json`;
- `figures/`: `learning_curves_step2.png` (Part A) and `step2_test_exploratory.png` (Part B).

The test pass is appended to the step-1 log `test_acildi.json`, which is then copied to the step-2 folder.

## Testing

A smoke test with fake data checks the whole code path in about 10 minutes on a CPU; its numbers mean nothing. Step 2 reads a step-1 runs folder, so the step-1 smoke test runs first, on the fake archives made as in [`../step1/README.md`](../step1/README.md#testing). Both notebooks are built from their sources for this test; do not run the executed step-1 notebook of the study with these settings:

```bash
python3 ../step1/araclar/notebook_yap.py ../step1/TKWS_S1_HeldOut.py /tmp/S1_test.ipynb
python3 ../step1/araclar/notebook_yap.py TKWS_S2_Exploratory.py /tmp/S2_test.ipynb
TKWS_QUICK=1 TKWS_DEV_ZIP=/tmp/paket/TKWS_S1_gelistirme.zip TKWS_TEST_ZIP=/tmp/paket/TKWS_S1_test.zip TKWS_TEST_OPEN=1 \
    TKWS_RUNS=/tmp/runs TKWS_REPO=<TKWS repository> jupyter nbconvert --to notebook --execute /tmp/S1_test.ipynb
TKWS_QUICK=1 TKWS_DEV_ZIP=/tmp/paket/TKWS_S1_gelistirme.zip TKWS_TEST_ZIP=/tmp/paket/TKWS_S1_test.zip TKWS_TEST_OPEN=1 \
    TKWS_S1_RUNS=/tmp/runs TKWS_RUNS=/tmp/runs_s2 TKWS_REPO=<TKWS repository> \
    jupyter nbconvert --to notebook --execute /tmp/S2_test.ipynb
python3 tests/step2_checks.py TKWS_S2_Exploratory.py          # same environment variables as the line above
```

Without Jupyter, `MPLBACKEND=Agg python3 tests/run_notebook.py TKWS_S2_Exploratory.py` with the same environment variables replaces the last `nbconvert` line; it ends with `ALL ... CODE CELLS RAN`. `TKWS_REPO` must be a clean checkout of commit `e4d3d63`, as in step 1. The notebook refuses a step-1 folder whose `TKWS_QUICK` setting differs from its own, and outside `TKWS_QUICK=1` it accepts only the step-1 freeze record of the study (SHA-256 `f746d167…`).

`step2_checks.py` runs the source up to its scoring section on the fake development archive and checks:

- **E1c rule**: a window whose letters spell a competing form (a negation such as *durma*) gives no command, while *dur*, *söyle* and held-out *bekleyin* keep their verb; `score_windows`, which scores every window in the notebook, applies the same rule and keeps E1's command scores;
- **C1 interval**: the resampling of speakers and recordings equals an explicit resampling loop, centres on the observed rate, and has zero width when every recording has the same rate;
- **hits and seed subsets**: decisions over all seeds and over a subset of seeds, as used for the five seeds of B0r and E1r;
- **training rows**: B0r and E1r train on the real clips only, with balanced class weights; B0w draws exactly the batches of step-1 B0.

It prints `OK` or `FAIL` for each check and ends with `ALL CHECKS PASSED`.
