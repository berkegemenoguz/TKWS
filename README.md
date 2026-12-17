# TKWS: Turkish keyword spotting, PC demo, project package and final study

This repository holds the PC demo of the Turkish keyword spotting (TKWS) course project and the team deliverables behind it. The demo listens to the microphone continuously, detects the commands **dur** ("stop"), **söyle** ("say") and **bekle** ("wait") and shows them on screen. It does not record audio, and after installation it needs no internet connection.

The final study of the project is in [`final_study/`](final_study/README.md): three small keyword spotters trained on eight bare Turkish verbs and tested once, on new speakers, on inflected command forms they never heard.

The package was assembled from the team deliverables on 1 November 2026 and translated into English in December 2026 (see [Language and changes](#language-and-changes)). Turkish words remain only where they are data: the spoken commands, transcripts, class labels and the field names of records that are kept byte-identical. [GLOSSARY.md](GLOSSARY.md) explains every Turkish term, file name and field name that remains.

## Contents

| Folder | Contents |
|---|---|
| `demo/` | Ready-to-run demo: Başak's application, Mert's `tkws_demo/` runtime code and the complete `models/` folder (v0 and v1), the English reference model (`kws_ref_model.tflite`) and Caner's calibration clip |
| `team_deliverables/A_Egemen/` | Clip list, train/validation split, test exclusion registry, the clip cutter `kes.py`, task sheet, data card |
| `team_deliverables/B_Mert/` | Training and export code, tests, GPU training results (`results/gpu/`), validation reports, progress report, task sheet |
| `team_deliverables/C_Caner/` | Task sheet, TTS note, completion report |
| `team_deliverables/D_Basak/` | Task sheet, setup note (the application itself is in `demo/`) |
| `final_study/` | Final study (Checkpoint 3): split and cutting scripts, the executed Colab notebook, all 25 training runs, the three selected checkpoints, freeze and test records, results, figures, a standalone inference script, and a step-2 notebook with the exploratory checks asked for in the reviews (not run yet) |

## Final study (Checkpoint 3)

The final study asks whether compact keyword spotters trained only on the bare verb (*dur* "stop") recognize unseen inflected forms (*durun*, *durunuz*, *dursana*, *durabilir misiniz* ...). Three DS-CNN models were compared: B0 (word classifier), E2 (B0 with negation classes) and E1 (CTC letters scored with a suffix grammar). 25 runs were trained, frozen and hashed before the held-out test was opened once, on 4 December 2026. At 2 false alarms per hour (set on development data) all three recognized under 1 % of the unseen forms, and E1 − B0 was +0.5 points with a 95 % interval of [−0.2, +1.1]. [`final_study/README.md`](final_study/README.md) describes the code, the evidence and how to run the selected checkpoint in a minute on a CPU. [`final_study/CHANGES.md`](final_study/CHANGES.md) lists what was changed after the Checkpoint 3 reviews; no model, threshold or result changed. The step-2 notebook [`final_study/TKWS_S2_Exploratory.ipynb`](final_study/TKWS_S2_Exploratory.ipynb) prepares the controls the reviews asked for (a parameter-matched B0, training without synthetic speech, competing grammar paths and per-seed false-alarm rates); it has not been run, and its results will be exploratory because the test has been used.

## Quick start (Windows, Python 3.12, 64-bit)

1. Copy the `demo/` folder to the computer (for example `C:\TKWS_demo`).
2. Check that Python 3.12 is installed: `py -0`. Use 3.12: the demo was installed and tested on Windows only with Python 3.12, and the installer scripts call `py -3.12`. TensorFlow 2.20 does not support Python 3.14.
3. In the folder:

   ```
   py -3.12 -m venv .venv312
   .\.venv312\Scripts\Activate.ps1
   python -m pip install -r requirements_demo.txt
   python check_setup.py
   ```

   If Activate.ps1 fails, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. If the demo computer has no internet: run `1_download_packages_online_pc.bat` on a computer with internet access, then `2_install_offline_demo_pc.bat` on the demo computer.
4. In the Windows sound settings, turn off **Audio enhancements** for the microphone (noise suppression and echo cancellation should be off as well).
5. Start with `run_demo.bat` (or `python demo.py`). The final model, `models/v1` int8, is selected automatically.

Keys: **1/2/3** try dur/söyle/bekle, **0** silent waiting trial, **U** cancel, **F** mark a false accept, **Z** undo, **R** reset, **Q** quit. Results are written to `rehearsal_log.csv`. Details: [`demo/README.md`](demo/README.md), [`demo/SETUP.txt`](demo/SETUP.txt) and [`team_deliverables/D_Basak/D_Setup_Note.md`](team_deliverables/D_Basak/D_Setup_Note.md).

**Microphone name:** `"device": "Mikrofon Dizisi"` in `demo_config.json` matches Başak's laptop ("Mikrofon Dizisi" is how Turkish Windows names a microphone array). If no device has this name, the demo uses the system default, but `check_setup.py` reports it as `[ERROR]`. Enter part of your own microphone's name (`python mic_check.py --list`) or set `"device": null`.

**Test without a microphone:** `python demo.py --bundle models/v1 --int8 --wav calibration_dur_soyle_bekle.wav` (without `--bundle`, `--wav` switches to the English model).

## Model and results

Final model: `models/v1`, int8, seed 44, epoch 17. File size 47,536 bytes, weights 21,568 bytes (limit 100 kB).

| Model | dur | söyle | bekle | "other": false accepts |
|---|---:|---:|---:|---:|
| v0 float | 95.0% | 80.0% | 87.5% | 7.69% |
| v1 float | 95.0% | 92.5% | 100% | 9.41% |
| v1 int8 (final) | 95.0% | 97.5% | 100% | 9.25% |

Targets: recall of at least 80% for each command and at most 10% false accepts in the "other" class. These figures come from the 1,631-clip development validation set. 80 of its 96 command clips come from a single speaker, so they are not a guarantee for new speakers ([`VALIDATION_LIMITATIONS.md`](team_deliverables/B_Mert/docs/VALIDATION_LIMITATIONS.md)).

Live rehearsal (Başak, 31 October, one person, v1 int8): dur 5/5, söyle 7/7, **bekle 6/11** (target 8/10). Mean latency 23 ms, maximum 53 ms.

## Not included in the package

- `TKWS_B_GPU_Final_Private_Input.zip` (757 MB): it contains prepared corpus audio and must not be shared. The outputs of the GPU training are under `team_deliverables/B_Mert/results/gpu/`.
- Common Voice and ISSAI audio and the clips cut from them: not shared, as the licences require. They are regenerated with Team A's `kes.py`.
- Caner's 1,600 TTS clips: needed only for training; kept on the team Drive (TKWS DEMO › Caner › demo_tts).
- Not yet available when the package was assembled: the full two-person rehearsal results, the backup video, and the completion reports of A, B and D on the Drive (empty templates).

## Package verification (1 November 2026)

- All files that `check_setup.py` looks for are present in `demo/`. The SHA-256 values of the model files in `models/v0` and `models/v1` match `bundle.json`.
- The v1 int8 model loaded and returned `sessizlik` (silence) on silent input (Linux test environment, TensorFlow 2.20.0, Python 3.13). The microphone and the screen could not be tested in that environment; the live test has to be done on the Windows computer.
- Caner's calibration clip was run through the same stream as `demo.py --wav` (100 ms step, DC removal on, `demo_config.json` settings). v1 int8 recognised the 9 words of the clip in order as dur, söyle, bekle, dur, söyle, bekle, dur, söyle, bekle. The stream produced 11 triggers: the 2 extra triggers were the same word firing again when the 1 s cooldown ended (the clip leaves only 0.25 s between words). v0 float caught 7 of the 9 words on the same clip.
- This clip is TTS speech, and v1 was trained on clips of the same TTS voices. So this is not an accuracy measurement; it only checks that the package works end to end.
- The English reference model (`kws_ref_model.tflite`) loads and runs.
- The package contains no secret keys, no `.local/` folder and no `.env` file.

## Language and changes

In December 2026 the repository was translated into English:

- The folder `ekip_teslimleri/` ("team deliverables") was renamed `team_deliverables/`.
- The Turkish documents were replaced by English translations: the four task sheets, Team A's data card, Team C's TTS note and completion report and Team D's setup note (PDF to Markdown), Team A's `OKUBENI.md` (now `README.md`) and `demo/KURULUM_OKU.txt` (now `demo/SETUP.txt`). The original Turkish files remain in the history at commit [`e4d3d63`](https://github.com/berkegemenoguz/TKWS/tree/e4d3d6312605c7acd0cd4752aa6f4e1e86c981c5).
- The demo's on-screen text, console messages, help texts and comments were translated, and three demo files were renamed: `kontrol.py` is now `check_setup.py`, and the two installer scripts are `1_download_packages_online_pc.bat` and `2_install_offline_demo_pc.bat`. Program logic, models, thresholds and the format of `rehearsal_log.csv` are unchanged.
- Team A's data records and its two scripts (`kes.py`, `klip_listesi_olustur.py`) are kept byte-identical. Team B's pipeline runs `kes.py` only if its SHA-256 matches `team_deliverables/B_Mert/config/corpus_sources.json`, and Team B's handoff records store the SHA-256 of the clip list and the split registry. [`team_deliverables/A_Egemen/README.md`](team_deliverables/A_Egemen/README.md) documents these files in English.

The final study ([`final_study/`](final_study/README.md), added in December 2026) pins commit `e4d3d63` of this repository. At that commit the folder is still named `ekip_teslimleri/`; the code the study uses from it (`B_Mert/tkws_demo/`) is not changed by the translation.
