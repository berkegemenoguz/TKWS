# PC demo · Setup note

> English translation of the original Turkish [`D_Kurulum_Notu.pdf`](https://github.com/berkegemenoguz/TKWS/blob/e4d3d6312605c7acd0cd4752aa6f4e1e86c981c5/ekip_teslimleri/D_Basak/D_Kurulum_Notu.pdf) (kept at commit e4d3d63). File names were updated to the renamed demo files (`check_setup.py`, `1_download_packages_online_pc.bat`, `2_install_offline_demo_pc.bat`); the content is otherwise unchanged.

30 Oct 2026 · Başak (D)

## Purpose and requirements

The demo listens to the computer's microphone continuously, detects the command (dur, söyle, bekle) and shows it on screen. It does not record audio and needs no internet.

- Computer: Windows laptop (tested on Başak's computer) with a microphone and at least 4 GB of free disk space.
- Python: 3.12. Python 3.14 will not work; TensorFlow does not support it.
- Packages: tensorflow 2.20.0, keras 3.15.1, numpy 2.2.6, scipy, soundfile, sounddevice, ai-edge-litert 2.3.0.
- Model: in phase 1 the English reference model (Stop, Go, Yes). The Turkish model (dur, söyle, bekle) comes from Mert's v0 and v1 package.

## Installation (about 15 minutes)

The installation needs the internet once (TensorFlow is about 350 MB). After installation the demo runs offline.

1. Copy the demo folder to the computer (example: `C:\Projects3\week6`). It must contain `demo.py`, `engine.py`, `backends.py`, `kws_en.py` and `kws_ref_model.tflite`; for the Turkish model, also the `tkws_demo/` and `models/` folders.
2. Check that Python 3.12 is installed: `py -0`. If 3.12 is not in the list, install it from python.org.
3. Create an environment in the folder: `py -3.12 -m venv .venv312`
4. Activate the environment: `.\.venv312\Scripts\Activate.ps1`. If you get the error "running scripts is disabled", run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.
5. Install the packages: `python -m pip install tensorflow==2.20.0 keras==3.15.1 numpy==2.2.6 scipy soundfile sounddevice ai-edge-litert==2.3.0`
6. Check: `python --version` should print 3.12.x.

Open item: if the demo computer has no internet during installation, the packages must be downloaded in advance. This path has not been tested yet.

Offline installation: `1_download_packages_online_pc.bat`, which comes with the package, runs once on a computer with internet access and creates the `wheelhouse` folder. On the demo computer, `2_install_offline_demo_pc.bat` sets up the environment from this folder and uses `check_setup.py` to check the packages, the model files and the microphone. The demo starts with `run_demo.bat`. The 15-minute timing test on a clean computer has not been done yet.

## Microphone settings

The demo is set up to match the profile of the board microphone: 16 kHz, mono, 16-bit, fixed gain, automatic sound corrections off.

1. Settings › System › Sound › Input › Mikrofon Dizisi (Microphone Array) › Properties: Audio enhancements must be off. If there is an Intel Smart Sound or Realtek panel, turn off noise suppression and echo cancellation there too.
2. Find the device index: `python mic_check.py --list`. The indices change when a Bluetooth headset is connected or removed, so check again before each presentation. Do not use a Bluetooth headset microphone.
3. Test: `python mic_check.py --device N` (N is the device index). Approximate values on Başak's computer: −95 dBFS in silence, −35 to −45 dBFS for normal speech from 30–50 cm.
4. Before the presentation, pause Windows updates and turn off notifications.

Calibration (clip played from a phone at about 1 m): speech −40.6 dBFS, peak −19.1 dBFS, background −56.8 dBFS, SNR 16.2 dB. The gain was left at 0 dB.

Open item: when the board arrives, the same clip will also be recorded with the board and the computer level compared. The microphone reading −95 dBFS in silence may indicate that noise suppression is still on; this is not verified.

## Running

With the environment active (the `(.venv312)` prefix is visible), run one of the following in the folder. Replace N with the microphone device index.

| Model | Command |
|---|---|
| English reference (phase 1) | `python demo.py --model kws_ref_model.tflite --device N --commands Stop,Go,Yes` |
| Turkish v0 (float) | `python demo.py --bundle models/v0 --device N` |
| Turkish v1 (int8) | `python demo.py --bundle models/v1 --int8 --device N` |
| Test without a microphone | `python demo.py --model kws_ref_model.tflite --wav example.wav` |

Options: `--threshold` (one threshold for all classes; if omitted, the Turkish model's own thresholds, or 0.8 for the English model), `--gate` (treat levels below this as silence, default −65 dBFS), `--gain-db` (fixed gain from calibration), `--log` (log file).

Open item: the commands have not yet been tested with the real Turkish model (v0: 2 Nov).

`python demo.py` without arguments also works: the model and the microphone name are read from `demo_config.json`. If a `models/v1` or `models/v0` folder exists, the newest one is selected automatically; otherwise `kws_ref_model.tflite`. The microphone is found by name instead of index (default: "Mikrofon Dizisi"); if it is not found, the system default is used.

## Screen and keys

- Large text: the detected command. It stays for 1.5 seconds, with the confidence and the latency (ms) below it.
- Confidence bar: the most likely class at the moment. The orange line shows the threshold.
- Level bar: the microphone level (dBFS). The orange line is the silence gate; if the bar is to the left of it, the model is not run at all.
- Counters: triggers per command, the number of false accepts, and the last, mean and maximum latency. The latency turns red if it exceeds 1 second.
- Recent errors: the list of marked false accepts.
- Rehearsal (acceptance test): 1, 2, 3 = I will say the first, second or third command (4 seconds); 0 = 6 seconds of silent waiting; U = cancel the last trial. The program scores the result itself (correct, missed, wrong word, clean, false accept) and writes the summary to the log on exit.

| Key | What it does |
|---|---|
| F | Marks the last trigger as a false accept |
| Z | Undoes the last mark |
| R | Resets the counters |
| Q or Esc | Quits |

The latency is the time from the arrival of the audio block that caused the trigger to the moment the green text is drawn on screen. It is not measured from the end of the word.

The application does not store audio. Only the time, the event (trigger, false accept), the label, the confidence and the latency are written to `rehearsal_log.csv`. The rehearsal table is filled from this file. (The log keeps its original Turkish column names and event codes; see [GLOSSARY.md](../../GLOSSARY.md#demo-log-demorehearsal_logcsv).)

## Rehearsal results (31 Oct, one person, v1 int8)

| Criterion | Target | Result |
|---|---|---|
| dur | at least 8/10 | 5/5 |
| söyle | at least 8/10 | 7/7 |
| bekle | at least 8/10 | 6/11 (4 times detected as dur, 1 below threshold, 1 correct but late) |
| Silent waiting | at most 2/20 false accepts | the official 20 trials are not done yet; 0 false accepts in free speech |
| Latency | under 1 second | mean 23 ms, maximum 53 ms |

The bekle target is not met yet. These results were obtained with one person, one microphone and in a favourable environment; they will be repeated with at least two people.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `No space left on device`, followed by a `pywrap_tensorflow` error | The disk is full and TensorFlow was only half installed | Free space (at least 4 GB) and create an environment with a new name: `py -3.12 -m venv .venv312` |
| TensorFlow cannot be installed, version not found | Python 3.14 is being used | Create the environment with `py -3.12`; `python --version` should print 3.12 |
| The old environment cannot be deleted (access denied) | python.exe is open in another window | Do not try to delete it; create an environment with a new name |
| `Could not open 'kws_ref_model.tflite'` | The model file is missing from the folder or empty | Check with `dir kws_ref_model.tflite`; the file should be about 54 KB |
| `Illegal combination of I/O devices` (calibrate.py) | Input and output come from different audio systems | Choose both of the same type (example: both MME) |
| Microphone always at −95 dBFS, commands not recognised | Audio enhancements on, microphone access off, or input volume low | Settings › Privacy › Microphone permissions, raise the input volume, turn the enhancements off |
| The microphone index changed | A Bluetooth device was connected or removed | Check again with `python mic_check.py --list` |
| The Activate.ps1 script does not run | PowerShell permission setting | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |

## Frozen package and open items

To be put in the TKWS DEMO › Başak folder on Drive on 6 Nov 2026:

- Application: `demo.py`, `engine.py`, `backends.py`, `kws_en.py`, `mic_check.py`, `calibrate.py`, `wav_test.py`
- Models: `kws_ref_model.tflite`, Mert's `tkws_demo/` and `models/v1/` folders (complete)
- This setup note and the backup video
- Rehearsal results (`rehearsal_log.csv` and the acceptance criteria table)

No audio is recorded or put in the package. The video is recorded only by team members; it is not used in training or evaluation.

Items to close before the freeze:

- When the board arrives, match the board and computer levels with the same calibration clip
- Test the commands with the real Turkish v0 and v1 models; tune the thresholds on 4 Nov
- Test `python demo.py` without arguments on the demo computer (microphone name in `demo_config.json`)
- Re-tune the silence gate (−65 dBFS) to the calibrated level
- DC removal (20 Hz, as in the training chain) exists in the application and is on automatically for the Turkish model; verify with Mert on 4 Nov
- Test the setup note on a clean computer: offline start within 15 minutes
- Test the path of downloading the packages in advance on the demo computer (offline installation)
