# demo: offline PC demonstration application (Checkpoint 1)

Built, calibrated and rehearsed by Başak Erdağ. The application runs the Checkpoint 1 DS-CNN model (`models/v1`, full-int8 TFLite) for three commands, *dur*, *söyle* and *bekle*, on microphone or WAV input, and shows each detection with its confidence and latency (paper, Figure 8c). The eight-verb checkpoints of the final study are not integrated into it; run them with [`../final_study/inference/tkws_infer.py`](../final_study/README.md#1-quick-start-run-the-selected-checkpoint-cpu-about-1-minute).

Two files of each model folder list Common Voice clip names: `models/v0|v1/validation_predictions.csv` (Checkpoint 1 validation predictions) and `models/v0|v1/calibration.json` (the int8 calibration clip list). The application does not read them.

## Windows (as rehearsed; Python 3.12, 64-bit)

1. On a PC with internet: run `1_download_packages_online_pc.bat`; it downloads the packages into `wheelhouse/`.
2. Copy the whole folder to the demo PC and run `2_install_offline_demo_pc.bat`; it builds `.venv312` offline and runs `check_setup.py`.
3. `run_demo.bat` starts the microphone demo with the newest model, `models/v1` int8. `run_demo.bat --bundle models/v1 --int8 --wav calibration_dur_soyle_bekle.wav` plays the calibration clip through the same pipeline instead of the microphone. Keep `--bundle`: with `--wav` alone the application switches to the English reference model (`kws_ref_model.tflite`).

Microphone: turn off Windows audio enhancements, noise suppression and echo cancellation ([`SETUP.txt`](SETUP.txt)). `python mic_check.py --list` lists the input devices; `--device "<name or number>"` picks one.

Keys: F = mark a false accept, Z = undo the last mark, R = reset the counters, Q or Esc = quit. Rehearsal (acceptance test): 1/2/3 = "I will now say command 1/2/3" (4 s), 0 = silent-wait trial (6 s), U = cancel the last trial. Events (time, event, label, confidence, latency) are appended to `rehearsal_log.csv`; no audio is stored. The log keeps its Turkish column names and event codes, which [`../GLOSSARY.md`](../GLOSSARY.md#demo-log-demorehearsal_logcsv) translates.

## Other systems (not rehearsed)

The same Python files run wherever TensorFlow 2.20, `ai-edge-litert`, `tkinter` and PortAudio (for `sounddevice`) are available: `pip install -r requirements_demo.txt`, then `python demo.py --bundle models/v1 --int8 --wav calibration_dur_soyle_bekle.wav`.
