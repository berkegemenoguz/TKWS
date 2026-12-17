# PC demo · D · Task sheet

> English translation of the original Turkish [`D_Gorev_Foyu.pdf`](https://github.com/berkegemenoguz/TKWS/blob/e4d3d6312605c7acd0cd4752aa6f4e1e86c981c5/ekip_teslimleri/D_Basak/D_Gorev_Foyu.pdf) (kept at commit e4d3d63). The original marks information researched beyond the proposal, the Guidebook and the team documents in orange; that colour coding is not reproduced here.

- **Period:** Monday 26 Oct 2026 – Friday 6 Nov 2026 · phase 1: 26 Oct–1 Nov, phase 2: 2–6 Nov · presentation: Thursday 12 Nov 2026
- **Part:** PC demo, a version running on a computer of the board demo in the proposal (Part 9, Task 3; Section XI)
- **Definition of done:** the demo runs live on the computer and met the acceptance criteria in rehearsal: dur, söyle and bekle each trigger at least 8 times in 10 attempts; at most 2 false accepts in 20 attempts of the idle list; latency from trigger to screen under 1 second; the demo starts offline with `python demo.py`. Everything was frozen on 6 Nov 2026.
- **Code and person:** D · Başak Erdağ
- **Total estimated effort:** 13 hours, upper limit (phase 1: 8, phase 2: 5) · capacity: 7–12 hours per week; the demo share comes on top of the research task
- **Report due:** Friday 6 Nov 2026, 23:59

The plan was approved on 26 Oct 2026. Dates are latest dates; a step that finishes early brings the next one forward. Delivery days: Wednesday 28 Oct (clip list), Monday 2 Nov short interim meeting (v0, TTS samples, extra clips), Wednesday 4 Nov (v1 and thresholds), Thursday 5 Nov (rehearsal), Friday 6 Nov (freeze). 6–12 Nov is exam week, with no work. The total effort may exceed the capacity: if the demo is not largely finished by 2 Nov, the 2 Nov interim meeting will decide whether the Week 6 TC-ResNet and BC-ResNet work moves to after the exam week and whether this application becomes Başak's Week 6 task.

## Task 1 · Live demo application

### 1. Task, goal and effort

Write the Python application (`demo.py`) that listens to the microphone continuously and runs the model live, and make its input resemble the board's microphone. The work is the computer version of the triggering in Part 6 (V-F) and of the board demo in Part 9 (XI). In phase 1 it is built with the English MLPerf Tiny model and does not wait for the Turkish model.

Estimated effort: 13 hours, upper limit (phase 1: 8 for the microphone stream, board profile, window and triggering, display and the test with the English model; phase 2: 5 for v0 and v1, calibration, rehearsal, backup video and the setup note).

### 2. Scope

To do in this period:

- Input: 16 kHz, mono, 16-bit; fixed gain; the operating system's automatic gain, noise suppression and echo cancellation turned off. A laptop microphone or a phone connected to the computer.
- Stream: 1 s sliding window, about 100 ms step, score smoothing over a few windows, threshold, a short cooldown after a trigger. The front end and the model should be swappable (English MFCC, Turkish log-mel).
- Display: detected verb, confidence bar, false-accept counter (the presenter marks false accepts with a key), recent errors. Measure the latency from trigger to screen.
- 2 Nov: the application runs with the English model; v0 is plugged in at the interim meeting. 4 Nov: v1 is plugged in with Mert, and the thresholds and level are tuned.
- By 5 Nov: a full rehearsal with at least two team members and a backup video; setup note. 6 Nov: freeze.

Not to do: audio recording (the application does not store audio, proposal VIII; only C's TTS clip played from a loudspeaker is recorded, for calibration); model training and deployment to the board.

Data rules: held-out forms do not enter training or validation; held-out attempts in the rehearsal are only noted. The test sets are opened only once, in Week 11. The backup video is recorded only with team members and is not used in training or evaluation.

### 3. Required information

- The acceptance criteria are in the definition of done above; held-out results are only noted.
- Window, smoothing, threshold, early and late triggering: proposal V-F, Figure 2; Guidebook 3.5, 10.3, 12.1, 12.2. Because the negation is at the end of the word, early triggering cannot separate dur from durma. The 95th percentile of single-word G1 is at most 0.97 s (Change Log K7).
- Board microphone MSM261D3526H1CPM, digital PDM (Change Log D9); sensitivity −26 dBFS (at 94 dB SPL), SNR 64 dB(A). Without the board: speech of about 60 dB SPL at 1 metre is about −60 dBFS on the board (if the board applies no extra gain).
- Calibration: C's clip is played from a loudspeaker, the board and the computer record at the same time, and the computer gain is matched to the board's level. To record on the board, the `mic_serial_plotter` example of the Seeed_Arduino_Mic library (added to the Arduino IDE as a .ZIP) streams raw audio to the serial port; the `mic_Saved_OnSDcard` example needs an SD card.
- English model (Mert's Week 4 report): int8, 53,936 bytes; input 49 × 10 MFCC (30 ms window, 20 ms step, 40 mel); 12 classes; accuracy 91.66%.

### 4. Data and access

| Source | Location | Licence / usage limit | Access step |
|---|---|---|---|
| English reference model and MFCC code | `kws_ref_model.tflite` · reference (`get_dataset.py`), in TKWS_Hafta04_B_E0 (Week 4) | Apache-2.0 (MLCommons Tiny) | Download from Drive |
| Turkish front end, v0 and v1 (B) | TKWS DEMO › Mert | Team internal | v0 on 2 Nov, v1 on 4 Nov |
| Demo scenario (A), calibration clip (C) | TKWS DEMO › Egemen · TKWS DEMO › Caner | Team internal | Scenario on 4 Nov, clip on 3 Nov |
| Python packages: sounddevice (microphone stream), ai-edge-litert (TFLite runtime) | sounddevice 0.5.6 · ai-edge-litert 2.3.0 (PyPI) | MIT · Apache-2.0 | `pip install sounddevice ai-edge-litert`; ai-edge-litert has packages for macOS arm64, Linux and Windows x86-64 |
| Microphone data sheet, board PDM guide | MSM261D3526H1CPM · Seeed wiki | – | Public page |
| Using a phone as a microphone | iPhone and Mac: Continuity Camera, System Settings › Sound › Input › iPhone. Android and Windows: WO Mic (wo-mic.sourceforge.io) | Apple feature; WO Mic is free | Continuity: macOS 13 and iOS 16 or later, same Apple ID. WO Mic: installed on the phone and on Windows; USB, Wi-Fi or Bluetooth |
| Operating system sound settings | Windows 11: Settings › System › Sound › input device › Audio enhancements: Off. macOS: if Mic Mode appears in the menu bar, Standard (Voice Isolation off) | – | – |
| Board (XIAO nRF52840 Sense) | A places the order (Week 4 report) | – | From A if the board has arrived; otherwise the calibration is done by calculation |

### 5. Expected outputs

| Output | Definition of done | Location |
|---|---|---|
| demo.py, phase 1 | Runs live with the English model; board profile on; latency under 1 second; 2 Nov | TKWS DEMO › Başak |
| Application with the Turkish models | v0 plugged in on 2 Nov, v1 int8 on 4 Nov; thresholds and level tuned | Same place |
| Rehearsal results and backup video | By 5 Nov at the latest; acceptance criteria table with at least two members, held-out attempts noted separately; no audio recorded; the video is shown if the live demo fails | Same place |
| Setup note | Starts offline on a clean computer within 15 minutes; updates off; microphone settings written down | Same place |
| Frozen package | 6 Nov: application, model, setup note and video on Drive | Same place |

### 6. Joint work

Partner: B · Mert Kiyar, in phase 2 only. Başak is responsible for the application, level calibration, rehearsal, backup video and setup note; Mert for v1, int8 and the threshold proposal. Başak does the integration. The single pairing moment is Wednesday 4 Nov: v1 is run in the application, and the thresholds and level are tuned together.

### 7. To share at the meetings

- 2 Nov interim meeting: the application running with the English model, latency, microphone profile; the first live test of v0.
- 5 Nov meeting: rehearsal results, held-out attempts (noted only), the demo computer and the setup note.
