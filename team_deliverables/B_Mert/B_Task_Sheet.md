# PC demo · B · Task sheet

> English translation of the original Turkish [`B_Gorev_Foyu.pdf`](https://github.com/berkegemenoguz/TKWS/blob/e4d3d6312605c7acd0cd4752aa6f4e1e86c981c5/ekip_teslimleri/B_Mert/B_Gorev_Foyu.pdf) (kept at commit e4d3d63). The original marks information researched beyond the proposal, the Guidebook and the team documents in orange; that colour coding is not reproduced here.

- **Period:** Monday 26 Oct 2026 – Friday 6 Nov 2026 · phase 1: 26 Oct–1 Nov, phase 2: 2–6 Nov · presentation: Thursday 12 Nov 2026
- **Part:** PC demo, a version running on a computer of the board demo in the proposal (Part 9, Task 3; Section XI)
- **Definition of done:** the demo runs live on the computer and met the acceptance criteria in rehearsal: dur, söyle and bekle each trigger at least 8 times in 10 attempts; at most 2 false accepts in 20 attempts of the idle list; latency from trigger to screen under 1 second; the demo starts offline with `python demo.py`. Everything was frozen on 6 Nov 2026.
- **Code and person:** B · Mert Kiyar
- **Total estimated effort:** 8 hours, upper limit (phase 1: 4, phase 2: 4) · capacity: 7–12 hours per week; the demo share comes on top of the research task
- **Report due:** Friday 6 Nov 2026, 23:59

The plan was approved on 26 Oct 2026. Dates are latest dates; a step that finishes early brings the next one forward. Delivery days: Wednesday 28 Oct (clip list), Monday 2 Nov short interim meeting (v0, TTS samples, extra clips), Wednesday 4 Nov (v1 and thresholds), Thursday 5 Nov (rehearsal), Friday 6 Nov (freeze). 6–12 Nov is exam week, with no work.

## Task 1 · Demo model

### 1. Task, goal and effort

Train a small five-class DS-CNN for the demo (dur, söyle, bekle, "other", "silence"), convert it to int8 and propose per-class thresholds. The work is the demo share of the DS-CNN training (V-C, E1) and int8 conversion (V-F, E4) of Part 3, and it continues the MLPerf Tiny work of Week 4. The model fits the board budget, so it can be moved to the board later.

Estimated effort: 8 hours, upper limit (phase 1: 4 for the front end, training script and v0; phase 2: 4 for v1, int8, thresholds and the 4 Nov pairing).

### 2. Scope

To do in this period:

- Front end: the log-mel locked in W5; if it is not locked, the planning values of Table VIII (40 bands, 25 ms window, 10 ms step); 16 kHz, 1 s input. The front end should be a single module that the application also uses.
- Prepare the front end and the training script without waiting for the clip list (the list comes from A on 28 Oct).
- Data augmentation: SpecAugment, noise mixing, random gain close to the board microphone level.
- v0: corpus clips only, by 1 Nov; to D on 2 Nov together with the front end.
- v1: corpus, TTS (from C on 2 Nov), noise and, if needed, A's extra clips; by 3 Nov; int8 with post-training quantization.

Not to do: TC-ResNet, BC-ResNet and quantization-aware training (QAT); deployment to the board; the test set and test speakers.

Data rules: held-out forms do not enter training or validation; only the bare stem is used as a positive. The test sets are opened only once, in Week 11. TTS clips are used only in training and do not enter validation.

### 3. Required information

- The front end is the same in training and on the board (proposal V, Figure 1; Table VIII; Guidebook 2.3, 7). DS-CNN, parameter and MAC report, int8: V-C, V-F; Guidebook 9.2, 9.3, 12.3.
- Budget: at most 100 kB of int8 weights; the peak-RAM limit is locked after E0 (Table VIII; Change Log K8). Week 4 reference: model 53,936 bytes, arena 131,072 bytes.
- The "other" class consists of G2, G3 and G4a examples (V-B, Table V; Guidebook 4.3); the negation is at the end of the word (V-F, Figure 2; Guidebook 12.2).
- A model trained on clips cut from sentences stays weak on real commands: 78.6% versus 85.2% on MSWC (V-A, Table X; Guidebook 8.3). Model selection uses validation speakers only (Guidebook 2.5).

### 4. Data and access

| Source | Location | Licence / usage limit | Access step |
|---|---|---|---|
| Demo clip list and cutting script (A) | TKWS DEMO › Egemen | Team internal | From A on 28 Oct |
| Common Voice Scripted Speech 27.0 – Turkish | Mozilla Data Collective (MDC) | CC0; attempting to identify speakers and re-publishing the data are forbidden; raw audio is not put on Drive | With your own MDC account: create an account, verify the e-mail address, accept the terms, get an API key under Profile › Credentials (`MDC_API_KEY`); Alignment Note, Section 2 |
| ISSAI Turkish Speech Corpus | Hugging Face data card | MIT on the data card, CC BY 4.0 on the website; CC BY 4.0 attribution until the licence text arrives (Change Log D2) | No account needed; the cutting script streams the archive |
| TTS clips (C) | TKWS DEMO › Caner › demo_tts | Training only; licences in C's TTS note | From C on 2 Nov |
| Background noise | Speech Commands v0.02: google/speech_commands, the "_silence_" class of the training split (`_background_noise_`) | CC BY 4.0; attribution required | No account needed |
| MLPerf Tiny KWS reference code | Mert Kiyar › TKWS_Hafta04_B_E0 (Week 4) | Apache-2.0 | – |
| TensorFlow 2.20, TFLite converter | `pip install tensorflow` | Apache-2.0 | – |

### 5. Expected outputs

| Output | Definition of done | Location |
|---|---|---|
| Front-end module and training script | The same front end runs in training and in the application; with D on 2 Nov | TKWS DEMO › Mert |
| v0 model (float TFLite) | Trained on corpus clips only, validation result written; with D on 2 Nov | Same place |
| v1 model (float and int8 TFLite) | Trained with TTS and noise; int8 weights at most 100 kB; float vs int8 difference written | Same place |
| Threshold proposal | Per class, on validation speakers; tuned in the application on 4 Nov | Same place |
| Validation report | Bare-stem recall at least 80%, at most 10% false accepts in "other"; confusion matrix; parameter and MAC counts | Same place |

### 6. Joint work

Partner: D · Başak Erdağ, in phase 2 only. Mert is responsible for v1, int8 and the threshold proposal; Başak for the application, level calibration, rehearsal and backup video. Başak does the integration. The single pairing moment is Wednesday 4 Nov: v1 is run in the application, and the thresholds and level are tuned together.

### 7. To share at the meetings

- 2 Nov interim meeting: v0 validation results and confusions; whether extra "other" clips are needed.
- 5 Nov meeting: v1 results, float vs int8 difference, model size.
