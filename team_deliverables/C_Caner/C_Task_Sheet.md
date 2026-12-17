# PC demo · C · Task sheet

> English translation of the original Turkish [`C_Gorev_Foyu.pdf`](https://github.com/berkegemenoguz/TKWS/blob/e4d3d6312605c7acd0cd4752aa6f4e1e86c981c5/ekip_teslimleri/C_Caner/C_Gorev_Foyu.pdf) (kept at commit e4d3d63). The original marks information researched beyond the proposal, the Guidebook and the team documents in orange; that colour coding is not reproduced here.

- **Period:** Monday 26 Oct 2026 – Friday 6 Nov 2026 · phase 1: 26 Oct–1 Nov, phase 2: 2–6 Nov · presentation: Thursday 12 Nov 2026
- **Part:** PC demo, a version running on a computer of the board demo in the proposal (Part 9, Task 3; Section XI)
- **Definition of done:** the demo runs live on the computer and met the acceptance criteria in rehearsal: dur, söyle and bekle each trigger at least 8 times in 10 attempts; at most 2 false accepts in 20 attempts of the idle list; latency from trigger to screen under 1 second; the demo starts offline with `python demo.py`. Everything was frozen on 6 Nov 2026.
- **Code and person:** C · Caner Aşılıoğlu
- **Total estimated effort:** 7 hours, upper limit (phase 1: 5, phase 2: 2) · capacity: 7–12 hours per week; the demo share comes on top of the research task
- **Report due:** Friday 6 Nov 2026, 23:59

The plan was approved on 26 Oct 2026. Dates are latest dates; a step that finishes early brings the next one forward. Delivery days: Wednesday 28 Oct (clip list), Monday 2 Nov short interim meeting (v0, TTS samples, extra clips), Wednesday 4 Nov (v1 and thresholds), Thursday 5 Nov (rehearsal), Friday 6 Nov (freeze). 6–12 Nov is exam week, with no work.

## Task 1 · Synthetic training examples with TTS

### 1. Task, goal and effort

Generate the bare stems of dur, söyle and bekle and the words of the "other" class with a text-to-speech (TTS) tool whose terms of use allow model training. The clips enter the training of the v1 model and strengthen bekle, which is rare in the corpus. The work is the demo share of the synthetic command forms of Part 3 (V-B, Table IV).

Estimated effort: 7 hours, upper limit (phase 1: 5 for choosing the tool and licences, generation and the listening check; phase 2: 2 for the TTS note and the calibration clip).

### 2. Scope

To do in this period:

- Choose the tool and the voices and record the licence of each voice. Use Apache-2.0 or CC0 voices first; if you add a voice with a non-commercial (NC) licence, state it separately in the TTS note.
- Generate dur, söyle and bekle; for "other", durma, söyleme, bekleme, durum and durdur; if time allows, durdu, söylüyor and bekliyor. Vary them with several voices, speeds and pitch changes.
- Format: 16 kHz, mono, 16-bit PCM WAV; word in the middle, trimmed or padded to 1 second.
- At least 200 clips per verb; listening check. The demo_tts folder and the generation script by 1 Nov (to B at the 2 Nov interim meeting).
- Phase 2: TTS note (list of voices and licences); a reference clip for level calibration to D by 3 Nov.

Not to do: held-out forms (durun, durunuz, dursana, duruver, durur musun, durabilir misin and their counterparts for söyle and bekle); imitating a real person's voice (voice cloning); model training.

Data rules: held-out forms do not enter training or validation and are never generated with TTS. TTS clips are used only in training; they do not enter validation or test. Synthetic speech is never presented as human speech.

### 3. Required information

- TTS is for training only and does not generate held-out forms; voices are taken from tools whose terms of use allow model training (proposal V-A, Tables IV and VIII; Guidebook 16).
- Held-out families: H1 -(y)In; H2 -(y)InIz, -sAnA, -(y)Iver, aorist + mI, -(y)AbIlIr + mI (Change Log K5). The only positive command form to generate is therefore the bare stem.
- "Other" groups: G2 negative, G3 non-command, G4a neighbouring word (V-B, Table V; Guidebook 3.7, 4.3).
- The 95th percentile of single-word G1 is at most 0.97 s (K7); a clip that does not fit in 1 second is dropped.

### 4. Data and access

| Source | Location | Licence / usage limit | Access step |
|---|---|---|---|
| Piper, tr_TR-fahrettin-medium | rhasspy/piper-voices › fahrettin/medium | Dataset CC0 (model card); 22.05 kHz, downsampled to 16 kHz | `pip install piper-tts`; engine piper1-gpl (GPL-3.0); runs on CPU |
| Piper, tr_TR-dfki-medium | Same repository › dfki/medium | CC BY-NC-SA 4.0, non-commercial | Same installation |
| EMA-TTS | canberkkkkkk/ema-tts | Apache-2.0; single voice; 48 kHz | Clone the repository, `pip install -r requirements.txt`; needs CUDA (NVIDIA GPU) |
| FreyaTTS-small | freyavoice/freya-tts · GitHub freyavoiceai/FreyaTTS | Apache-2.0; single voice; 48 kHz | GitHub repository and requirements; needs CUDA |
| MMS-TTS Turkish | facebook/mms-tts-tur | CC BY-NC 4.0, non-commercial | With Hugging Face transformers |
| XTTS-v2 | coqui/XTTS-v2 | Coqui Public Model License 1.0.0: non-commercial; training models for commercial purposes with its outputs is out of scope | The voice cloning feature is not used in this task |

### 5. Expected outputs

| Output | Definition of done | Location |
|---|---|---|
| demo_tts folder | At least 200 bare-stem clips per verb and the "other" words; 16 kHz, mono, 16-bit, 1 s; under 5% broken or mispronounced clips in the check; with B on 2 Nov | TKWS DEMO › Caner |
| Generation script | Regenerates the folder with one command; voice, speed and pitch settings recorded; a script check confirms that no held-out form was generated | Same place |
| TTS note | Tool, version, link and licence for each voice; clip counts; result of the check | Same place |
| Calibration clip | A single WAV of about 10 seconds containing the three verbs, level-normalised; with D on 3 Nov | Same place |

### 6. Joint work

No joint task in this period.

### 7. To share at the meetings

- 2 Nov interim meeting: the chosen tool and voices, their licences, clip counts, result of the check.
- 5 Nov meeting: TTS note.
