# PC demo · A · Task sheet

> English translation of the original Turkish [`A_Gorev_Foyu.pdf`](https://github.com/berkegemenoguz/TKWS/blob/e4d3d6312605c7acd0cd4752aa6f4e1e86c981c5/ekip_teslimleri/A_Egemen/A_Gorev_Foyu.pdf) (kept at commit e4d3d63). Section references (V-A, Table VIII, K5, ...) point to the project proposal, the course Guidebook and the team's Change Log.

- **Period:** Monday 26 Oct 2026 – Friday 6 Nov 2026 · phase 1: 26 Oct–1 Nov, phase 2: 2–6 Nov · presentation: Thursday 12 Nov 2026
- **Part:** PC demo, a version running on a computer of the board demo in the proposal (Part 9, Task 3; Section XI)
- **Definition of done:** the demo runs live on the computer and met the acceptance criteria in rehearsal: dur, söyle and bekle each trigger at least 8 times in 10 attempts; at most 2 false accepts in 20 attempts of the idle list; latency from trigger to screen under 1 second; the demo starts offline with `python demo.py`. Everything was frozen on 6 Nov 2026.
- **Code and person:** A · Berk Egemen Oğuz (lead)
- **Total estimated effort:** 7 hours, upper limit (phase 1: 4, phase 2: 3) · capacity: 7–12 hours per week; the demo share comes on top of the research task
- **Report due:** Friday 6 Nov 2026, 23:59

The plan was approved on 26 Oct 2026. Dates are latest dates; a step that finishes early brings the next one forward. Delivery days: Wednesday 28 Oct (clip list), Monday 2 Nov short interim meeting (v0, TTS samples, extra clips), Wednesday 4 Nov (v1 and thresholds), Thursday 5 Nov (rehearsal), Friday 6 Nov (freeze). 6–12 Nov is exam week, with no work.

## Task 1 · Demo corpus data

### 1. Task, goal and effort

Extract the training and validation clips of the demo model from the two aligned corpora: the bare stems of dur, söyle and bekle, "other" and "silence". In phase 2, write the demo scenario and the explanation page. The work is the demo share of the clip cutting and split work of Part 2 (V-A, V-B); B's model is trained on these clips.

Estimated effort: 7 hours, upper limit (phase 1: 4 for the cutting script, list, listening and data card; phase 2: 3 for extra clips, scenario and explanation page).

### 2. Scope

To do in this period:

- Cut the bare-stem clips of dur, söyle and bekle from speakers in the training split; take the validation clips from validation speakers.
- "Other": negatives (G2: durma, söyleme, bekleme), non-command inflections (G3: durdu, söylüyor, bekliyor), neighbouring words (G4a: durum, durdur) and random words. "Silence": speech-free parts of the recordings.
- Drop alignments shorter than 0.10 seconds (K3). Check with a script that there are no held-out forms and no test speakers; listen to 20 clips of each class.
- By 28 Oct: clip list, cutting script and data card (together with the W5 report).
- Phase 2: if needed, extra "other" clips based on v0's confusions (3 Nov), the demo scenario (4 Nov, to D) and a one-page explanation page (6 Nov).

Not to do: corpus clips of held-out forms (they stay in the test pool), test speakers, putting Common Voice raw audio on Drive, live recording, TTS and model training.

Data rules: held-out forms do not enter training or validation; only the bare stem is used as a positive. The test sets are opened only once, in Week 11. Attempting to identify Common Voice speakers is forbidden.

### 3. Required information

- Because the held-out families are H1 and H2, the only positive command form left for training is the bare stem (Change Log K5; proposal V-A, Table VIII; Guidebook 8.4). Clean counts: dur 323, söyle 250 and bekle 121 tokens (CV and ISSAI, before the split); C's TTS samples supplement bekle.
- Groups and neighbouring pairs: V-B, Table V; Guidebook 4.3; K10 (dur / durum / durdur).
- The split is by speaker (V-A; Guidebook 2.5, 8.4). Alignment errors are frequent for short words (Table X; Guidebook 8.1). The 95th percentile of single-word G1 is at most 0.97 s, so a 1 s window is enough for the bare stem (K7).
- For the explanation page: proposal XI; Guidebook 7 and 17.

### 4. Data and access

| Source | Location | Licence / usage limit | Access step |
|---|---|---|---|
| Common Voice Scripted Speech 27.0 – Turkish | Mozilla Data Collective (MDC) | CC0; attempting to identify speakers and re-publishing the data are forbidden; raw audio is not put on Drive | On A's disk (`VERI/ham/cv`), downloaded in Week 4 |
| ISSAI Turkish Speech Corpus | Hugging Face data card | MIT on the data card, CC BY 4.0 on the website; CC BY 4.0 attribution until the licence text arrives (Change Log D2) | No account needed; audio is streamed (`issai_akis.py`) |
| MFA alignments and form counts | On A's disk (`VERI/hizalama`) · data › report · Alignment Note | Team internal | – |
| Split definitions and held-out families | W5 gate decisions · Change Log (D6, K5) | Team internal | – |

### 5. Expected outputs

| Output | Definition of done | Location |
|---|---|---|
| Clip list (clip ID, source file, start, end, label, split) | All five classes and both splits filled; no held-out forms or test speakers in the script check; with B on 28 Oct | TKWS DEMO › Egemen |
| Cutting script | Produces the clips from the list with one command; another member can run it with their own corpus download | Same place |
| Data card | Clips and speakers per class, result of listening to 20 clips each, sources and licences | Same place |
| Extra "other" clips (if needed) | From the words that v0 confuses; with B on 3 Nov | Same place |
| Demo scenario | Order: dur, söyle, bekle; traps (durma, durum, durdur, söylüyor, bekliyor); held-out (durun, durur musun); the instructor's own try last. With D on 4 Nov | Same place |
| Explanation page | One page: the chain (corpus, TTS, model, application), numbers, plan for moving to the board | Same place |

### 6. Joint work

No joint task in this period.

### 7. To share at the meetings

- 2 Nov interim meeting: clips and speakers per class, result of the listening and leakage checks.
- 5 Nov meeting: scenario and explanation page.
