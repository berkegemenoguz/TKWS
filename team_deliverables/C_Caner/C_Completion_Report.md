# PC demo · C · Completion report

> English translation of the original Turkish [`C_Tamamlama_Raporu.pdf`](https://github.com/berkegemenoguz/TKWS/blob/e4d3d6312605c7acd0cd4752aa6f4e1e86c981c5/ekip_teslimleri/C_Caner/C_Tamamlama_Raporu.pdf) (kept at commit e4d3d63).

- **Period:** PC demo · 26 Oct 2026 – 6 Nov 2026
- **Part:** PC demo (the computer version of Part 9, Task 3)
- **Code and person:** C · Caner Aşılıoğlu
- **Task:** Task 1 · Synthetic training examples with TTS
- **Estimated effort in the task sheet:** 7 hours, upper limit (phase 1: 5, phase 2: 2)
- **Due:** Friday 6 Nov 2026, 23:59

## 1. Work done

Two open Turkish TTS models whose licence and source could be verified (EMA-TTS and FreyaTTS-small, both Apache-2.0) were installed on the project computer and run on the GPU. For the command class, 200 clips each were generated of dur, söyle and bekle; for the other class, of durma, söyleme, bekleme, durum and durdur (1,600 clips in total; 16 kHz, mono, 16-bit PCM, 1 s, word in the middle). Every clip was listened to automatically with Whisper-small and accepted only if the heard text exactly matched the target word. In the listening check of the first version (v1), 27% of the clips were broken; the defects were traced to the pitch-shift variants, and v2 switched to a tape-speed variant (×0.95 / ×1.05) and a lengthening filter. The 48-clip stratified listening check of v2 found no broken or wrong clips (0/48). An 11.25 s calibration clip normalised to −23 LUFS was also prepared, and the TTS note was written.

## 2. Outputs

- [x] demo_tts folder (at least 200 clips per verb; under 5% broken or mispronounced clips; with B on 2 Nov) · Link: https://drive.google.com/drive/folders/1iS0OqeN18AcoPmy619bbVuJ24c2nMgt6
- [x] Generation script (regenerates with one command; checked that no held-out form is generated) · Link: https://drive.google.com/drive/folders/1c69LWBxGJf8TogdhAPEWuW1pg-qdLB2a
- [x] TTS note (tool, version, link and licence for each voice) · Link: https://docs.google.com/document/d/1ElnGlBuhDIlm9XKUox-QxrplH3N4ySDnKaAML3nnBB8/edit (English translation: [C_TTS_Note.md](C_TTS_Note.md))
- [x] Calibration clip (with D on 3 Nov) · Link: https://drive.google.com/file/d/1KO1X31pHtDTXWysKcN3aLc83_mI_FSeX/view (also in this repository as `demo/calibration_dur_soyle_bekle.wav`)

The Drive links point to the team's Drive and may require access.

## 3. Data and tools used

Sources not in the task sheet (all downloaded from Hugging Face / GitHub and installed in the project folder; versions and links are in the TTS note):

- EMA-TTS (huggingface.co/canberkkkkkk/ema-tts) · Apache-2.0 · single speaker.
- FreyaTTS-small (github.com/freyavoice/freya-tts, code 146d36c) · Apache-2.0 · the voice is selected with a seed; 146 different voices were used.
- AudioVAE2 decoder (huggingface.co/openbmb/VoxCPM2) · Apache-2.0 · the shared audio decoder of the two models.
- faster-whisper "small" · MIT · for automatic quality control only.
- The Piper "fahrettin" voice was not used, because its source could not be verified and it might be a real person's voice. No real voice was cloned.

The code was written with the help of the AI tool Claude Code (Anthropic). Held-out check: the generation script checks every text both before generation (the requested text) and after generation (the text Whisper heard) against the held-out list and pattern (H1/H2, K5), and a matching clip is dropped. In the final dataset all texts in `manifest.csv` consist only of the 8 target words; there are no held-out forms.

## 4. Findings

- Distribution per word (EMA / Freya): dur 100/100, söyle 100/100, bekle 182/18, durma 160/40, söyleme 151/49, bekleme 178/22, durum 164/36, durdur 150/50. Each base clip has one original and one tape-speed variant (801 base clips).
- On single words FreyaTTS often invents extra words (for example "Söylenin", "Bekle herhalde") and stretches vowels; its acceptance rate stayed around 9–15%. The missing part was therefore completed with EMA-TTS, so voice variety is low especially for bekle, bekleme and durma.
- Pitch shifting (phase vocoder) produces an echoing, robotic sound on Turkish single words (41% of these clips were broken in v1); a tape-speed change does not cause this problem.
- Listening check: v1 18/66 broken (27%, threshold exceeded), v2 0/48 broken (`yoklama_v2.csv`, the v2 listening check).
- In training, the train/val split should be made by `voice_seed` (voice); there is leakage if the original and the variant clip of the same voice fall into different splits.

## 5. Problems and blockers

- v1 failed the listening check (27% broken): the defects were traced to pitch shifting and solved in v2 with the tape-speed variant and the 1.25× lengthening filter.
- FreyaTTS's low acceptance rate slowed generation considerably: the target was reduced to 200 per verb, the optional words (durdu, söylüyor, bekliyor) were dropped, an upper limit was put on Freya attempts, and verified clips from earlier runs were reused.
- faster-whisper could not find the GPU library (cuBLAS): solved by adding PyTorch's library folder to the load path.

No help is needed from anyone.

## 6. Time spent

Estimate: 7 hours, upper limit (phase 1: 5, phase 2: 2) · actual: 6 hours

## 7. Open items and recommendation

- The optional words (durdu, söylüyor, bekliyor) were not generated for lack of time; the script can also generate them with the `--optional` flag.
- Deliveries: demo_tts folder and script to B on 2 Nov, calibration clip to D by 3 Nov, TTS note at the 5 Nov meeting.
- Recommendation: when moving to the board, synthetic clips should be mixed with real recordings, and the calibration clip should be used to set the board's microphone level. If another openly licensed Turkish TTS voice is found, it can be added for voice variety on the words where the Freya share is low.

## 8. Joint work

No joint task in this period.
