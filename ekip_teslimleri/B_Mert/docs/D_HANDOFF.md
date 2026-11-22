# Current model handoff to D

B's model/training deliverables meet the assigned development-validation targets. Use the complete models/v1/ bundle with tkws_demo/ in int8 mode, selected seed 44 epoch 17. Int8 command recalls are95%/97.5%/100%, with 9.25% other-class false accepts and 21,568 weight bytes. The int8 decisions match the receipt for all 1,631 primary clips on Mert's Mac. Keep labels, config, thresholds_int8.json, calibration IDs, costs and hashes together.

```python
from tkws_demo.runtime import WindowClassifier
classifier = WindowClassifier('models/v1', quantized=True)
result = classifier.predict_window(pcm)
```

pcm is exactly 16,000 mono float32 samples normalized to[-1,1]. Initialize the classifier once and call it sequentially from a worker. D supplies audio capture, 16 kHz conversion, rolling one-second windows at about 100 ms steps, gain calibration, smoothing, threshold application through the shared runtime, cooldown, display and trigger-to-screen timing. Preinstall pinned dependencies and model files for offline startup. Do not mount Drive or require an MDC key for inference.

The shared LogMelFrontend stays at 40 bands, 25 ms periodic Hann, 10 ms hop, FFT 512, natural-log power, floor 1e-12 and 20–7600Hz. Do not switch to the proposed 7500 Hz value without the team's recorded frontend decision. Format-specific thresholds are loaded by WindowClassifier; negative winners are not promoted to commands. Retain the threshold proposals until the joint calibration is documented. Record any final live gain/threshold changes and repeat the shared live checks.

Float bundles remain for comparison; three near-threshold decisions can change on the Mac, although current CPU float validation still passes. Development validation is concentrated on one speaker and has narrow FA headroom. See docs/VALIDATION_LIMITATIONS.md. No live acceptance is claimed from these offline results.

Remaining joint work: integrate D's application; calibrate microphone gain/thresholds; verify at least 8/10 detections for each command and at most 2/20 idle false accepts; measure less-than-one-second trigger-to-screen delay; rehearse offline startup and prepare backup video. The recorded joint session is 4 November and freeze 6 November. Test sets remain closed; held-out live attempts are notes only and do not enter training or threshold tuning.
