"""Mikrofonsuz test: wav dosyalarini 100 ms adimlarla Detector'a akit.
  python wav_test.py --model kws_ref_model.tflite --commands Stop,Go,Yes ornek1.wav ornek2.wav
Dosya adinin basi beklenen komutu gostersin (ornek: stop_01.wav -> Stop); bu sayede dogru/yanlis sayilir.
wav: 16 kHz, mono olmali (degilse otomatik cevrilir).
"""
import argparse, os
import numpy as np, soundfile as sf
from scipy.signal import resample_poly
from backends import add_backend_args, load_backend
SR = 16000
from engine import Detector, STEP

ap = argparse.ArgumentParser()
add_backend_args(ap)
ap.add_argument("--commands")
ap.add_argument("--threshold", type=float, default=None)
ap.add_argument("--gate", type=float, default=-65.0)
ap.add_argument("files", nargs="+")
a = ap.parse_args()
clf, default_cmds = load_backend(a)
cmds = (a.commands or default_cmds).split(",")
ok = 0
for f in a.files:
    x, sr = sf.read(f, dtype="float32")
    if x.ndim > 1: x = x.mean(axis=1)
    if sr != SR: x = resample_poly(x, SR, sr).astype(np.float32)
    x = np.concatenate([np.zeros(SR, np.float32), x, np.zeros(SR, np.float32)])  # 1 sn sessizlik cevre
    det = Detector(clf, cmds, a.threshold, a.gate)
    trigs = []
    for i in range(0, len(x) - STEP + 1, STEP):
        det.push(x[i:i + STEP])
        _, p, t, _, _ = det.step(now=i / SR)
        if t: trigs.append((t, round(p, 2), round(i / SR, 1)))
    want = os.path.basename(f).split("_")[0].split(".")[0].lower()
    got = [t[0].lower() for t in trigs]
    good = (got == [want]) if want in [c.lower() for c in cmds] else (got == [])
    ok += good
    print(f"{'OK ' if good else 'HATA'} {os.path.basename(f):25s} beklenen={want:8s} tetik={trigs}")
print(f"\n{ok}/{len(a.files)} dogru")
