#!/usr/bin/env python3
"""s1_kes_paketle.py'deki hızlı yeniden örneklemenin kes.py'deki özgün hesapla aynı sonucu verdiğini sınar."""
import importlib.util
import math
import sys
import time
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[1]


def yukle(ad, yol):
    spec = importlib.util.spec_from_file_location(ad, yol)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def ozgun(x, fs_in, i0, i1):
    """kes.py'deki yeniden_ornekle (Hafta 6), değiştirilmeden."""
    HEDEF_FS = 16000
    oran = fs_in / HEDEF_FS
    fc = min(7500, 0.47 * min(fs_in, HEDEF_FS)) / fs_in
    yari = math.ceil(48 * max(1, oran))
    j = np.arange(-yari, yari + 1)
    out = np.zeros(i1 - i0, dtype=np.float64)
    for s in range(i0, i1, 2000):
        i = np.arange(s, min(s + 2000, i1))
        t = i * oran
        b = np.floor(t).astype(np.int64)
        u = j[None, :] - (t - b)[:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            sn = np.where(u == 0, 2 * fc, np.sin(2 * np.pi * fc * u) / (np.pi * u))
        w = 0.42 + 0.5 * np.cos(np.pi * u / yari) + 0.08 * np.cos(2 * np.pi * u / yari)
        h = np.where(np.abs(u) >= yari, 0.0, sn * w)
        idx = b[:, None] + j[None, :]
        gecerli = (idx >= 0) & (idx < len(x))
        out[s - i0:s - i0 + len(i)] = np.sum(np.where(gecerli, x[np.clip(idx, 0, len(x) - 1)], 0.0) * h, axis=1)
    return out.astype(np.float32)


def main():
    m = yukle("s1_kes_paketle", KOK / "s1_kes_paketle.py")
    rng = np.random.default_rng(0)
    en_buyuk = 0.0
    for fs in (48000, 44100, 32000, 22050, 24000):
        x = rng.normal(0, 0.2, int(fs * 2.3))
        for i0, i1 in [(0, 36800), (1234, 20000), (36000, 36800)]:
            t0 = time.time(); a = ozgun(x, fs, i0, i1); t1 = time.time(); b = m.yeniden_ornekle(x, fs, i0, i1); t2 = time.time()
            fark = float(np.max(np.abs(a - b)))
            en_buyuk = max(en_buyuk, fark)
            print(f"fs={fs} [{i0},{i1}) fark={fark:.2e}  özgün {t1 - t0:.2f}s  hızlı {t2 - t1:.3f}s")
    # DC süzgeci: lfilter ile özgün döngü
    x = rng.normal(0, 0.2, 48000)
    r = math.exp(-2 * math.pi * 20 / 48000)
    y = np.empty_like(x); px = py = 0.0
    for i, v in enumerate(x.tolist()):
        py = v - px + r * py; px = v; y[i] = py
    fark_dc = float(np.max(np.abs(y - m.dc_gider(x, 48000))))
    print(f"DC süzgeci fark={fark_dc:.2e}")
    ok = en_buyuk < 1e-6 and fark_dc < 1e-9
    print("TAMAM" if ok else "HATA")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
