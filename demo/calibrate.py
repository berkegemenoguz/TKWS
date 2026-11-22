"""Seviye kalibrasyonu (Caner'in kalibrasyon klibiyle).

1) Canli: klibi hoparlorden cal, ayni anda mikrofondan kaydet, seviyeyi olc:
     python calibrate.py --ref calibration_dur_soyle_bekle.wav --device 1 --out-device 5
   (cihaz numaralari: python mic_check.py --list)
2) Hazir kayit: baska bir cihazda (kart, telefon) kaydedilmis wav'i olc:
     python calibrate.py --ref calibration_dur_soyle_bekle.wav --rec pc.wav
     python calibrate.py --ref calibration_dur_soyle_bekle.wav --rec pc.wav --card kart.wav
   --card verilirse bilgisayar seviyesi kartin seviyesine esitlenir (foyun yontemi).
   --card yoksa hedef seviyeye (--target, varsayilan -60 dBFS) esitlenir.

Cikti: onerilen kazanc farki (dB). Kaydedilen ses diske yalnizca --save ile yazilir.
"""
import argparse
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 16000
FR = int(0.02 * SR)       # 20 ms cerceve


def load(path):
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1: x = x.mean(axis=1)
    if sr != SR: x = resample_poly(x, SR, sr).astype(np.float32)
    return x


def env_db(x):
    n = len(x) // FR
    return 20 * np.log10(np.sqrt((x[:n * FR].reshape(n, FR) ** 2).mean(1)) + 1e-12)


def segments(ref, thr=-45.0, merge=0.15):
    """Referans klipte konusma bolgeleri (sn). Klip 9 bolge icermeli."""
    e = env_db(ref); segs = []; s = None
    for k, a in enumerate(e > thr):
        if a and s is None: s = k
        if not a and s is not None: segs.append((s * .02, k * .02)); s = None
    if s is not None: segs.append((s * .02, len(e) * .02))
    out = []
    for a, b in segs:
        if out and a - out[-1][1] < merge: out[-1] = (out[-1][0], b)
        else: out.append((a, b))
    return out


def rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12) if len(x) else -240.0


def align(ref, rec):
    """rec icinde ref'in basladigi ornek (zarf korelasyonu, 20 ms cozunurluk)."""
    a, b = env_db(ref), env_db(rec)
    a = a - a.mean(); b = b - b.mean()
    c = np.correlate(b, a, mode="valid")
    return int(np.argmax(c)) * FR


def analyze(ref, rec, label="kayit"):
    segs = segments(ref)
    off = align(ref, rec)
    levels, floors = [], []
    for i, (a, b) in enumerate(segs):
        s, e = off + int(a * SR), off + int(b * SR)
        levels.append(rms_db(rec[s:e]))
        nxt = segs[i + 1][0] if i + 1 < len(segs) else b + 1.0
        g0, g1 = off + int((b + 0.25) * SR), off + int((nxt - 0.25) * SR)
        if g1 - g0 > FR * 5: floors.append(rms_db(rec[g0:g1]))
    peak = 20 * np.log10(np.abs(rec[off:off + len(ref)]).max() + 1e-12)
    lvl = rms_db(np.concatenate([rec[off + int(a * SR):off + int(b * SR)] for a, b in segs]))
    floor = float(np.median(floors)) if floors else float("nan")
    print(f"\n[{label}] {len(segs)} konusma bolgesi, klip basi {off / SR:.2f} sn")
    for i, l in enumerate(levels, 1):
        print(f"  klip {i}: {l:6.1f} dBFS")
    print(f"  konusma seviyesi (RMS): {lvl:6.1f} dBFS | tepe {peak:6.1f} dBFS | arka plan {floor:6.1f} dBFS | SNR {lvl - floor:5.1f} dB")
    if lvl - floor < 6:
        print("  UYARI: klip duyulmamis gibi (SNR < 6 dB). Ses acik mi? Windows'un yanki giderme / gurultu bastirma")
        print("         ayari acik olabilir (hoparlorden calani mikrofondan siler). Sonuca guvenme.")
    if peak > -1: print("  UYARI: tepe 0 dBFS'e yakin, kirpilma olabilir; hoparlor sesini azalt.")
    if len(segs) != 9: print(f"  UYARI: 9 bolge beklenirdi, {len(segs)} bulundu; kayit cok sessiz/gurultulu olabilir.")
    return lvl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--rec", help="hazir kayit (wav)")
    ap.add_argument("--card", help="kartin ayni klipten kaydi (wav)")
    ap.add_argument("--device", type=int)
    ap.add_argument("--out-device", type=int)
    ap.add_argument("--target", type=float, default=-60.0, help="kart yoksa hedef konusma seviyesi (dBFS)")
    ap.add_argument("--no-play", action="store_true",
                    help="klibi bu program calmaz (baska cihazdan cal); yalniz kaydeder")
    ap.add_argument("--seconds", type=float, default=25, help="--no-play kayit suresi (sn)")
    ap.add_argument("--save", help="canli kaydi bu wav'a yaz (yalnizca kalibrasyon icin)")
    a = ap.parse_args()
    ref = load(a.ref)
    if a.rec:
        rec = load(a.rec)
    elif a.no_play:
        import sounddevice as sd
        input(f"Enter'a bas, hemen ardindan klibi baska cihazdan (telefon) cal. Kayit {a.seconds:.0f} sn surecek...")
        r = sd.rec(int(a.seconds * SR), samplerate=SR, channels=1, dtype="float32", device=a.device)
        sd.wait(); rec = r[:, 0]
        if a.save: sf.write(a.save, rec, SR)
    else:
        import sounddevice as sd
        pad = np.zeros(SR, np.float32)
        play = np.concatenate([pad, ref, pad])
        print("Klip caliniyor ve kaydediliyor... (sessiz olun)")
        r = sd.playrec(play[:, None], samplerate=SR, channels=1, dtype="float32",
                       device=(a.device, a.out_device))
        sd.wait(); rec = r[:, 0]
        if a.save: sf.write(a.save, rec, SR)
    pc = analyze(ref, rec, "bilgisayar")
    if a.card:
        card = analyze(ref, load(a.card), "kart")
        d, hedef = card - pc, f"kartin seviyesi ({card:.1f} dBFS)"
    else:
        d, hedef = a.target - pc, f"hedef seviye ({a.target:.1f} dBFS, kart yoksa tahmini)"
    print(f"\n=> Bilgisayar girisi {hedef} icin {d:+.1f} dB degistirilmeli.")
    print(f"   Windows giris ses duzeyini ayarla ya da uygulamada --gain-db {d:+.1f} kullan.")


if __name__ == "__main__":
    main()
