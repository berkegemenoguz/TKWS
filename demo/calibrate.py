"""Level calibration (with Caner's calibration clip).

1) Live: play the clip through the loudspeaker, record it with the microphone at the same time and measure the level:
     python calibrate.py --ref calibration_dur_soyle_bekle.wav --device 1 --out-device 5
   (device indices: python mic_check.py --list)
2) Existing recording: measure a wav recorded on another device (board, phone):
     python calibrate.py --ref calibration_dur_soyle_bekle.wav --rec pc.wav
     python calibrate.py --ref calibration_dur_soyle_bekle.wav --rec pc.wav --card board.wav
   With --card, the computer level is matched to the board's level (the task sheet's method).
   Without --card, it is matched to a target level (--target, default -60 dBFS).

Output: the recommended gain change (dB). Recorded audio is written to disk only with --save.
"""
import argparse
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 16000
FR = int(0.02 * SR)       # 20 ms frame


def load(path):
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1: x = x.mean(axis=1)
    if sr != SR: x = resample_poly(x, SR, sr).astype(np.float32)
    return x


def env_db(x):
    n = len(x) // FR
    return 20 * np.log10(np.sqrt((x[:n * FR].reshape(n, FR) ** 2).mean(1)) + 1e-12)


def segments(ref, thr=-45.0, merge=0.15):
    """Speech regions in the reference clip (s). The clip should contain 9 regions."""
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
    """The sample in rec where ref starts (envelope correlation, 20 ms resolution)."""
    a, b = env_db(ref), env_db(rec)
    a = a - a.mean(); b = b - b.mean()
    c = np.correlate(b, a, mode="valid")
    return int(np.argmax(c)) * FR


def analyze(ref, rec, label="recording"):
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
    print(f"\n[{label}] {len(segs)} speech regions, clip starts at {off / SR:.2f} s")
    for i, l in enumerate(levels, 1):
        print(f"  clip {i}: {l:6.1f} dBFS")
    print(f"  speech level (RMS): {lvl:6.1f} dBFS | peak {peak:6.1f} dBFS | background {floor:6.1f} dBFS | SNR {lvl - floor:5.1f} dB")
    if lvl - floor < 6:
        print("  WARNING: the clip does not seem to have been picked up (SNR < 6 dB). Is the sound on? Windows echo cancellation /")
        print("         noise suppression may be on (it removes the loudspeaker sound from the microphone). Do not trust this result.")
    if peak > -1: print("  WARNING: the peak is close to 0 dBFS, the audio may clip; lower the loudspeaker volume.")
    if len(segs) != 9: print(f"  WARNING: 9 regions expected, {len(segs)} found; the recording may be too quiet or too noisy.")
    return lvl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--rec", help="existing recording (wav)")
    ap.add_argument("--card", help="the board's recording of the same clip (wav)")
    ap.add_argument("--device", type=int)
    ap.add_argument("--out-device", type=int)
    ap.add_argument("--target", type=float, default=-60.0, help="target speech level when there is no board (dBFS)")
    ap.add_argument("--no-play", action="store_true",
                    help="do not play the clip here (play it from another device); only record")
    ap.add_argument("--seconds", type=float, default=25, help="recording length for --no-play (s)")
    ap.add_argument("--save", help="write the live recording to this wav (for calibration only)")
    a = ap.parse_args()
    ref = load(a.ref)
    if a.rec:
        rec = load(a.rec)
    elif a.no_play:
        import sounddevice as sd
        input(f"Press Enter, then immediately play the clip from another device (phone). Recording lasts {a.seconds:.0f} s...")
        r = sd.rec(int(a.seconds * SR), samplerate=SR, channels=1, dtype="float32", device=a.device)
        sd.wait(); rec = r[:, 0]
        if a.save: sf.write(a.save, rec, SR)
    else:
        import sounddevice as sd
        pad = np.zeros(SR, np.float32)
        play = np.concatenate([pad, ref, pad])
        print("Playing and recording the clip... (please stay quiet)")
        r = sd.playrec(play[:, None], samplerate=SR, channels=1, dtype="float32",
                       device=(a.device, a.out_device))
        sd.wait(); rec = r[:, 0]
        if a.save: sf.write(a.save, rec, SR)
    pc = analyze(ref, rec, "computer")
    if a.card:
        card = analyze(ref, load(a.card), "board")
        d, goal = card - pc, f"the board's level ({card:.1f} dBFS)"
    else:
        d, goal = a.target - pc, f"the target level ({a.target:.1f} dBFS, an estimate when there is no board)"
    print(f"\n=> Change the computer input by {d:+.1f} dB to reach {goal}.")
    print(f"   Adjust the Windows input volume, or use --gain-db {d:+.1f} in the app.")


if __name__ == "__main__":
    main()
