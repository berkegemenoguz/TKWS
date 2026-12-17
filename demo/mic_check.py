"""Step 1: microphone stream and live level meter (dBFS).
Usage:
  python mic_check.py --list            # list the devices
  python mic_check.py [--device N]      # listen for 10 s and show the level
"""
import argparse, time
import numpy as np
import sounddevice as sd

SR = 16000          # 16 kHz
BLOCK = 1600        # 100 ms step

def dbfs(x):
    """x: float32 in [-1, 1]. RMS and peak level (dBFS)."""
    rms = np.sqrt(np.mean(x ** 2) + 1e-12)
    peak = np.max(np.abs(x)) + 1e-12
    return 20 * np.log10(rms), 20 * np.log10(peak)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--device", type=int, default=None)
    ap.add_argument("--seconds", type=float, default=10)
    a = ap.parse_args()
    if a.list:
        print(sd.query_devices()); return

    def cb(indata, frames, t, status):
        if status: print("status:", status)
        x = indata[:, 0].astype(np.float32) / 32768.0   # int16 -> [-1,1]
        rms, peak = dbfs(x)
        bar = "#" * max(0, int((rms + 90) / 2))          # -90..0 dBFS
        print(f"RMS {rms:6.1f} dBFS  peak {peak:6.1f} dBFS  |{bar}", flush=True)

    with sd.InputStream(samplerate=SR, channels=1, dtype="int16",
                        blocksize=BLOCK, device=a.device, callback=cb):
        time.sleep(a.seconds)

if __name__ == "__main__":
    main()
