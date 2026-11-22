"""Kurulum kontrolu: paketler, model dosyalari, mikrofon. Internet kullanmaz."""
import sys, os, json, hashlib
from pathlib import Path
here = Path(__file__).resolve().parent
ok = True
def say(good, msg):
    global ok
    ok = ok and good
    print(("[TAMAM] " if good else "[HATA ] ") + msg)
say(sys.version_info[:2] == (3, 12), "Python " + sys.version.split()[0] + " (3.12 olmali)")
for m in ("numpy", "scipy", "soundfile", "sounddevice", "tensorflow", "ai_edge_litert", "tkinter"):
    try:
        mod = __import__(m); say(True, f"{m} {getattr(mod, '__version__', '')}")
    except Exception as e:
        say(False, f"{m}: {type(e).__name__}")
for p in ("demo.py", "engine.py", "backends.py", "demo_config.json", "tkws_demo/runtime.py",
          "models/v1/bundle.json", "models/v1/model_int8.tflite", "models/v1/thresholds_int8.json",
          "models/v0/bundle.json", "models/v0/model_float.tflite"):
    say((here / p).exists(), "dosya " + p)
try:
    sys.path.insert(0, str(here))
    import numpy as np
    from backends import TurkishBackend
    be = TurkishBackend(str(here / "models/v1"), True, str(here))
    r = be.predict_window(np.zeros(16000, np.float32))
    say(True, f"model yuklendi (v1 int8), sessizlikte tahmin: {r[0]}")
except Exception as e:
    say(False, "model yuklenemedi: " + repr(e)[:200])
try:
    import sounddevice as sd
    ins = [d["name"] for d in sd.query_devices() if d["max_input_channels"] > 0]
    cfg = json.loads((here / "demo_config.json").read_text(encoding="utf-8")).get("device")
    say(bool(ins), f"{len(ins)} mikrofon bulundu")
    if cfg: say(any(str(cfg).lower() in n.lower() for n in ins), f"demo_config.json mikrofon adi '{cfg}' listede")
except Exception as e:
    say(False, "mikrofon: " + repr(e)[:150])
print("\nSONUC:", "her sey hazir" if ok else "yukaridaki [HATA] satirlarini duzelt")
