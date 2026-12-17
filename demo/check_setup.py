"""Setup check: packages, model files, microphone. Does not use the internet."""
import sys, os, json, hashlib
from pathlib import Path
here = Path(__file__).resolve().parent
ok = True
def say(good, msg):
    global ok
    ok = ok and good
    print(("[OK]    " if good else "[ERROR] ") + msg)
say(sys.version_info[:2] == (3, 12), "Python " + sys.version.split()[0] + " (must be 3.12)")
for m in ("numpy", "scipy", "soundfile", "sounddevice", "tensorflow", "ai_edge_litert", "tkinter"):
    try:
        mod = __import__(m); say(True, f"{m} {getattr(mod, '__version__', '')}")
    except Exception as e:
        say(False, f"{m}: {type(e).__name__}")
for p in ("demo.py", "engine.py", "backends.py", "demo_config.json", "tkws_demo/runtime.py",
          "models/v1/bundle.json", "models/v1/model_int8.tflite", "models/v1/thresholds_int8.json",
          "models/v0/bundle.json", "models/v0/model_float.tflite"):
    say((here / p).exists(), "file " + p)
try:
    sys.path.insert(0, str(here))
    import numpy as np
    from backends import TurkishBackend
    be = TurkishBackend(str(here / "models/v1"), True, str(here))
    r = be.predict_window(np.zeros(16000, np.float32))
    say(True, f"model loaded (v1 int8), prediction on silence: {r[0]}")
except Exception as e:
    say(False, "model could not be loaded: " + repr(e)[:200])
try:
    import sounddevice as sd
    ins = [d["name"] for d in sd.query_devices() if d["max_input_channels"] > 0]
    cfg = json.loads((here / "demo_config.json").read_text(encoding="utf-8")).get("device")
    say(bool(ins), f"{len(ins)} microphone(s) found")
    if cfg: say(any(str(cfg).lower() in n.lower() for n in ins), f"microphone name '{cfg}' from demo_config.json is in the list")
except Exception as e:
    say(False, "microphone: " + repr(e)[:150])
print("\nRESULT:", "everything is ready" if ok else "fix the [ERROR] lines above")
