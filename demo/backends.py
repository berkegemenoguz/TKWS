"""Model backends: the English reference model (phase 1) and Mert's Turkish bundle (v0/v1).
Both expose the same interface: .labels, .thresholds, .predict_window(pcm) -> (label, confidence, probabilities)
"""
import sys
from pathlib import Path
import numpy as np


class TurkishBackend:
    """Wraps Mert's tkws_demo.runtime.WindowClassifier (interface in docs/D_HANDOFF.md)."""
    def __init__(self, bundle_dir, quantized, tkws_root=None):
        if tkws_root:
            sys.path.insert(0, str(Path(tkws_root).resolve()))
        from tkws_demo.runtime import WindowClassifier       # Mert's package; needs TensorFlow
        from tkws_demo.common import LABELS
        self.wc = WindowClassifier(bundle_dir, quantized=quantized)   # once, outside the audio callback
        self.labels = list(LABELS)                                   # dur, söyle, bekle, diğer (other), sessizlik (silence)
        self.thresholds = dict(self.wc.thresholds)                   # {dur:.., söyle:.., bekle:..} (recommended values derived from validation)
        self.meta = self.wc.metadata

    def predict_window(self, pcm):
        r = self.wc.predict_window(np.asarray(pcm, np.float32))      # exactly 16000 samples in [-1, 1]
        probs = np.array([r["scores"][l] for l in self.labels], np.float32)
        i = int(np.argmax(probs))
        return self.labels[i], float(probs[i]), probs


def add_backend_args(ap):
    ap.add_argument("--model", help="English reference model (.tflite)")
    ap.add_argument("--bundle", help="Mert's Turkish model: the complete models/v0 or models/v1 folder")
    ap.add_argument("--int8", action="store_true", help="use the int8 model with --bundle (v1)")
    ap.add_argument("--tkws-root", default=None, help="folder that contains tkws_demo/ (default: the folder of demo.py)")


def _abs(p, base):
    p = Path(p)
    return p if p.is_absolute() else Path(base) / p


def load_backend(a, base="."):
    """File paths are resolved relative to the folder of demo.py (so they are found when run from another folder)."""
    base = Path(base)
    if not a.bundle and not a.model:                     # neither the config nor an argument names a model: use the newest one
        if (base / "models/v1/bundle.json").exists(): a.bundle, a.int8 = "models/v1", True
        elif (base / "models/v0/bundle.json").exists(): a.bundle = "models/v0"
        elif (base / "kws_ref_model.tflite").exists(): a.model = "kws_ref_model.tflite"
        else: raise SystemExit(f"No model found: put kws_ref_model.tflite or models/v0|v1 into {base}.")
    if a.bundle:
        bundle = _abs(a.bundle, base)
        if not (bundle / "bundle.json").exists():
            raise SystemExit(f"Model folder missing or incomplete: {bundle} (no bundle.json). Copy the complete folder.")
        return TurkishBackend(bundle, a.int8, a.tkws_root or base), "dur,söyle,bekle"
    model = _abs(a.model, base)
    if not model.exists():
        raise SystemExit(f"Model file not found: {model}")
    from kws_en import Classifier
    return Classifier(str(model)), "Stop,Go,Yes"


def resolve_device(spec, sd):
    """Select the microphone by index or by part of its name. Returns: (device, name shown on screen).
    A name is preferred, because indices shift when Bluetooth devices are connected or removed;
    if no device matches, the system default is used."""
    if spec in (None, "", "default"):
        return None, "system default"
    if str(spec).strip().lstrip("-").isdigit():
        i = int(spec); return i, sd.query_devices(i)["name"]
    devs, apis = sd.query_devices(), sd.query_hostapis()
    found = [(i, d) for i, d in enumerate(devs)
             if d["max_input_channels"] > 0 and str(spec).lower() in d["name"].lower()]
    if not found:
        print(f"WARNING: no microphone named '{spec}' was found; using the system default.")
        return None, f"system default ('{spec}' not found)"
    mme = [f for f in found if "mme" in apis[f[1]["hostapi"]]["name"].lower()]
    i, d = (mme or found)[0]
    return i, d["name"]
