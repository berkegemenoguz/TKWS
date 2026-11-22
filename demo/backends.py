"""Model arka uclari: Ingilizce referans model (1. asama) ve Mert'in Turkce paketi (v0/v1).
Her ikisi de ayni arayuzu verir: .labels, .thresholds, .predict_window(pcm) -> (etiket, guven, olasiliklar)
"""
import sys
from pathlib import Path
import numpy as np


class TurkishBackend:
    """Mert'in tkws_demo.runtime.WindowClassifier'ini sarar (docs/D_HANDOFF.md'deki arayuz)."""
    def __init__(self, bundle_dir, quantized, tkws_root=None):
        if tkws_root:
            sys.path.insert(0, str(Path(tkws_root).resolve()))
        from tkws_demo.runtime import WindowClassifier       # Mert'in paketi; TensorFlow ister
        from tkws_demo.common import LABELS
        self.wc = WindowClassifier(bundle_dir, quantized=quantized)   # bir kez, ses callback'i disinda
        self.labels = list(LABELS)                                   # dur, soyle, bekle, diger, sessizlik
        self.thresholds = dict(self.wc.thresholds)                   # {dur:.., soyle:.., bekle:..} (dogrulamadan turetilmis oneri)
        self.meta = self.wc.metadata

    def predict_window(self, pcm):
        r = self.wc.predict_window(np.asarray(pcm, np.float32))      # tam 16000 ornek, [-1,1]
        probs = np.array([r["scores"][l] for l in self.labels], np.float32)
        i = int(np.argmax(probs))
        return self.labels[i], float(probs[i]), probs


def add_backend_args(ap):
    ap.add_argument("--model", help="Ingilizce referans model (.tflite)")
    ap.add_argument("--bundle", help="Mert'in Turkce modeli: models/v0 ya da models/v1 klasoru (tamami)")
    ap.add_argument("--int8", action="store_true", help="--bundle ile int8 modeli kullan (v1)")
    ap.add_argument("--tkws-root", default=None, help="tkws_demo/ klasorunun bulundugu dizin (varsayilan: demo.py'nin klasoru)")


def _abs(p, base):
    p = Path(p)
    return p if p.is_absolute() else Path(base) / p


def load_backend(a, base="."):
    """Dosya yollari demo.py'nin klasorune gore cozulur (baska klasorden calistirinca da bulunur)."""
    base = Path(base)
    if not a.bundle and not a.model:                     # ayar da arguman da yoksa: en yeni model
        if (base / "models/v1/bundle.json").exists(): a.bundle, a.int8 = "models/v1", True
        elif (base / "models/v0/bundle.json").exists(): a.bundle = "models/v0"
        elif (base / "kws_ref_model.tflite").exists(): a.model = "kws_ref_model.tflite"
        else: raise SystemExit(f"Model bulunamadi: {base} klasorune kws_ref_model.tflite ya da models/v0|v1 koy.")
    if a.bundle:
        bundle = _abs(a.bundle, base)
        if not (bundle / "bundle.json").exists():
            raise SystemExit(f"Model klasoru eksik ya da yarim: {bundle} (bundle.json yok). Klasorun tamamini kopyala.")
        return TurkishBackend(bundle, a.int8, a.tkws_root or base), "dur,söyle,bekle"
    model = _abs(a.model, base)
    if not model.exists():
        raise SystemExit(f"Model dosyasi bulunamadi: {model}")
    from kws_en import Classifier
    return Classifier(str(model)), "Stop,Go,Yes"


def resolve_device(spec, sd):
    """Mikrofonu numara ya da ad parcasiyla sec. Donus: (cihaz, ekranda gosterilecek ad).
    Numaralar Bluetooth takilip cikarilinca kaydigi icin ad tercih edilir; bulunamazsa sistem varsayilani."""
    if spec in (None, "", "default"):
        return None, "sistem varsayilani"
    if str(spec).strip().lstrip("-").isdigit():
        i = int(spec); return i, sd.query_devices(i)["name"]
    devs, apis = sd.query_devices(), sd.query_hostapis()
    found = [(i, d) for i, d in enumerate(devs)
             if d["max_input_channels"] > 0 and str(spec).lower() in d["name"].lower()]
    if not found:
        print(f"UYARI: '{spec}' adli mikrofon bulunamadi, sistem varsayilani kullaniliyor.")
        return None, f"sistem varsayilani ('{spec}' yok)"
    mme = [f for f in found if "mme" in apis[f[1]["hostapi"]]["name"].lower()]
    i, d = (mme or found)[0]
    return i, d["name"]
