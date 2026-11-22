"""Adim 2: Ingilizce referans model (kws_ref_model.tflite) ile TEK 1 sn'lik pencereyi siniflandir.
Onuctan modele: get_dataset.py'deki MFCC tarifi birebir (TensorFlow ops).

Kullanim:
  python kws_en.py --model kws_ref_model.tflite --mic --device 1
  python kws_en.py --model kws_ref_model.tflite --wav ornek.wav
"""
import argparse, time
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import scipy.fft

SR = 16000
LABELS = ["Down", "Go", "Left", "No", "Off", "On", "Right",
          "Stop", "Up", "Yes", "Silence", "Unknown"]
# get_dataset.py / MLPerf Tiny KWS ayarlari: 30 ms pencere, 20 ms adim, 40 mel, 10 MFCC, 49 cerceve
WIN, STRIDE, N_MEL, N_MFCC, N_FRAMES = 480, 320, 40, 10, 49


def _mel_matrix(n_bins, sr, lo, hi, n_mel):
    """tf.signal.linear_to_mel_weight_matrix ile ayni (HTK mel, DC bandi atlanir)."""
    hz2mel = lambda f: 1127.0 * np.log(1.0 + f / 700.0)
    lin_mel = hz2mel(np.linspace(0, sr / 2, n_bins)[1:])
    edges = np.linspace(hz2mel(lo), hz2mel(hi), n_mel + 2)
    l, c, u = edges[:-2], edges[1:-1], edges[2:]
    w = np.maximum(0, np.minimum((lin_mel[:, None] - l) / (c - l),
                                 (u - lin_mel[:, None]) / (u - c)))
    return np.pad(w, ((1, 0), (0, 0)))

_MEL = _mel_matrix(257, SR, 20.0, 4000.0, N_MEL)
_HANN = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WIN) / WIN)   # periyodik Hann (TF gibi)
_IDX = np.arange(WIN)[None] + STRIDE * np.arange(N_FRAMES)[:, None]


def mfcc_np(pcm):
    """NumPy karsiligi (TF cikisiyla ~1e-4 farkla dogrulandi). TF kurulu degilse yedek."""
    x = np.asarray(pcm, np.float64) * 32768.0    # egitimde ham int16 degerleri float'a cevrilmisti
    x = x / np.max(x)                            # get_dataset.py satir 67 (tepe normalizasyonu)
    spec = np.abs(np.fft.rfft(x[_IDX] * _HANN, n=512, axis=1))
    logmel = np.log(spec @ _MEL + 1e-6)
    m = scipy.fft.dct(logmel, type=2, norm="ortho", axis=1)[:, :N_MFCC]
    m[:, 0] *= np.sqrt(2.0)                      # TF'nin 0. katsayi olcegi
    return m.astype(np.float32).reshape(N_FRAMES, N_MFCC, 1)


def mfcc_tf(pcm):
    """get_dataset.py'deki TF tarifi birebir (Mert'in ortami: TensorFlow 2.20)."""
    import tensorflow as tf
    x = tf.constant(pcm, tf.float32) * 32768.0
    x = x / tf.reduce_max(x)
    st = tf.signal.stft(x, frame_length=WIN, frame_step=STRIDE, fft_length=None,
                        window_fn=tf.signal.hann_window)
    spec = tf.abs(st)
    w = tf.signal.linear_to_mel_weight_matrix(N_MEL, st.shape[-1], SR, 20.0, 4000.0)
    logmel = tf.math.log(tf.tensordot(spec, w, 1) + 1e-6)
    m = tf.signal.mfccs_from_log_mel_spectrograms(logmel)[..., :N_MFCC]
    return tf.reshape(m, [N_FRAMES, N_MFCC, 1]).numpy()


try:
    import tensorflow  # noqa: F401
    mfcc = mfcc_tf
    FRONTEND = "tf"
except Exception:
    mfcc = mfcc_np
    FRONTEND = "numpy"


class Classifier:
    def __init__(self, path):
        self.it = Interpreter(model_path=path)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        self.labels = LABELS
        self.thresholds = {}          # Ingilizce modelde sinif basina esik yok; global esik kullanilir
        self.in_scale, self.in_zp = self.inp["quantization"]
        self.out_scale, self.out_zp = self.out["quantization"]

    def predict_window(self, pcm):
        feats = mfcc(pcm)
        q = np.clip(np.round(feats / self.in_scale) + self.in_zp, -128, 127).astype(np.int8)
        self.it.set_tensor(self.inp["index"], q[None])
        self.it.invoke()
        y = self.it.get_tensor(self.out["index"])[0].astype(np.float32)
        probs = (y - self.out_zp) * self.out_scale
        i = int(np.argmax(probs))
        return LABELS[i], float(probs[i]), probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--wav")
    ap.add_argument("--mic", action="store_true")
    ap.add_argument("--device", type=int, default=None)
    a = ap.parse_args()
    clf = Classifier(a.model)
    print("on uc:", FRONTEND)
    print("model girdi:", clf.inp["shape"], clf.inp["dtype"].__name__, clf.in_scale, clf.in_zp)

    if a.wav:
        import soundfile as sf
        pcm, sr = sf.read(a.wav, dtype="float32")
        if pcm.ndim > 1: pcm = pcm[:, 0]
        assert sr == SR, f"16 kHz olmali, bu {sr}"
        pcm = np.pad(pcm, (0, max(0, SR - len(pcm))))[:SR]
        windows = [pcm]
    else:
        import sounddevice as sd
        windows = []
        while True:
            input("Enter'a bas, sonra 1 sn icinde komutu soyle...")
            rec = sd.rec(SR, samplerate=SR, channels=1, dtype="int16", device=a.device)
            sd.wait()
            windows = [rec[:, 0].astype(np.float32) / 32768.0]
            t0 = time.perf_counter()
            label, p, probs = clf.predict_window(windows[0])
            ms = (time.perf_counter() - t0) * 1000
            top = np.argsort(probs)[::-1][:3]
            print(f"-> {label} ({p:.2f}) | ilk 3: " +
                  ", ".join(f"{LABELS[i]} {probs[i]:.2f}" for i in top) + f" | {ms:.0f} ms")
        return

    label, p, probs = clf.predict_window(windows[0])
    print(label, f"{p:.2f}")

if __name__ == "__main__":
    main()
