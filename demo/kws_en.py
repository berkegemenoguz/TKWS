"""Step 2: classify ONE 1 s window with the English reference model (kws_ref_model.tflite).
Front end to model: exactly the MFCC recipe of get_dataset.py (TensorFlow ops).

Usage:
  python kws_en.py --model kws_ref_model.tflite --mic --device 1
  python kws_en.py --model kws_ref_model.tflite --wav example.wav
"""
import argparse, time
import numpy as np
from ai_edge_litert.interpreter import Interpreter
import scipy.fft

SR = 16000
LABELS = ["Down", "Go", "Left", "No", "Off", "On", "Right",
          "Stop", "Up", "Yes", "Silence", "Unknown"]
# get_dataset.py / MLPerf Tiny KWS settings: 30 ms window, 20 ms step, 40 mel, 10 MFCC, 49 frames
WIN, STRIDE, N_MEL, N_MFCC, N_FRAMES = 480, 320, 40, 10, 49


def _mel_matrix(n_bins, sr, lo, hi, n_mel):
    """Same as tf.signal.linear_to_mel_weight_matrix (HTK mel; the DC bin is skipped)."""
    hz2mel = lambda f: 1127.0 * np.log(1.0 + f / 700.0)
    lin_mel = hz2mel(np.linspace(0, sr / 2, n_bins)[1:])
    edges = np.linspace(hz2mel(lo), hz2mel(hi), n_mel + 2)
    l, c, u = edges[:-2], edges[1:-1], edges[2:]
    w = np.maximum(0, np.minimum((lin_mel[:, None] - l) / (c - l),
                                 (u - lin_mel[:, None]) / (u - c)))
    return np.pad(w, ((1, 0), (0, 0)))

_MEL = _mel_matrix(257, SR, 20.0, 4000.0, N_MEL)
_HANN = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WIN) / WIN)   # periodic Hann (as in TF)
_IDX = np.arange(WIN)[None] + STRIDE * np.arange(N_FRAMES)[:, None]


def mfcc_np(pcm):
    """NumPy equivalent (matches the TF output to about 1e-4). Fallback when TF is not installed."""
    x = np.asarray(pcm, np.float64) * 32768.0    # in training, raw int16 values were converted to float
    x = x / np.max(x)                            # get_dataset.py line 67 (peak normalisation)
    spec = np.abs(np.fft.rfft(x[_IDX] * _HANN, n=512, axis=1))
    logmel = np.log(spec @ _MEL + 1e-6)
    m = scipy.fft.dct(logmel, type=2, norm="ortho", axis=1)[:, :N_MFCC]
    m[:, 0] *= np.sqrt(2.0)                      # TF's scaling of coefficient 0
    return m.astype(np.float32).reshape(N_FRAMES, N_MFCC, 1)


def mfcc_tf(pcm):
    """Exactly the TF recipe of get_dataset.py (Mert's environment: TensorFlow 2.20)."""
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
        self.thresholds = {}          # the English model has no per-class thresholds; a global threshold is used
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
    print("front end:", FRONTEND)
    print("model input:", clf.inp["shape"], clf.inp["dtype"].__name__, clf.in_scale, clf.in_zp)

    if a.wav:
        import soundfile as sf
        pcm, sr = sf.read(a.wav, dtype="float32")
        if pcm.ndim > 1: pcm = pcm[:, 0]
        assert sr == SR, f"must be 16 kHz, got {sr}"
        pcm = np.pad(pcm, (0, max(0, SR - len(pcm))))[:SR]
        windows = [pcm]
    else:
        import sounddevice as sd
        windows = []
        while True:
            input("Press Enter, then say the command within 1 s...")
            rec = sd.rec(SR, samplerate=SR, channels=1, dtype="int16", device=a.device)
            sd.wait()
            windows = [rec[:, 0].astype(np.float32) / 32768.0]
            t0 = time.perf_counter()
            label, p, probs = clf.predict_window(windows[0])
            ms = (time.perf_counter() - t0) * 1000
            top = np.argsort(probs)[::-1][:3]
            print(f"-> {label} ({p:.2f}) | top 3: " +
                  ", ".join(f"{LABELS[i]} {probs[i]:.2f}" for i in top) + f" | {ms:.0f} ms")
        return

    label, p, probs = clf.predict_window(windows[0])
    print(label, f"{p:.2f}")

if __name__ == "__main__":
    main()
