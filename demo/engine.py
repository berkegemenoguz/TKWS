"""Ses girisinden bagimsiz algilama motoru: kayan pencere + yumusatma + esik + bekleme."""
import collections, time
import numpy as np
from scipy.signal import lfilter
SR = 16000

STEP = 1600            # 100 ms adim
SMOOTH = 3             # son 3 pencerenin olasilik ortalamasi
COOLDOWN_S = 1.0       # tetiklemeden sonra bekleme


class Detector:
    """Ses girisinden bagimsiz (test edilebilir): blok ekle, adim at."""
    def __init__(self, clf, commands, threshold=None, gate_dbfs=-65.0, smooth=SMOOTH, cooldown=COOLDOWN_S, gain_db=0.0, dc_remove=False, near_min=0.4):
        self.clf, self.commands = clf, commands
        self.labels = list(clf.labels)
        self.cmd_idx = [self.labels.index(c) for c in commands]
        self.class_thr = dict(getattr(clf, 'thresholds', {}) or {})   # modelin kendi esikleri (varsa)
        self.threshold, self.gate, self.cooldown = threshold, gate_dbfs, cooldown   # threshold=None: modelin sinif esikleri (yoksa 0.8)
        self.silence = "sessizlik" if "sessizlik" in self.labels else "Silence"
        self.buf = np.zeros(SR, np.float32)          # son 1 sn
        self.hist = collections.deque(maxlen=smooth)
        self.last_trigger = -1e9
        self.near_min = near_min                   # esik altinda ama bu guvenin ustundeki denemeler 'near' olarak bildirilir
        self.near = None
        self.t_block = 0.0
        # A'nin egitim zinciri (kes.py dc_gider): y[n] = x[n] - x[n-1] + r*y[n-1], r = exp(-2*pi*20/fs)
        self.dc_r = float(np.exp(-2 * np.pi * 20 / SR)) if dc_remove else None
        self.dc_zi = np.zeros(1)
        self.gain = 10 ** (gain_db / 20)       # sabit yazilim kazanci (kalibrasyondan)

    def push(self, block, t=None):
        n = len(block)
        if self.dc_r is not None:                  # 20 Hz DC giderme (akis halinde, blok sinirlarinda durum korunur)
            block, self.dc_zi = lfilter([1.0, -1.0], [1.0, -self.dc_r], np.asarray(block, np.float64), zi=self.dc_zi)
            block = block.astype(np.float32)
        if self.gain != 1.0: block = block * self.gain
        block = np.clip(block, -1.0, 1.0).astype(np.float32)     # model [-1,1] disinda hata verir
        self.buf = np.roll(self.buf, -n); self.buf[-n:] = block
        self.t_block = t if t is not None else time.perf_counter()

    def step(self, now=None):
        """Donus: (etiket, guven, tetik|None, rms_dbfs, ms)"""
        now = now if now is not None else time.perf_counter()
        self.near = None
        rms = 20 * np.log10(np.sqrt(np.mean(self.buf ** 2)) + 1e-12)
        if rms < self.gate or self.buf.max() <= 1e-4:      # cok sessiz: modele sorma
            self.hist.clear()
            return self.silence, 1.0, None, rms, 0.0
        label, p, probs = self.clf.predict_window(self.buf)
        self.hist.append(probs)
        sm = np.mean(self.hist, axis=0)
        i = int(np.argmax(sm))
        trig = None
        if self.threshold is not None: thr = self.threshold
        else: thr = self.class_thr.get(self.labels[i], 0.8)
        if (i in self.cmd_idx and sm[i] >= thr
                and now - self.last_trigger >= self.cooldown):
            trig = self.labels[i]
            self.last_trigger = now
        elif (i in self.cmd_idx and self.near_min <= sm[i] < thr
              and now - self.last_trigger >= self.cooldown):
            self.near = (self.labels[i], float(sm[i]), thr)      # duyuldu ama esik altinda kaldi
        ms = (time.perf_counter() - self.t_block) * 1000   # son blok gelisinden bu ana
        return self.labels[i], float(sm[i]), trig, rms, ms
