"""Detection engine, independent of the audio input: sliding window + smoothing + threshold + cooldown."""
import collections, time
import numpy as np
from scipy.signal import lfilter
SR = 16000

STEP = 1600            # 100 ms step
SMOOTH = 3             # mean probability of the last 3 windows
COOLDOWN_S = 1.0       # cooldown after a trigger


class Detector:
    """Independent of the audio input (testable): push a block, then step."""
    def __init__(self, clf, commands, threshold=None, gate_dbfs=-65.0, smooth=SMOOTH, cooldown=COOLDOWN_S, gain_db=0.0, dc_remove=False, near_min=0.4):
        self.clf, self.commands = clf, commands
        self.labels = list(clf.labels)
        self.cmd_idx = [self.labels.index(c) for c in commands]
        self.class_thr = dict(getattr(clf, 'thresholds', {}) or {})   # the model's own thresholds (if any)
        self.threshold, self.gate, self.cooldown = threshold, gate_dbfs, cooldown   # threshold=None: the model's per-class thresholds (0.8 if none)
        self.silence = "sessizlik" if "sessizlik" in self.labels else "Silence"
        self.buf = np.zeros(SR, np.float32)          # last 1 s
        self.hist = collections.deque(maxlen=smooth)
        self.last_trigger = -1e9
        self.near_min = near_min                   # attempts below the threshold but above this confidence are reported as 'near'
        self.near = None
        self.t_block = 0.0
        # Team A's training chain (kes.py dc_gider): y[n] = x[n] - x[n-1] + r*y[n-1], r = exp(-2*pi*20/fs)
        self.dc_r = float(np.exp(-2 * np.pi * 20 / SR)) if dc_remove else None
        self.dc_zi = np.zeros(1)
        self.gain = 10 ** (gain_db / 20)       # fixed software gain (from calibration)

    def push(self, block, t=None):
        n = len(block)
        if self.dc_r is not None:                  # 20 Hz DC removal (streaming; the filter state is kept across blocks)
            block, self.dc_zi = lfilter([1.0, -1.0], [1.0, -self.dc_r], np.asarray(block, np.float64), zi=self.dc_zi)
            block = block.astype(np.float32)
        if self.gain != 1.0: block = block * self.gain
        block = np.clip(block, -1.0, 1.0).astype(np.float32)     # the model fails outside [-1, 1]
        self.buf = np.roll(self.buf, -n); self.buf[-n:] = block
        self.t_block = t if t is not None else time.perf_counter()

    def step(self, now=None):
        """Returns: (label, confidence, trigger or None, rms_dbfs, ms)"""
        now = now if now is not None else time.perf_counter()
        self.near = None
        rms = 20 * np.log10(np.sqrt(np.mean(self.buf ** 2)) + 1e-12)
        if rms < self.gate or self.buf.max() <= 1e-4:      # too quiet: do not run the model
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
            self.near = (self.labels[i], float(sm[i]), thr)      # heard, but stayed below the threshold
        ms = (time.perf_counter() - self.t_block) * 1000   # from the arrival of the last block until now
        return self.labels[i], float(sm[i]), trig, rms, ms
