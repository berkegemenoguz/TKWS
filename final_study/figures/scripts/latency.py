import os, sys, time, json
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np, tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
from pathlib import Path
PKG = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PKG / 'inference'))
import tkws_infer as T
import soundfile as sf
x, sr = sf.read(PKG / 'inference' / 'calibration_dur_soyle_bekle.wav', dtype='int16')
res = {}
for kind, path in (('B0', str(PKG / 'checkpoints' / 'B0_seed43' / 'model.keras')), ('E1', str(PKG / 'checkpoints' / 'E1_seed47' / 'model.keras'))):
    model = tf.keras.models.load_model(path, compile=False)
    @tf.function(input_signature=[tf.TensorSpec([None, T.WIN], tf.int16)])
    def fwd(w):
        return model(T.logmel_tf(tf.cast(w, tf.float32) / 32768.0), training=False)
    wins = [x[s:s + T.WIN] for s in range(0, len(x) - T.WIN, T.HOP)]
    times = []
    for rep in range(3):
        for w in wins:
            t0 = time.perf_counter()
            raw = fwd(tf.constant(w[None])).numpy()
            if kind == 'E1':
                T.SCORER(raw)
            else:
                T.log_softmax64(raw)
            times.append(time.perf_counter() - t0)
    times = np.array(times[len(wins):]) * 1000      # drop first pass (tracing)
    res[kind] = (float(np.median(times)), float(np.percentile(times, 95)))
    print(kind, f'median {np.median(times):.1f} ms, p95 {np.percentile(times, 95):.1f} ms per 1-s window (frontend + model + scoring), n={len(times)}')
