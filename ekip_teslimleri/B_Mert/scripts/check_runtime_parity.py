#!/usr/bin/env python3
"""Compare D's prescribed LiteRT runtime with the Week 4 TensorFlow runtime."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
import sys,json,time,importlib.metadata
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import tensorflow as tf
from ai_edge_litert.interpreter import Interpreter as LiteRTInterpreter
from tkws_demo.common import load_config,write_json,config_digest,digest,LABELS
from tkws_demo.frontend import LogMelFrontend
from tkws_demo.runtime import WindowClassifier


def run():
    root=Path('.local/technical_smoke');cfg=load_config();f=LogMelFrontend(cfg['frontend'])
    pcm=np.random.default_rng(99).normal(0,.01,16000).astype(np.float32);x=f(pcm)[None]
    differences={}
    for tag in ['float','int8']:
        path=root/f'structure_{tag}.tflite';values=[]
        for factory in [tf.lite.Interpreter,LiteRTInterpreter]:
            it=factory(model_path=str(path),num_threads=1);it.allocate_tensors()
            inp=it.get_input_details()[0];out=it.get_output_details()[0];sample=x
            if inp['dtype']==np.int8:
                scale,zero=inp['quantization'];sample=np.clip(np.rint(sample/scale+zero),-128,127).astype(np.int8)
            it.set_tensor(inp['index'],sample);it.invoke();p=it.get_tensor(out['index']).astype(np.float32)
            if out['dtype']==np.int8:
                scale,zero=out['quantization'];p=(p-zero)*scale
            values.append(p)
        difference=float(np.max(np.abs(values[0]-values[1])));assert difference<=1e-5
        differences[tag]=difference
    write_json(root/'bundle.json',{'config':cfg,'config_sha256':config_digest(cfg),'float_model':'structure_float.tflite',
        'int8_model':'structure_int8.tflite','model_sha256':{p.name:digest(p)for p in root.glob('*.tflite')}})
    write_json(root/'thresholds.json',{'thresholds':dict.fromkeys(LABELS[:3],.5)})
    classifier=WindowClassifier(root)
    for _ in range(5):classifier.predict_window(pcm)
    times=[]
    for _ in range(30):
        start=time.perf_counter();classifier.predict_window(pcm);times.append(1000*(time.perf_counter()-start))
    write_json('results/runtime_parity.json',{'purpose':'non_speech_technical_fixture_only',
        'tensorflow':tf.__version__,'ai_edge_litert':importlib.metadata.version('ai-edge-litert'),
        'max_probability_difference':differences,'samples_timed':len(times),
        'pc_component_mean_ms':float(np.mean(times)),'pc_component_p95_ms':float(np.quantile(times,.95)),
        'timing_scope':'One shared log-mel frontend plus int8 classifier call on this PC, after five warmups. Excludes microphone, rolling-window wait, smoothing, cooldown and GUI; not live-demo or board latency.'})
    print('LiteRT and TensorFlow structural-runtime parity passed.')


if __name__=='__main__':run()
