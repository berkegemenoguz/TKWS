#!/usr/bin/env python3
"""Run the existing Part B training functions on the verified prepared inputs."""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.local/matplotlib'))
from tkws_demo.common import config_digest, digest, load_config, write_json


def verify_job(root):
    root = Path(root).resolve()
    manifest = json.loads((root / 'GPU_JOB_MANIFEST.json').read_text())
    for name, expected in manifest['files_sha256'].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or digest(path) != expected:
            raise ValueError('GPU input/code checksum mismatch: ' + name)
    cfg = load_config(root / 'config/demo.json')
    if config_digest(cfg) != manifest['config_sha256']:
        raise ValueError('The frozen model/training config changed.')
    if cfg['training']['seeds'] != [42, 43, 44] or cfg['training']['epochs'] != 60:
        raise ValueError('The prescribed seeds/epoch limit changed.')
    for stage in ['v0', 'v1']:
        prepared = root / 'inputs' / ('prepared_' + stage)
        audit = json.loads((prepared / 'audit.json').read_text())
        if audit != manifest['prepared_audits'][stage]:
            raise ValueError('Prepared split/provenance differs from the local handoff.')
        if audit['audio_sha256'] != digest(prepared / 'audio.npz') or audit['records_sha256'] != digest(prepared / 'records.json'):
            raise ValueError('Prepared PCM or row metadata changed.')
    return cfg, manifest


def require_gpu(root):
    import numpy as np
    import tensorflow as tf
    if tf.__version__ != '2.20.0' or np.__version__ != '2.2.6':
        raise ValueError('Install the pinned requirements first; TensorFlow 2.20.0 and NumPy 2.2.6 are required.')
    devices = tf.config.list_physical_devices('GPU')
    if not devices:
        raise ValueError('No GPU is assigned. Select a GPU runtime in Colab; CPU training is not started.')
    if tf.keras.mixed_precision.global_policy().name != 'float32':
        raise ValueError('The original float32 training precision must be retained.')
    for device in devices:
        tf.config.experimental.set_memory_growth(device, True)
    info = {'tensorflow': tf.__version__, 'numpy': np.__version__, 'python': sys.version,
        'platform': platform.platform(), 'GPU_devices': [str(d) for d in devices],
        'GPU_details': [tf.config.experimental.get_device_details(d) for d in devices],
        'precision': 'float32', 'purpose': 'Same B model and data; execution hardware only.'}
    write_json(Path(root) / 'outputs/execution_environment.json', info)
    return tf


def benchmark(root, cfg):
    import numpy as np
    import tensorflow as tf
    from tkws_demo.frontend import LogMelFrontend
    from tkws_demo.model import build_model
    from tkws_demo.workflow import TrainingBatches
    rng = np.random.default_rng(123)
    pcm = rng.normal(0, .03, (32, 16000)).astype(np.float32)
    with tf.device('/CPU:0'):
        reference = LogMelFrontend(cfg['frontend'])(pcm)
    with tf.device('/GPU:0'):
        frontend = LogMelFrontend(cfg['frontend'])
        actual = frontend(pcm)
    np.testing.assert_allclose(actual, reference, rtol=3e-5, atol=3e-5)
    model = build_model(frontend.shape, cfg, 42)
    if 'GPU' not in model.variables[0].handle.device:
        raise ValueError('Model variables were not placed on the GPU.')
    data = TrainingBatches(pcm, np.arange(32) % 5, frontend, cfg, 42,
        noise=[rng.normal(0, .01, 32000).astype(np.float32)])
    for _ in range(2):
        model.train_on_batch(*data[0])
    times = []
    for _ in range(10):
        start = time.perf_counter()
        model.train_on_batch(*data[0])
        times.append(time.perf_counter() - start)
    report = {'purpose': 'Generated non-speech throughput/parity check, not recognition quality.',
        'frontend_CPU_GPU_max_abs_difference': float(np.max(np.abs(actual-reference))),
        'frontend_parity_passed': True, 'mean_augmented_batch_seconds': float(np.mean(times)),
        'model_variable_device': model.variables[0].handle.device,
        'no_diagnostic_weights_saved': True}
    write_json(root / 'outputs/GPU_throughput.json', report)
    print(json.dumps(report, indent=2))


def run_stage(root, cfg, stage):
    from tkws_demo.workflow import train, export
    prepared = root / 'inputs' / ('prepared_' + stage)
    run, bundle = root / 'outputs/runs' / stage, root / 'outputs/models' / stage
    if (run / 'selection.json').exists():
        saved = json.loads((run / 'selection.json').read_text())
        if saved['config_sha256'] != config_digest(cfg) or saved['data_audit'] != json.loads((prepared/'audit.json').read_text()):
            raise ValueError('Existing complete run has different config or inputs.')
    else:
        train(prepared, run, cfg, stage, root / 'data/noise' if stage == 'v1' else None)
    if (bundle / 'bundle.json').exists():
        meta = json.loads((bundle / 'bundle.json').read_text())
        if meta['selection'] != json.loads((run/'selection.json').read_text()) or not (bundle/'validation.json').exists():
            raise ValueError('Existing export is incomplete or belongs to a different run.')
        if any(digest(bundle/name) != sha for name, sha in meta['model_sha256'].items()):
            raise ValueError('Existing exported model checksum mismatch.')
    else:
        export(prepared, run, bundle, stage)
    print(json.dumps({'stage': stage, 'acceptance': json.loads((bundle/'bundle.json').read_text())['acceptance_status']}))


def pack_results(root):
    from zipfile import ZipFile, ZIP_DEFLATED
    summary = {}
    for stage in ['v0', 'v1']:
        bundle = root / 'outputs/models' / stage
        if not (bundle/'validation.json').exists():
            raise ValueError('Both genuine model bundles are required before final packing.')
        summary[stage] = {'bundle': json.loads((bundle/'bundle.json').read_text()),
            'cost': json.loads((bundle/'cost.json').read_text()),
            'validation': json.loads((bundle/'validation.json').read_text())}
    write_json(root / 'outputs/final_summary.json', summary)
    archive = root / 'TKWS_B_GPU_Results.zip'
    with ZipFile(archive, 'w', ZIP_DEFLATED) as z:
        for directory in ['outputs', 'tkws_demo', 'config', 'licenses']:
            for p in sorted((root / directory).rglob('*')):
                if p.is_file() and '__pycache__' not in p.parts:
                    z.write(p, p.relative_to(root))
        z.write(root/'GPU_JOB_MANIFEST.json', 'GPU_JOB_MANIFEST.json')
    print('Results ready: ' + str(archive))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['verify', 'benchmark', 'train', 'pack'])
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--stage', choices=['v0', 'v1'])
    args = p.parse_args()
    root = args.root.resolve()
    cfg, manifest = verify_job(root)
    if args.command == 'verify':
        print(json.dumps({'state':'verified','v0_rows':manifest['prepared_audits']['v0']['rows'],
            'v1_rows':manifest['prepared_audits']['v1']['rows'],'config_sha256':config_digest(cfg)}))
    elif args.command == 'pack':
        pack_results(root)
    else:
        require_gpu(root)
        if args.command == 'benchmark':
            benchmark(root, cfg)
        else:
            if not args.stage:
                p.error('--stage is required for train')
            run_stage(root, cfg, args.stage)
