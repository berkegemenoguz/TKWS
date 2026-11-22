#!/usr/bin/env python3
"""Cut A's corpus automatically, then run the existing v0/v1 B workflow."""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '1')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tkws_demo.common import config_digest, digest, load_config, write_csv
from tkws_demo.data import read_manifest, prepare
from tkws_demo.handoff import audit_received, adapt_tts
from tkws_demo.streaming import stream_corpora


def storage_plan(rows, tts_count):
    cuts = sum(round((float(r['end']) - float(r['start'])) * 16000) * 2 + 44 for r in rows)
    prepared = (len(rows) * 2 + tts_count) * 16000 * 4
    return {'assigned_corpus_clips': len(rows), 'accepted_TTS_clips': tts_count,
        'estimated_cropped_WAV_bytes': cuts, 'prepared_v0_v1_float32_PCM_bytes_before_compression': prepared,
        'recommended_free_bytes': int(cuts + prepared * 1.1 + 512 * 1024**2),
        'full_archives_saved_bytes': 0,
        'scope': 'Planning allowance for cropped WAVs, prepared PCM, small models/logs. Existing Python dependencies and source TTS are separate. Network transfer can still approach both full archives.'}


def verify_cuts(original, cut_manifest, audio_root):
    """Require every assigned crop; A's cutter can otherwise exit with partial output."""
    expected = {r['clip_id']: r for r in read_manifest(original)}
    actual = read_manifest(cut_manifest)
    if len(actual) != len(expected) or {r['clip_id'] for r in actual} != set(expected):
        raise ValueError('A cutting output is incomplete. Inspect kes_ozet.json and rerun the same cutter.')
    for row in actual:
        source = expected[row['clip_id']]
        for key in ['label', 'split', 'source', 'speaker_id', 'group_id', 'recording_id', 'transcript', 'form', 'license', 'alt_grup']:
            if row[key] != source[key]:
                raise ValueError(f"Cut metadata changed: {row['clip_id']} / {key}")
        path = Path(audio_root) / row['source_file']
        if not path.resolve().is_relative_to(Path(audio_root).resolve()) or not path.is_file():
            raise ValueError('A cut audio is missing or outside the local audio directory.')
    return actual


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--a-root', type=Path, required=True)
    p.add_argument('--c-root', type=Path, required=True)
    p.add_argument('--key-file', type=Path, default=ROOT / '.local/mdc_api_key', help='Local MDC key, or use MDC_API_KEY environment variable. The value is never logged.')
    p.add_argument('--issai-source', help='Existing local ISSAI archive/directory; otherwise stream A’s specified public URL.')
    p.add_argument('--work', type=Path, default=ROOT / '.local/team_training')
    p.add_argument('--models-out', type=Path, default=ROOT / 'models')
    a = p.parse_args()
    a.a_root, a.c_root, a.work = [v.resolve() for v in [a.a_root, a.c_root, a.work]]
    audit = audit_received(a.a_root, a.c_root, a.work / 'input_audit')
    if audit['C']['technical_violations']:
        raise ValueError('C input not ready. See input_audit/received_handoff_audit.json. No transfer or training started.')
    settings = json.loads((ROOT / 'config/corpus_sources.json').read_text())
    plan = storage_plan(read_manifest(a.a_root / 'klip_listesi.csv'), audit['C']['accepted_training_rows'])
    from tkws_demo.common import write_json
    write_json(a.work / 'storage_plan.json', plan)
    if shutil.disk_usage(a.work).free < plan['recommended_free_bytes']:
        raise ValueError(f"Approximately {plan['recommended_free_bytes']/1024**3:.1f} GiB of free workspace is required, including prepared training data. No archive is saved.")
    cut = a.work / 'cut'; audio_root = cut / 'audio'
    manifest = stream_corpora(a.a_root, cut, settings, a.key_file, issai_source=a.issai_source)
    verify_cuts(a.a_root / 'klip_listesi.csv', manifest, audio_root)
    tts, _, _ = adapt_tts(a.c_root / 'demo_tts', absolute=True)
    tts_manifest = a.work / 'tts_manifest_local.csv'
    write_csv(tts_manifest, tts)
    cfg = load_config(ROOT / 'config/demo.json')
    from tkws_demo.workflow import train, export, load_prepared
    for stage in ['v0', 'v1']:
        prepared, run = a.work / ('prepared_' + stage), a.work / ('run_' + stage)
        if (prepared / 'audit.json').exists():
            _, _, saved = load_prepared(prepared, stage)
            expected = {'manifest_sha256': digest(manifest),
                'registry_sha256': digest(a.a_root / 'split_registry.json'),
                'tts_manifest_sha256': digest(tts_manifest) if stage == 'v1' else None}
            if any(saved[k] != v for k, v in expected.items()):
                raise ValueError('Prepared inputs changed; use a fresh --work directory.')
        else:
            prepare(manifest, a.a_root / 'split_registry.json', audio_root, prepared, stage,
                    tts_manifest=tts_manifest if stage == 'v1' else None)
        selection = run / 'selection.json'
        if selection.exists():
            s = json.loads(selection.read_text())
            data_audit = json.loads((prepared / 'audit.json').read_text())
            if s['config_sha256'] != config_digest(cfg) or s['data_audit'] != data_audit:
                raise ValueError('Existing training run differs from current inputs; use a fresh --work directory.')
        else:
            train(prepared, run, cfg, stage, ROOT / 'data/noise' if stage == 'v1' else None)
        bundle = a.models_out / stage
        if bundle.exists():
            meta = json.loads((bundle / 'bundle.json').read_text())
            if meta['selection'] != json.loads(selection.read_text()) or not (bundle / 'validation.json').exists():
                raise ValueError('Existing bundle differs or is incomplete; use a fresh --models-out directory.')
            if any(digest(bundle / name) != checksum for name, checksum in meta['model_sha256'].items()):
                raise ValueError('Existing exported model hash mismatch.')
        else:
            export(prepared, run, bundle, stage)
    print('v0/v1 training and validation exports completed. Inspect acceptance flags before live handoff.')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(str(e))
