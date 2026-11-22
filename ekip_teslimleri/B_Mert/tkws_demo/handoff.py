"""Import the received A/C handoffs into the existing B data contract."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np
import soundfile as sf
from .common import COMMANDS, digest, write_csv, write_json
from .data import ALIASES, contains_held_out, normalize, read_manifest, validate_records

WORDS = set(COMMANDS) | {'durma', 'söyleme', 'bekleme', 'durum', 'durdur'}


def adapt_tts(root, absolute=False):
    """Keep every accepted C clip in training, preserving engine and voice lineage."""
    root = Path(root).resolve()
    with (root / 'manifest.csv').open(encoding='utf-8-sig', newline='') as f:
        original = list(csv.DictReader(f))
    records, seen, quarantine = [], set(), []
    for r in original:
        relative = Path(r['file'])
        resolved = (root / relative).resolve()
        if relative.is_absolute() or not resolved.is_relative_to(root):
            raise ValueError('TTS path leaves the supplied data directory.')
        word, engine = r['word'], r['engine']
        if word not in WORDS or engine not in {'ema', 'freya'}:
            raise ValueError('Unexpected C vocabulary or synthesis engine.')
        if r['license'] != 'Apache-2.0':
            raise ValueError('Voice license differs from the received C handoff.')
        if normalize(r['text']) != word or contains_held_out(r['text']):
            raise ValueError('Requested text disagrees with C vocabulary.')
        if (r['class'] == 'command') != (word in COMMANDS):
            raise ValueError('C class and word disagree.')
        if r['class'] not in {'command', 'other'} or not r['voice_seed']:
            raise ValueError('C class or voice seed is missing.')
        if relative.as_posix() in seen:
            raise ValueError('Duplicate path in C manifest.')
        seen.add(relative.as_posix())
        if normalize(r['asr_heard']) != word or contains_held_out(r['asr_heard']):
            quarantine.append({'file': r['file'], 'word': word, 'asr_heard': r['asr_heard'],
                'reason': 'ASR text is ambiguous or differs from the requested word; manual review required.'})
            continue
        voice = f"freya:{r['voice_seed']}" if engine == 'freya' else 'ema:single_voice'
        record = {k: '' for k in ALIASES}
        record.update(clip_id='tts_' + relative.with_suffix('').as_posix().replace('/', '_'),
            source_file=str(resolved) if absolute else 'tts/' + relative.as_posix(),
            start='0', end='1', label=word if word in COMMANDS else 'diğer',
            split='train', source='tts', group_id='synthetic:' + voice,
            recording_id=f"tts:{engine}:{r['voice_seed']}:{word}:{normalize(r['text'])}",
            transcript=r['text'], form=word, license=r['license'],
            alt_grup=('G2' if word in {'durma', 'söyleme', 'bekleme'} else 'G4a_' + word)
                     if word not in COMMANDS else '')
        records.append(record)
    counts = Counter(r['word'] for r in original)
    if set(counts) != WORDS or any(counts[w] != 200 for w in WORDS):
        raise ValueError('The delivered C set must contain 200 clips for each of eight words.')
    if any(sum(r['form'] == word for r in records) < 200 for word in COMMANDS):
        raise ValueError('Accepted TTS has fewer than 200 clips for a command.')
    return records, original, quarantine


def audit_received(a_root, c_root, output, cv_root=None):
    """Check actual files and metadata without opening reserved test audio."""
    a_root, c_root, output = Path(a_root), Path(c_root), Path(output)
    records = read_manifest(a_root / 'klip_listesi.csv')
    registry = json.loads((a_root / 'split_registry.json').read_text(encoding='utf-8'))
    a_audit = validate_records(records, registry, 'v0')
    tts, original, quarantine = adapt_tts(c_root / 'demo_tts')
    combined = validate_records(records + tts, registry, 'v1')
    audio_rows, hashes, violations = [], {}, []
    for source in original:
        p = c_root / 'demo_tts' / source['file']
        try:
            x, sr = sf.read(p, dtype='float32', always_2d=True)
            info = sf.info(p)
            valid = sr == 16000 and x.shape == (16000, 1) and info.subtype == 'PCM_16'
            valid = valid and bool(np.isfinite(x).all()) and bool(np.any(x != 0))
            if not valid:
                violations.append(source['file'] + ': invalid WAV format or empty signal')
            h = digest(p)
            if h in hashes and hashes[h] != source['word']:
                violations.append(source['file'] + ': identical audio with conflicting words')
            hashes[h] = source['word']
            audio_rows.append({'file': source['file'], 'word': source['word'],
                'engine': source['engine'], 'voice_seed': source['voice_seed'],
                'rate': sr, 'channels': info.channels, 'frames': info.frames,
                'subtype': info.subtype, 'peak': float(np.max(np.abs(x))),
                'rms': float(np.sqrt(np.mean(x*x))), 'sha256': h, 'valid': valid})
        except (OSError, RuntimeError) as e:
            violations.append(source['file'] + ': ' + str(e))
    with (c_root / 'yoklama_v2.csv').open(encoding='utf-8-sig', newline='') as f:
        review = list(csv.DictReader(f))
    lookup = {r['file']: r for r in original}
    if any(r['source_file'] not in lookup or lookup[r['source_file']]['word'] != r['expected_word'] for r in review):
        violations.append('Listening review references an unknown or mismatched clip.')
    calibration = sf.info(c_root / 'calibration_dur_soyle_bekle.wav')
    if (calibration.samplerate, calibration.channels, calibration.subtype) != (16000, 1, 'PCM_16'):
        violations.append('D calibration WAV has unexpected format.')
    cv_files = sorted({r['source_file'][len('cv/'):] for r in records if r['source'] == 'common_voice'})
    cv_found = sum((Path(cv_root) / p).is_file() for p in cv_files) if cv_root else 0
    words = Counter(r['word'] for r in original)
    reported_bad = sum(r['ok (1=correct, 0=broken/wrong)'] != '1' for r in review)
    audit = {
        'date': '2026-10-29', 'state': 'metadata_integrated_audio_training_pending',
        'A': a_audit, 'combined_v1_metadata': combined,
        'C': {'delivered_rows': len(original), 'accepted_training_rows': len(tts),
            'quarantined_rows': len(quarantine), 'quarantine_note': 'ASR ambiguity is not proof of a wrong pronunciation. Source files are unchanged.',
            'counts_by_word': dict(words), 'accepted_counts_by_word': dict(Counter(r['form'] for r in tts)),
            'valid_wavs': sum(r['valid'] for r in audio_rows),
            'technical_violations': violations, 'unique_wav_hashes': len(hashes),
            'reported_engine_licenses': sorted({r['license'] for r in original}),
            'engine_counts': dict(Counter(r['engine'] for r in original)),
            'freya_voice_seeds': len({r['voice_seed'] for r in original if r['engine'] == 'freya'}),
            'ema_voice_identity': 'One voice; different seeds are not independent speakers.',
            'listening_review': {'reported_listener': 'Caner Asilioglu', 'clips': len(review),
                'reported_invalid': reported_bad, 'under_5_percent': reported_bad / len(review) < .05,
                'scope': 'C supplied the listening marks; B checked file references and WAV properties, not pronunciation.'},
            'split': 'All accepted rows train only. Quarantined clips are excluded; no TTS validation or test.',
            'calibration_seconds': calibration.duration,
            'reproduction': 'Scripts supplied; GPU tools, model weights and reused original-cache directories are external dependencies.'},
        'corpus_audio': {'cv_unique_source_files_required': len(cv_files), 'cv_found': cv_found,
            'cv_missing': len(cv_files) - cv_found, 'ISSAI': 'Not supplied locally; A cutter supports local archive or its specified public stream.'},
        'blockers': ['Authorized local Common Voice 27.0 Turkish audio is missing.' if cv_found != len(cv_files) else 'Common Voice files found; cutting remains to be checked.',
            'Corpus cutting, training, validation and real float/int8 export have not run.'],
        'team_decisions_pending': [
            'A reports two held-out-reading speakers retained in train/val as a pending exception. Metadata checks cannot approve this research-split decision.',
            'A proposes mel upper_hz 7500; existing B value 7600 is retained until one shared frontend value is recorded.'],
        'unchanged': ['DS-CNN architecture and class order', 'A-assigned partitions',
            'TTS training-only rule', 'real-speaker-only primary validation', 'recall and other false-accept criteria'],
        'source_sha256': {'A_manifest': digest(a_root/'klip_listesi.csv'), 'A_registry': digest(a_root/'split_registry.json'),
            'C_manifest': digest(c_root/'demo_tts/manifest.csv'), 'C_review': digest(c_root/'yoklama_v2.csv')},
        'real_v0_checkpoint': False, 'real_v1_checkpoint': False, 'real_validation_metrics': None}
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'tts_audio_checks.csv', audio_rows)
    write_csv(output / 'tts_manifest.csv', tts)
    write_csv(output / 'tts_quarantine.csv', quarantine, ['file', 'word', 'asr_heard', 'reason'])
    write_json(output / 'received_handoff_audit.json', audit)
    return audit
