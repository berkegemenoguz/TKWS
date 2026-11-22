"""Regression checks for the received A/C formats and training-only balancing."""
from collections import Counter
import csv
from pathlib import Path
import importlib.util
import numpy as np
import pytest
from tkws_demo.common import LABELS
from tkws_demo.handoff import adapt_tts
from tkws_demo.workflow import training_weights, TrainingBatches


@pytest.fixture
def c_manifest(tmp_path):
    rows = []
    for word in ['dur', 'söyle', 'bekle', 'durma', 'söyleme', 'bekleme', 'durum', 'durdur']:
        for i in range(200):
            rows.append(dict(file=f'{word}/{i}.wav', word=word,
                **{'class': 'command' if word in LABELS[:3] else 'other'}, engine='ema',
                license='Apache-2.0', voice_seed=str(i), text=word,
                asr_heard=word, tape_factor='1.0', speech_s='.5'))
    def save():
        with (tmp_path/'manifest.csv').open('w', newline='', encoding='utf-8') as f:
            w=csv.DictWriter(f, fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save()
    return tmp_path, rows, save


def test_TTS_is_train_only_with_one_EMA_voice(c_manifest):
    root, _, _ = c_manifest
    records, original, quarantine = adapt_tts(root)
    assert len(records)==len(original)==1600 and not quarantine
    assert {r['split'] for r in records}=={'train'}
    assert {r['speaker_id'] for r in records}=={''}
    assert {r['group_id'] for r in records}=={'synthetic:ema:single_voice'}
    assert Counter(r['label'] for r in records)['diğer']==1000


def test_ambiguous_Dur_comma_dur_is_quarantined(c_manifest):
    root, rows, save = c_manifest
    for r in rows[-10:]:r['asr_heard']='Dur,dur.'
    save()
    records, original, quarantine=adapt_tts(root)
    assert len(records)==1590 and len(original)==1600 and len(quarantine)==10
    assert Counter(r['form'] for r in records)['durdur']==190
    assert Counter(r['form'] for r in records)['dur']==200


def test_C_path_cannot_escape_data_root(c_manifest):
    root, rows, save=c_manifest
    rows[0]['file']='../escape.wav';save()
    with pytest.raises(ValueError,match='leaves'):adapt_tts(root)


def test_loss_balances_class_and_other_subgroups_without_validation():
    records=[dict(label=l,split='train') for l in LABELS]
    records[-2]['alt_grup']='G2'
    records += [dict(label='diğer',split='train',alt_grup='G3') for _ in range(100)]
    weights=training_weights(records)
    total={l:sum(float(w) for r,w in zip(records,weights) if r['label']==l) for l in LABELS}
    np.testing.assert_allclose(list(total.values()),len(records)/5,rtol=1e-6)
    assert np.isclose(weights[3],weights[-100:].sum(),rtol=1e-6)
    records[0]['split']='val'
    with pytest.raises(ValueError,match='training records only'):training_weights(records)


def test_partial_A_cut_does_not_start_training(tmp_path):
    from tkws_demo.common import write_csv
    spec=importlib.util.spec_from_file_location('continue_training',Path(__file__).resolve().parents[1]/'scripts/continue_training.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    original=tmp_path/'a.csv';cut=tmp_path/'cut.csv'
    write_csv(original,[dict(clip_id='a'),dict(clip_id='b')])
    write_csv(cut,[dict(clip_id='a')])
    with pytest.raises(ValueError,match='incomplete'):mod.verify_cuts(original,cut,tmp_path)


def test_explicit_defer_marker_blocks_long_training_before_loading_data(tmp_path):
    from tkws_demo.common import load_config
    from tkws_demo.workflow import train
    (tmp_path/'defer_training').write_text('Wait for GPU setup.\n')
    with pytest.raises(ValueError,match='deferred pending GPU'):
        train(tmp_path/'prepared_v0',tmp_path/'run_v0',load_config(),'v0')
    assert not (tmp_path/'run_v0').exists()
