"""End-to-end software checks use generated non-speech fixtures only."""
import json
import numpy as np
import soundfile as sf
from tkws_demo.common import LABELS, load_config, write_csv, write_json
from tkws_demo.data import prepare
from tkws_demo.workflow import train, export
from tkws_demo.runtime import WindowClassifier


def test_v0_pipeline_preserves_shared_inference(tmp_path):
    rng=np.random.default_rng(12)
    rows=[]
    for split in ['train','val']:
        for k,label in enumerate(LABELS):
            for j in range(2):
                name=f'{split}_{k}_{j}.wav'
                signal=rng.normal(0,.02,16000).astype(np.float32)
                sf.write(tmp_path/name,signal,16000,subtype='PCM_16')
                rows.append(dict(clip_id=name,source_file=name,start=0,end=1,label=label,split=split,
                    source='common_voice',speaker_id='fixture_'+split,group_id='',recording_id=name,
                    transcript=f'{split} {label} {j}',form=label if k<3 else '',license='TECHNICAL_FIXTURE_ONLY'))
    write_csv(tmp_path/'manifest.csv',rows)
    write_json(tmp_path/'registry.json',{'complete':True,'test_speaker_ids':['excluded_fixture']})
    prepare(tmp_path/'manifest.csv',tmp_path/'registry.json',tmp_path,tmp_path/'prepared','v0')
    cfg=load_config();cfg['training'].update(seeds=[42],epochs=1,batch_size=5)
    train(tmp_path/'prepared',tmp_path/'run',cfg,'v0')
    export(tmp_path/'prepared',tmp_path/'run',tmp_path/'bundle','v0')
    classifier=WindowClassifier(tmp_path/'bundle',quantized=False)
    result=classifier.predict_window(signal)
    assert result['label']in LABELS and len(result['scores'])==5
    validation=json.loads((tmp_path/'bundle/validation.json').read_text())
    assert validation['reports']['float']['rows']==10
    calibration=json.loads((tmp_path/'bundle/calibration.json').read_text())
    assert all(x.startswith('train_')for x in calibration['clip_ids'])
    assert classifier.frontend.config==cfg['frontend']


def test_v1_real_path_TTS_quota_noise_int8_and_format_comparison(tmp_path):
    from tkws_demo.common import digest
    rng=np.random.default_rng(21);rows=[]
    for split in ['train','val']:
        for k,label in enumerate(LABELS):
            name=f'{split}_{k}.wav';sf.write(tmp_path/name,rng.normal(0,.01,16000),16000,subtype='PCM_16')
            rows.append(dict(clip_id=name,source_file=name,start=0,end=1,label=label,split=split,
                source='common_voice',speaker_id='fixture_'+split,group_id='',recording_id=name,
                transcript=f'{split} {label}',form=label if k<3 else '',license='TECHNICAL_FIXTURE_ONLY'))
    tts=[]
    for label in LABELS[:3]:
        for j in range(200):
            name=f'tts_{label}_{j}.wav';sf.write(tmp_path/name,rng.normal(0,.01,16000),16000,subtype='PCM_16')
            tts.append(dict(clip_id=name,source_file=name,start=0,end=1,label=label,split='train',source='tts',
                speaker_id='',group_id='',recording_id=name,transcript=label,form=label,license='TECHNICAL_FIXTURE_ONLY'))
    write_csv(tmp_path/'a.csv',rows);write_csv(tmp_path/'c.csv',tts)
    write_json(tmp_path/'registry.json',{'complete':True,'test_speaker_ids':['excluded_fixture']})
    prepare(tmp_path/'a.csv',tmp_path/'registry.json',tmp_path,tmp_path/'prepared','v1',tts_manifest=tmp_path/'c.csv')
    noise=tmp_path/'noise';noise.mkdir();noise_file=noise/'fixture.wav'
    sf.write(noise_file,rng.normal(0,.01,32000),16000,subtype='PCM_16')
    write_json(noise/'source.json',{'source':'speech_commands_v0.02_training_background_noise',
        'license':'TECHNICAL_FIXTURE_ONLY','sha256':{'fixture.wav':digest(noise_file)}})
    cfg=load_config();cfg['training'].update(seeds=[42],epochs=1,batch_size=32)
    train(tmp_path/'prepared',tmp_path/'run',cfg,'v1',noise)
    cost=export(tmp_path/'prepared',tmp_path/'run',tmp_path/'bundle','v1')
    assert cost['int8_weight_budget_passed']
    classifier=WindowClassifier(tmp_path/'bundle')
    result=classifier.predict_window(np.zeros(16000,np.float32))
    assert result['label']in LABELS
    comparison=json.loads((tmp_path/'bundle/validation.json').read_text())
    assert set(comparison['raw_argmax_reports'])=={'float','int8'}
    assert 'int8_at_frozen_float_thresholds'in comparison
    assert comparison['reports']['int8']['rows']==5
    assert all(x.startswith('train_')or x.startswith('tts_')for x in
               json.loads((tmp_path/'bundle/calibration.json').read_text())['clip_ids'])
    assert (tmp_path/'bundle/validation_int8_confusion.png').exists()
