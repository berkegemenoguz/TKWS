"""Meaningful guards for data leakage, feature parity and threshold behavior."""
from copy import deepcopy
import numpy as np
import pytest
from tkws_demo.common import load_config, LABELS
from tkws_demo.data import validate_records, contains_held_out, read_manifest, load_segment
from tkws_demo.frontend import LogMelFrontend
from tkws_demo.metrics import calibrate, decisions, classification_report
from tkws_demo.workflow import TrainingBatches


@pytest.fixture
def rows():
    return [dict(clip_id=f"{split}_{k}", source_file=f"{split}_{k}.wav", start="0", end="1",
                 label=label, split=split, source="common_voice", speaker_id=split,
                 group_id="", recording_id=f"{split}_{k}", transcript=f"{split} {label}",
                 form=label if k<3 else "", license="CC0")
            for split in ["train", "val"] for k,label in enumerate(LABELS)]


@pytest.fixture
def registry():
    return {"complete":True,"test_speaker_ids":["reserved"],"test_recording_ids":["test.wav"],"test_sentences":[]}


def test_valid_manifest_and_unknown_speaker_honesty(rows, registry):
    assert validate_records(rows,registry,"v0")["rows"]==10
    rows[0].update(source="issai",speaker_id="",group_id="issai-train")
    assert "not fully" in validate_records(rows,registry,"v0")["speaker_independence"]


@pytest.mark.parametrize("change", [
    {"split":"test"}, {"speaker_id":"reserved"}, {"recording_id":"test.wav"},
    {"transcript":"lütfen DURUN"}, {"label":"dur", "form":"dursana"},
    {"source":"tts","split":"val"}, {"speaker_id":"val"},
])
def test_rejects_leakage_before_loading_audio(rows,registry,change):
    rows[0].update(change)
    with pytest.raises(ValueError):validate_records(rows,registry,"v0")


@pytest.mark.parametrize("text", ["DURUN!", "bekleyiniz", "lütfen söyler misiniz", "duruver", "başlayabilir misin"])
def test_held_out_families_and_source_sentence(text):
    assert contains_held_out(text)


@pytest.mark.parametrize("text", ["dur", "durma", "durum", "durdur", "söylüyor", "bekleme"])
def test_allowed_bare_and_other_forms(text):
    assert not contains_held_out(text)


def test_incomplete_registry_blocks_real_preparation(rows):
    with pytest.raises(ValueError, match="not complete"):validate_records(rows,{"complete":False},"v0")


def test_v1_requires_C_quota(rows, registry):
    with pytest.raises(ValueError,match="200"):validate_records(rows,registry,"v1")


def test_manifest_aliases(tmp_path):
    p=tmp_path/"a.csv"
    p.write_text("klip_id,kaynak_dosya,başlangıç,bitiş,etiket,ayrım\na,x.wav,0,1,other,doğrulama\n",encoding="utf-8")
    row=read_manifest(p)[0]
    assert row["clip_id"]=="a" and row["label"]=="diğer" and row["split"]=="val"


def test_frontend_matches_independent_numpy_stft():
    cfg=load_config();f=LogMelFrontend(cfg["frontend"])
    x=np.random.default_rng(8).normal(0,.03,16000).astype(np.float32)
    actual=f(x)
    frames=np.stack([x[i:i+400] for i in range(0,15601,160)])
    hann=(.5-.5*np.cos(2*np.pi*np.arange(400)/400)).astype(np.float32)
    power=np.abs(np.fft.rfft(frames*hann,n=512,axis=1))**2
    expected=np.log(np.maximum(power@np.asarray(f.mel),cfg["frontend"]["log_floor"]))
    np.testing.assert_allclose(actual[...,0],expected,rtol=3e-5,atol=3e-5)
    assert actual.shape==(98,40,1)
    np.testing.assert_allclose(f(np.stack([x,x]))[0],actual,rtol=1e-6,atol=1e-6)


def test_silence_finite_and_pcm_contract():
    f=LogMelFrontend(load_config()["frontend"])
    assert np.isfinite(f(np.zeros(16000,np.float32))).all()
    with pytest.raises(ValueError):f(np.zeros(15999,np.float32))
    with pytest.raises(Exception):f(np.full(16000,32767,np.float32))


def test_resampling_and_word_centering(tmp_path):
    import soundfile as sf
    path=tmp_path/"short.wav";sf.write(path,np.ones(4000,np.float32)*.2,8000,subtype="PCM_16")
    row={"source_file":"short.wav","start":"0","end":".5","label":"dur","source":"common_voice","clip_id":"x"}
    x=load_segment(row,tmp_path)
    assert x.shape==(16000,) and np.all(x[:3000]==0) and np.all(x[-3000:]==0)
    row["end"]=".05"
    with pytest.raises(ValueError,match="0.10"):load_segment(row,tmp_path)


def test_total_other_false_accept_budget_and_explicit_failure():
    y=np.repeat(np.arange(5),10)
    p=np.full((50,5),.05,np.float32)
    p[np.arange(50),y]=.8
    for i in range(30,40):p[i]=[.7,.1,.1,.05,.05]
    result=calibrate(y,p,.1,.8)
    predictions=decisions(p,result["thresholds"])
    assert np.mean(predictions[y==3]<3)<=.1
    assert result["acceptance_targets_met"]
    bad=np.tile([.01,.01,.01,.96,.01],(50,1))
    assert not calibrate(y,bad)["acceptance_targets_met"]


def test_metrics_distinguish_other_FA_from_silence_FA():
    r=classification_report(np.array([0,1,2,3,4]),np.array([0,1,2,0,4]))
    assert r["other_false_accept_rate"]==1 and r["silence_false_accept_rate"]==0


def test_training_augmentation_has_no_side_effects():
    cfg=load_config();f=LogMelFrontend(cfg["frontend"])
    x=np.random.default_rng(8).normal(0,.05,(5,16000)).astype(np.float32)
    before=x.copy();b=TrainingBatches(x,np.arange(5),f,cfg,42)
    a,_=b[0];a2,_=b[0]
    np.testing.assert_array_equal(a,a2)
    np.testing.assert_array_equal(x,before)
    assert np.isfinite(a).all() and a.shape==(5,98,40,1)


def test_ISSAI_proxy_group_is_not_primary_validation_speaker(rows):
    from tkws_demo.workflow import validation_mask
    records=rows+deepcopy(rows[5:])
    for r in records[10:]:r.update(source='issai',speaker_id='',group_id='issai_dev')
    arrays={'split':np.array([r['split']for r in records]),'y':np.array([LABELS.index(r['label'])for r in records])}
    mask=validation_mask(arrays,records)
    assert mask.sum()==5 and not mask[10:].any()


def test_v1_rejects_unassigned_TTS_words(rows,registry):
    rows[0].update(source='tts',label='diğer',transcript='açıverin',form='açıverin')
    with pytest.raises(ValueError,match='assigned'):validate_records(rows,registry,'v1')


def test_threshold_dynamic_program_matches_brute_force():
    import itertools
    rng=np.random.default_rng(11);y=np.repeat(np.arange(5),4);p=rng.dirichlet(np.ones(5),20)
    result=calibrate(y,p,.25,.8)
    choices=[np.unique(np.r_[0,p[p.argmax(1)==k,k],1.000001])for k in range(3)]
    best=0
    for values in itertools.product(*choices):
        pred=decisions(p,dict(zip(LABELS[:3],values)))
        if np.mean(pred[y==3]<3)<=.25:
            best=max(best,np.mean([np.mean(pred[y==k]==k)for k in range(3)]))
    assert np.isclose(result['validation_report']['mean_command_recall'],best)
