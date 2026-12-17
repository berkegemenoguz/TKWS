"""GPU handoff checks cover identity, tampering and CPU-fallback prevention."""
import importlib.util
import json
from pathlib import Path
import pytest
from tkws_demo.common import config_digest, digest, load_config, write_json

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('gpu_job', ROOT/'scripts/gpu_job.py')
gpu_job = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpu_job)


@pytest.fixture
def job(tmp_path):
    cfg=load_config(ROOT/'config/demo.json');write_json(tmp_path/'config/demo.json',cfg)
    audits={}
    for stage in ['v0','v1']:
        p=tmp_path/'inputs'/('prepared_'+stage);p.mkdir(parents=True)
        (p/'audio.npz').write_bytes(b'NON_SPEECH_CHECKSUM_FIXTURE')
        (p/'records.json').write_text('[]\n')
        a={'stage':stage,'rows':0,'audio_sha256':digest(p/'audio.npz'),'records_sha256':digest(p/'records.json')}
        write_json(p/'audit.json',a);audits[stage]=a
    hashes={p.relative_to(tmp_path).as_posix():digest(p) for p in tmp_path.rglob('*')if p.is_file()}
    write_json(tmp_path/'GPU_JOB_MANIFEST.json',{'files_sha256':hashes,'config_sha256':config_digest(cfg),'prepared_audits':audits})
    return tmp_path


def test_GPU_job_preserves_the_frozen_configuration(job):
    cfg,manifest=gpu_job.verify_job(job)
    assert cfg['training']['seeds']==[42,43,44]
    assert manifest['config_sha256']==config_digest(cfg)


def test_GPU_job_rejects_changed_PCM_before_training(job):
    (job/'inputs/prepared_v1/audio.npz').write_bytes(b'changed')
    with pytest.raises(ValueError,match='checksum mismatch'):gpu_job.verify_job(job)


def test_GPU_job_rejects_paths_outside_the_job(job):
    p=job/'GPU_JOB_MANIFEST.json';m=json.loads(p.read_text());m['files_sha256']['../outside']='fake';write_json(p,m)
    with pytest.raises(ValueError,match='checksum mismatch'):gpu_job.verify_job(job)


def test_GPU_job_does_not_silently_fall_back_to_CPU(tmp_path,monkeypatch):
    import tensorflow as tf
    monkeypatch.setattr(tf.config,'list_physical_devices',lambda kind:[])
    with pytest.raises(ValueError,match='CPU training is not started'):gpu_job.require_gpu(tmp_path)
    assert not (tmp_path/'outputs').exists()
