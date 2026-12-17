"""Archive/transport checks use generated non-speech fixtures, never corpus audio."""
import hashlib
import http.client
import io
import json
import tarfile
from pathlib import Path
import numpy as np
import pytest
import soundfile as sf
from tkws_demo import streaming as stream
from tkws_demo.common import digest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cutter():
    settings = json.loads((ROOT/'config/corpus_sources.json').read_text())
    return stream.load_a_cutter(ROOT/'reference/team_a_kes.py', settings['a_cutter_sha256'])


def fixture_row(cid='fixture', source='common_voice'):
    return dict(clip_id=cid, source_file='cv/clips/common_voice_tr_fixture.mp3' if source=='common_voice' else 'issai/Train/fixture.wav',
        start='0.15', end='0.55', source=source, label='dur', split='train')


def archive(path, members):
    with tarfile.open(path, 'w:gz') as tar:
        for name, blob in members:
            member=tarfile.TarInfo(name);member.size=len(blob)
            tar.addfile(member,io.BytesIO(blob))


def mp3_blob():
    raw=np.random.default_rng(83).normal(0,.03,32000).astype(np.float32)
    buf=io.BytesIO();sf.write(buf,raw,32000,format='MP3')
    return buf.getvalue()


def test_streamed_CV_crops_match_A_bytes_and_skip_unlisted_audio(tmp_path,cutter):
    blob=mp3_blob();path=tmp_path/'fixture.tar.gz'
    archive(path,[('release/tr/clips/unlisted.mp3',b'not audio'),
        ('release/tr/clips/common_voice_tr_fixture.mp3',blob),
        ('release/tail.bin',np.random.default_rng(1).bytes(1024*1024))])
    row=fixture_row();cache=stream.CutCache(tmp_path/'cut',[row],{'fixture':'same'},cutter)
    stats=stream.cut_archive(path,'common_voice',[row],cache,1024*1024)
    source=tmp_path/'source.mp3';source.write_bytes(blob)
    audio,rate=cutter.mp3_oku(source)
    expected=tmp_path/'expected.wav'
    cutter.wav_yaz(expected,cutter.bolut(audio,rate,.15,.55,'site'))
    assert cache.path(row).read_bytes()==expected.read_bytes()
    assert stats['recordings_decoded']==1 and stats['compressed_bytes_read']<path.stat().st_size
    assert not list((tmp_path/'cut').rglob('*.mp3'))
    assert not list((tmp_path/'cut').rglob('*.gz'))
    cache.db.close()


def test_ISSAI_Test_members_are_not_decoded(tmp_path,cutter):
    data=io.BytesIO();sf.write(data,np.random.default_rng(4).normal(0,.03,16000),16000,format='WAV',subtype='PCM_16')
    path=tmp_path/'fixture.tar.gz'
    archive(path,[('ISSAI/Test/fixture.wav',b'not audio'),('ISSAI/Train/fixture.wav',data.getvalue())])
    row=fixture_row(source='issai');cache=stream.CutCache(tmp_path/'cut',[row],{},cutter)
    stats=stream.cut_archive(path,'issai',[row],cache,1024*1024)
    assert stats['recordings_decoded']==1 and row['clip_id'] in cache.completed
    cache.db.close()


def test_verified_cache_skips_archive_and_recuts_corrupt_files(tmp_path,cutter):
    row=fixture_row();path=tmp_path/'fixture.tar.gz';archive(path,[('tr/clips/common_voice_tr_fixture.mp3',mp3_blob())])
    cache=stream.CutCache(tmp_path/'cut',[row],{'input':'same'},cutter)
    stream.cut_archive(path,'common_voice',[row],cache,1024*1024)
    correct=cache.path(row).read_bytes();cache.db.close()
    second=stream.CutCache(tmp_path/'cut',[row],{'input':'same'},cutter)
    assert stream.cut_archive('https://never-open.example/','common_voice',[row],second,1024)['cache_reused']
    second.path(row).write_bytes(b'corrupt');second.db.close()
    third=stream.CutCache(tmp_path/'cut',[row],{'input':'same'},cutter)
    assert not third.completed
    stream.cut_archive(path,'common_voice',[row],third,1024*1024)
    assert third.path(row).read_bytes()==correct
    third.db.close()
    with pytest.raises(ValueError,match='inputs or cutter changed'):
        stream.CutCache(tmp_path/'cut',[row],{'input':'different'},cutter)


def test_missing_or_unsafe_member_never_makes_a_crop(tmp_path,cutter):
    row=fixture_row();path=tmp_path/'fixture.tar.gz'
    archive(path,[('../../clips/common_voice_tr_fixture.mp3',mp3_blob())])
    cache=stream.CutCache(tmp_path/'cut',[row],{},cutter)
    with pytest.raises(ValueError,match='missing'):
        stream.cut_archive(path,'common_voice',[row],cache,1024*1024)
    assert not cache.path(row).exists();cache.db.close()


def test_oversized_selected_member_is_rejected_before_decode(tmp_path,cutter):
    row=fixture_row();path=tmp_path/'fixture.tar.gz'
    archive(path,[('tr/clips/common_voice_tr_fixture.mp3',b'x'*100)])
    cache=stream.CutCache(tmp_path/'cut',[row],{},cutter)
    with pytest.raises(ValueError,match='bounded regular'):
        stream.cut_archive(path,'common_voice',[row],cache,50)
    cache.db.close()


class Response(io.BytesIO):
    def __init__(self,body,status=200,headers=None,partial=False):
        super().__init__(body);self.status=status;self.headers=headers or {};self.partial=partial
    def read(self,n=-1):
        if self.partial:
            self.partial=False
            raise http.client.IncompleteRead(super().read(4),n-4)
        return super().read(n)


def test_HTTP_partial_read_resumes_exact_offset_without_auth_leak(monkeypatch):
    calls=[];responses=[Response(b'abcdefghij',headers={'Content-Length':'10','ETag':'same'},partial=True),
        Response(b'efghij',206,{'Content-Range':'bytes 4-9/10','ETag':'same'})]
    def open_request(request,**kwargs):calls.append(request);return responses.pop(0)
    monkeypatch.setattr(stream.urllib.request,'urlopen',open_request)
    reader=stream.HTTPArchiveReader('https://storage.example/private?signature=fixture',10)
    assert reader.read(8)+reader.read(8)==b'abcdefghij'
    assert reader.read(8)==b''
    assert calls[1].get_header('Range')=='bytes=4-'
    assert all(not r.has_header('Authorization') for r in calls)
    assert reader.position==10;reader.close()


@pytest.mark.parametrize('status,etag,content_range',[(200,'same',''),(206,'changed','bytes 4-9/10'),(206,'same','bytes 0-9/10')])
def test_HTTP_rejects_ignored_ranges_changed_files_and_wrong_offsets(monkeypatch,status,etag,content_range):
    responses=[Response(b'abcdefghij',headers={'Content-Length':'10','ETag':'same'},partial=True),
        Response(b'efghij',status,{'Content-Range':content_range,'ETag':etag})]
    monkeypatch.setattr(stream.urllib.request,'urlopen',lambda *a,**k:responses.pop(0))
    reader=stream.HTTPArchiveReader('https://storage.example/fixture',10)
    assert reader.read(8)==b'abcd'
    with pytest.raises(ValueError):reader.read(8)
    reader.close()


def test_MDC_metadata_is_pinned_and_credentials_not_printed(monkeypatch,capsys):
    settings={'dataset_id':'fixture','size_bytes':10,'sha256':'a'*64}
    payload={'sizeBytes':10,'checksum':'a'*64,'downloadUrl':'https://storage.example/fixture?secret=value'}
    calls=[]
    def open_request(request,**kwargs):calls.append(request);return Response(json.dumps(payload).encode())
    monkeypatch.setattr(stream,'_api_open',open_request)
    assert stream.mdc_download_info(settings,'fixture-key')['sizeBytes']==10
    assert calls[0].get_header('Authorization')=='Bearer fixture-key'
    assert 'fixture-key' not in capsys.readouterr().out
    payload['checksum']='b'*64
    with pytest.raises(ValueError,match='pinned release'):stream.mdc_download_info(settings,'fixture-key')


def test_API_redirect_cannot_forward_credentials():
    request=stream.urllib.request.Request('https://mozilladatacollective.com/api/datasets/fixture/download',
        headers={'Authorization':'Bearer fixture-key'},data=b'{}')
    with pytest.raises(stream.urllib.error.HTTPError):
        stream._NoAPIRedirect().redirect_request(request,None,302,'redirect',{},'https://other.example/')


def test_missing_key_stops_without_requesting_archive(tmp_path,monkeypatch):
    monkeypatch.delenv('MDC_API_KEY',raising=False)
    with pytest.raises(ValueError,match='configure_mdc'):
        stream.read_api_key(tmp_path/'missing')


def test_missing_selected_member_keeps_completed_crops_for_restart(tmp_path,cutter):
    one=fixture_row('one');two=fixture_row('two');two['source_file']='cv/clips/common_voice_tr_second.mp3'
    path=tmp_path/'fixture.tar.gz';archive(path,[('tr/clips/common_voice_tr_fixture.mp3',mp3_blob())])
    cache=stream.CutCache(tmp_path/'cut',[one,two],{},cutter)
    with pytest.raises(ValueError,match='missing'):
        stream.cut_archive(path,'common_voice',[one,two],cache,1024*1024)
    assert set(cache.completed)=={'one'}
    cache.write_manifest(list(one));cache.db.close()
    assert (tmp_path/'cut/manifest_kesilmis.csv').exists()


def test_complete_stream_handoff_and_cold_restart_need_no_network(tmp_path,monkeypatch):
    import shutil
    from tkws_demo.common import LABELS, write_csv, write_json
    from tkws_demo.data import read_manifest
    settings=json.loads((ROOT/'config/corpus_sources.json').read_text())
    a_root=tmp_path/'A';a_root.mkdir();shutil.copyfile(ROOT/'reference/team_a_kes.py',a_root/'kes.py')
    blob=mp3_blob();rows=[];members=[]
    for split in ['train','val']:
        for k,label in enumerate(LABELS):
            cid=f'{split}_{k}';name=f'common_voice_tr_{cid}.mp3'
            row=fixture_row(cid);row.update(source_file='cv/clips/'+name,label=label,split=split,
                speaker_id=split,group_id='',recording_id=cid,transcript=split+' '+label,
                form=label if k<3 else '',license='TECHNICAL_FIXTURE_ONLY',alt_grup='')
            rows.append(row);members.append(('release/tr/clips/'+name,blob))
    write_csv(a_root/'klip_listesi.csv',rows)
    write_json(a_root/'split_registry.json',{'complete':True,'test_speaker_ids':['reserved']})
    path=tmp_path/'fixture.tar.gz';archive(path,members)
    settings['common_voice'].update(sha256=digest(path),size_bytes=path.stat().st_size)
    first=stream.stream_corpora(a_root,tmp_path/'cut',settings,tmp_path/'missing_key',cv_archive=path)
    actual=read_manifest(first)
    assert len(actual)==10 and [r['clip_id'] for r in actual]==[r['clip_id'] for r in rows]
    assert {r['split'] for r in actual}=={'train','val'}
    assert all(float(r['start'])==0 for r in actual)
    before=first.read_bytes()
    monkeypatch.setattr(stream.urllib.request,'urlopen',lambda *a,**k:pytest.fail('No network should be needed for a complete cache.'))
    second=stream.stream_corpora(a_root,tmp_path/'cut',settings,tmp_path/'missing_key')
    assert second.read_bytes()==before
    assert json.loads((tmp_path/'cut/streaming_summary.json').read_text())['completed_clips']==10


def test_parallel_crops_are_byte_identical_to_serial_crops(tmp_path,cutter):
    rows=[];members=[];blob=mp3_blob()
    for i in range(4):
        row=fixture_row('parallel_'+str(i));name=f'common_voice_tr_{i}.mp3'
        row['source_file']='cv/clips/'+name;rows.append(row)
        members.append(('tr/clips/'+name,blob))
    path=tmp_path/'fixture.tar.gz';archive(path,members)
    serial=stream.CutCache(tmp_path/'serial',rows,{},cutter)
    parallel=stream.CutCache(tmp_path/'parallel',rows,{},cutter)
    stream.cut_archive(path,'common_voice',rows,serial,1024*1024)
    stream.cut_archive(path,'common_voice',rows,parallel,1024*1024,workers=2)
    assert all(serial.path(row).read_bytes()==parallel.path(row).read_bytes() for row in rows)
    serial.db.close();parallel.db.close()
