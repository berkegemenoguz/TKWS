"""Read only A-listed utterances from archives, retaining crops rather than archives."""
import hashlib
import http.client
import importlib.util
import io
import json
import multiprocessing
import os
import re
import sqlite3
import tarfile
import time
import urllib.error
import urllib.request
from collections import defaultdict
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path, PurePosixPath
import numpy as np
import soundfile as sf
from .common import digest, write_csv, write_json
from .data import read_manifest, validate_records

API_BASE = 'https://mozilladatacollective.com/api'


class _NoAPIRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, new_url):
        raise urllib.error.HTTPError(request.full_url, code, 'MDC API redirect refused', headers, fp)


def _api_open(request, timeout):
    return urllib.request.build_opener(_NoAPIRedirect()).open(request, timeout=timeout)


def read_api_key(key_file):
    value = os.environ.get('MDC_API_KEY', '').strip()
    if not value and Path(key_file).is_file():
        value = Path(key_file).read_text(encoding='utf-8').strip()
    if not value or '\n' in value or '\r' in value:
        raise ValueError('MDC access is not configured. Run python scripts/configure_mdc.py first. Do not paste the key into chat.')
    return value


def mdc_download_info(settings, key):
    """Request a storage URL through the official API; never log the key or URL."""
    dataset_id = settings['dataset_id']
    if not re.fullmatch(r'[a-z0-9]+', dataset_id):
        raise ValueError('Invalid pinned MDC dataset ID.')
    request = urllib.request.Request(f'{API_BASE}/datasets/{dataset_id}/download',
        data=b'{}', method='POST', headers={'Authorization': 'Bearer ' + key,
        'Content-Type': 'application/json', 'User-Agent': 'tkws-b-stream/1'})
    try:
        with _api_open(request, timeout=30) as response:
            payload = response.read(1024 * 1024 + 1)
    except urllib.error.HTTPError as e:
        messages = {401: 'MDC key is missing or invalid.',
            402: 'MDC reports payment required; no purchase was made.',
            403: 'Open the pinned dataset page in your own MDC account and complete its access requirements.',
            429: 'MDC download quota/rate limit reached; retry later.'}
        raise ValueError(messages.get(e.code, f'MDC download request failed with HTTP {e.code}.')) from None
    except (OSError, http.client.HTTPException):
        raise ValueError('MDC connection failed. No archive was saved.') from None
    if len(payload) > 1024 * 1024:
        raise ValueError('Unexpectedly large MDC API response.')
    data = json.loads(payload)
    if int(data.get('sizeBytes', -1)) != settings['size_bytes'] or data.get('checksum', '').lower() != settings['sha256']:
        raise ValueError('MDC archive metadata differs from A’s pinned release. Stop and check the team source record.')
    if not data.get('downloadUrl', '').startswith('https://'):
        raise ValueError('MDC did not return an HTTPS storage URL.')
    return data


class HTTPArchiveReader:
    """Bounded HTTP reads with verified byte-range reconnects and no disk cache."""
    def __init__(self, url, expected_size=None, refresh=None):
        self.url, self.expected_size, self.refresh = url, expected_size, refresh
        self.position, self.response, self.validator = 0, None, None
        self.reconnections = 0

    def close(self):
        if self.response is not None:
            self.response.close()
            self.response = None

    def _open(self):
        headers = {'Accept-Encoding': 'identity', 'User-Agent': 'tkws-b-stream/1'}
        if self.position:
            headers['Range'] = f'bytes={self.position}-'
            if self.validator:
                headers['If-Range'] = self.validator
        request = urllib.request.Request(self.url, headers=headers)
        try:
            response = urllib.request.urlopen(request, timeout=45)
        except urllib.error.HTTPError as e:
            if e.code in {401, 403} and self.refresh:
                self.url = self.refresh()
                request = urllib.request.Request(self.url, headers=headers)
                try:
                    response = urllib.request.urlopen(request, timeout=45)
                except (OSError, http.client.HTTPException):
                    raise ValueError('Storage access expired or was denied. Re-run after checking MDC access.') from None
            else:
                raise ValueError(f'Archive storage returned HTTP {e.code}; no URL or key was logged.') from None
        status = response.status
        validator = response.headers.get('ETag') or response.headers.get('Last-Modified')
        if self.validator and validator != self.validator:
            response.close()
            raise ValueError('Archive changed during transfer; refusing to join different byte streams.')
        if self.position:
            match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
            if not self.validator or status != 206 or not match or int(match[1]) != self.position:
                response.close()
                raise ValueError('Server cannot safely resume this stream. Re-run; completed crops will be reused.')
            total = int(match[3])
            if self.expected_size is not None and total != self.expected_size:
                response.close()
                raise ValueError('Archive size changed during resume.')
            self.reconnections += 1
        else:
            if status != 200 or response.headers.get('Content-Encoding', 'identity') != 'identity':
                response.close()
                raise ValueError('Unexpected archive HTTP response encoding/status.')
            length = response.headers.get('Content-Length')
            if length and self.expected_size is not None and int(length) != self.expected_size:
                response.close()
                raise ValueError('Archive size differs from the pinned source.')
            if length:
                self.expected_size = int(length)
            self.validator = validator
        self.response = response

    def read(self, size):
        if size < 0 or size > 1024 * 1024:
            raise ValueError('Archive reads must be bounded to at most one MiB.')
        if size == 0:
            return b''
        for attempt in range(4):
            try:
                if self.response is None:
                    self._open()
                try:
                    block = self.response.read(size)
                except http.client.IncompleteRead as e:
                    block = e.partial
                    self.close()
                if block:
                    self.position += len(block)
                    return block
                if self.expected_size is None or self.position == self.expected_size:
                    return b''
                self.close()
            except (OSError, http.client.HTTPException):
                self.close()
            if attempt < 3:
                time.sleep(attempt + 1)
        raise ValueError('Archive stream was interrupted repeatedly. Re-run to reuse completed crops.')


@contextmanager
def archive_stream(source, expected_size=None, refresh=None):
    if str(source).startswith('https://'):
        stream = HTTPArchiveReader(str(source), expected_size, refresh)
    else:
        stream = Path(source).open('rb')
    try:
        yield stream
    finally:
        stream.close()


def load_a_cutter(path, expected_sha256):
    if digest(path) != expected_sha256:
        raise ValueError('A cutting script changed; review the team update before reusing cached crops.')
    spec = importlib.util.spec_from_file_location('tkws_a_cutter', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def member_key(name, corpus):
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts:
        return None
    if corpus == 'common_voice' and path.parent.name == 'clips':
        return 'cv/clips/' + path.name
    if corpus == 'issai' and path.parent.name in {'Train', 'Dev'} and path.suffix == '.wav':
        return 'issai/' + path.parent.name + '/' + path.name
    return None


def _render_recording(cutter, root, rows, audio, rate):
    result = []
    for row in rows:
        wave = cutter.bolut(audio, rate, float(row['start']), float(row['end']), 'site')
        if not len(wave) or not np.isfinite(wave).all():
            raise ValueError(f"Invalid crop for {row['clip_id']}.")
        path = Path(root) / 'audio' / cutter.KLASOR[row['label']] / (row['clip_id'] + '.wav')
        temporary = path.with_suffix('.wav.part')
        cutter.wav_yaz(temporary, wave)
        os.replace(temporary, path)
        result.append((row['clip_id'], digest(path), len(wave)))
    return result


def _decode_recording(blob, corpus, cutter):
    if corpus == 'common_voice':
        with sf.SoundFile(io.BytesIO(blob)) as f:
            if len(f) > f.samplerate * 120:
                raise ValueError('Selected source utterance exceeds the two-minute limit.')
            audio, rate = f.read(dtype='float32', always_2d=True).mean(axis=1), f.samplerate
    else:
        audio, rate = cutter.wav_bayttan(blob)
        if len(audio) > rate * 120:
            raise ValueError('Selected source utterance exceeds the two-minute limit.')
    return audio, rate


def _init_crop_worker(cutter_path, cutter_hash):
    global _WORKER_CUTTER
    _WORKER_CUTTER = load_a_cutter(cutter_path, cutter_hash)


def _crop_member(blob, corpus, rows, root):
    audio, rate = _decode_recording(blob, corpus, _WORKER_CUTTER)
    return _render_recording(_WORKER_CUTTER, root, rows, audio, rate)


class CutCache:
    """Register atomic crop writes and verify them before reuse after interruption."""
    def __init__(self, root, rows, fingerprint, cutter):
        self.root, self.rows, self.cutter = Path(root), rows, cutter
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / 'cut_index.sqlite3')
        self.db.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT)')
        self.db.execute('CREATE TABLE IF NOT EXISTS clips (id TEXT PRIMARY KEY, sha256 TEXT, frames INTEGER)')
        previous = self.db.execute('SELECT value FROM metadata WHERE key="fingerprint"').fetchone()
        value = json.dumps(fingerprint, sort_keys=True)
        if previous and previous[0] != value:
            self.db.close()
            raise ValueError('Cached crop inputs or cutter changed; use a fresh --work directory.')
        self.db.execute('INSERT OR IGNORE INTO metadata VALUES ("fingerprint", ?)', (value,))
        self.db.commit()
        known = {cid: (sha, frames) for cid, sha, frames in self.db.execute('SELECT * FROM clips')}
        self.completed = {}
        for row in rows:
            old, path = known.get(row['clip_id']), self.path(row)
            if old and path.is_file() and digest(path) == old[0]:
                self.completed[row['clip_id']] = old[1]

    def path(self, row):
        cid = row['clip_id']
        if not re.fullmatch(r'[\w.-]+', cid) or cid in {'.', '..'}:
            raise ValueError('Invalid A clip ID for a local crop path.')
        return self.root / 'audio' / self.cutter.KLASOR[row['label']] / (cid + '.wav')

    def save_recording(self, rows, audio, rate):
        pending = [r for r in rows if r['clip_id'] not in self.completed]
        self.register(_render_recording(self.cutter, self.root, pending, audio, rate))

    def register(self, new):
        with self.db:
            self.db.executemany('INSERT OR REPLACE INTO clips VALUES (?, ?, ?)', new)
        self.completed.update({cid: frames for cid, _, frames in new})

    def write_manifest(self, fields):
        result = []
        for row in self.rows:
            if row['clip_id'] not in self.completed:
                continue
            copy = dict(row)
            copy.update(source_file=str(self.path(row).relative_to(self.root / 'audio')),
                start=0, end=round(self.completed[row['clip_id']] / 16000, 4),
                ozgun_kaynak=row['source_file'], ozgun_bas=row['start'], ozgun_bit=row['end'])
            result.append(copy)
        target = self.root / 'manifest_kesilmis.csv'
        write_csv(target.with_suffix('.csv.part'), result, fields + ['ozgun_kaynak', 'ozgun_bas', 'ozgun_bit'])
        os.replace(target.with_suffix('.csv.part'), target)


def cut_archive(source, corpus, rows, cache, max_member_bytes, expected_size=None, refresh=None, workers=1):
    pending = defaultdict(list)
    for row in rows:
        if row['source'] == corpus and row['clip_id'] not in cache.completed:
            pending[row['source_file']].append(row)
    needed = len(pending)
    if not pending:
        return {'recordings_needed': 0, 'recordings_decoded': 0, 'compressed_bytes_read': 0, 'cache_reused': True}
    if source and not str(source).startswith('https://') and Path(source).is_dir():
        for key, assigned in pending.items():
            relative = key[len('issai/'):] if corpus == 'issai' else key[len('cv/'):]
            path = Path(source) / relative
            if path.stat().st_size > max_member_bytes:
                raise ValueError('Selected source file exceeds the bounded member limit.')
            if corpus == 'issai':
                audio, rate = cache.cutter.wav_bayttan(path.read_bytes())
            else:
                audio, rate = sf.read(path, dtype='float32', always_2d=True)
                audio = audio.mean(axis=1)
            cache.save_recording(assigned, audio, rate)
        return {'recordings_needed': needed, 'recordings_decoded': needed,
            'compressed_bytes_read': 0, 'existing_local_sources_used': True}
    with archive_stream(source, expected_size, refresh) as stream:
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
            initializer=_init_crop_worker, initargs=(cache.cutter.__file__, digest(cache.cutter.__file__))) if workers > 1 else None
        futures, completed_recordings = set(), 0
        def collect(done):
            nonlocal completed_recordings
            for future in done:
                cache.register(future.result())
                futures.remove(future)
                completed_recordings += 1
                if completed_recordings % 250 == 0:
                    print(f'{corpus}: {completed_recordings}/{needed} required recordings cropped', flush=True)
        try:
          with tarfile.open(fileobj=stream, mode='r|gz') as tar:
            while pending:
                member = tar.next()
                tar.members.clear()
                if member is None:
                    break
                key = member_key(member.name, corpus)
                if key not in pending:
                    continue
                if not member.isfile() or member.size <= 0 or member.size > max_member_bytes:
                    raise ValueError('A selected archive member is not a bounded regular audio file.')
                blob = tar.extractfile(member).read(max_member_bytes + 1)
                if len(blob) != member.size:
                    raise ValueError('Selected archive member is truncated.')
                assigned = pending.pop(key)
                if pool:
                    futures.add(pool.submit(_crop_member, blob, corpus, assigned, cache.root))
                    if len(futures) >= workers * 2:
                        done, _ = wait(futures, return_when=FIRST_COMPLETED)
                        collect(done)
                else:
                    audio, rate = _decode_recording(blob, corpus, cache.cutter)
                    cache.save_recording(assigned, audio, rate)
                    completed_recordings += 1
                    if completed_recordings % 250 == 0:
                        print(f'{corpus}: {completed_recordings}/{needed} required recordings cropped', flush=True)
            if futures:
                done, _ = wait(futures)
                collect(done)
        finally:
            if pool:
                pool.shutdown(wait=True, cancel_futures=True)
        read_bytes = stream.position if isinstance(stream, HTTPArchiveReader) else stream.tell()
    if pending:
        raise ValueError(f'{corpus}: archive ended with {len(pending)} assigned recordings missing. No training started.')
    return {'recordings_needed': needed, 'recordings_decoded': needed,
        'compressed_bytes_read': read_bytes, 'archive_saved_to_disk': False,
        'crop_workers': workers,
        'full_archive_checksum_verified': False}


def stream_corpora(a_root, output, settings, key_file, cv_archive=None, issai_source=None):
    """Apply the same A cutter to the assigned rows only, with no full extraction."""
    a_root, output = Path(a_root), Path(output)
    manifest, registry_path = a_root / 'klip_listesi.csv', a_root / 'split_registry.json'
    validate_records(read_manifest(manifest), json.loads(registry_path.read_text()), 'v0')
    with manifest.open(encoding='utf-8-sig', newline='') as f:
        import csv
        reader = csv.DictReader(f)
        rows, fields = list(reader), reader.fieldnames
    cutter = load_a_cutter(a_root / 'kes.py', settings['a_cutter_sha256'])
    fingerprint = {'manifest': digest(manifest), 'registry': digest(registry_path),
        'cutter': settings['a_cutter_sha256'], 'settings': settings, 'chain': 'site'}
    cache = CutCache(output, rows, fingerprint, cutter)
    stats = {}
    try:
        cv_pending = any(r['source'] == 'common_voice' and r['clip_id'] not in cache.completed for r in rows)
        if cv_pending and not cv_archive:
            key = read_api_key(key_file)
            info = mdc_download_info(settings['common_voice'], key)
            cv_archive = info['downloadUrl']
            refresh = lambda: mdc_download_info(settings['common_voice'], key)['downloadUrl']
        else:
            refresh = None
        if cv_archive and not str(cv_archive).startswith('https://') and digest(cv_archive) != settings['common_voice']['sha256']:
            raise ValueError('Local CV archive differs from A’s pinned release.')
        stats['common_voice'] = cut_archive(cv_archive, 'common_voice', rows, cache,
            settings['maximum_member_bytes'], settings['common_voice']['size_bytes'], refresh, workers=4)
        stats['issai'] = cut_archive(issai_source or settings['issai']['url'], 'issai', rows, cache,
            settings['maximum_member_bytes'], settings['issai']['size_bytes'], workers=4)
        if len(cache.completed) != len(rows):
            raise ValueError('Incomplete cut cache. Training is blocked.')
    finally:
        cache.write_manifest(fields)
        cache.db.close()
        write_json(output / 'streaming_summary.json', {'corpora': stats, 'completed_clips': len(cache.completed),
            'assigned_clips': len(rows), 'archives_saved_to_disk': False,
            'mode': 'A site chain; only assigned source recordings decoded; original archives not retained.'})
    return output / 'manifest_kesilmis.csv'
