"""Content identities plus stat-validated reuse. No implicit full-dataset scans."""
from __future__ import annotations
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
from tools.training.config import digest, require


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''): h.update(block)
    return h.hexdigest()


def read(path): return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)


def stamp(path):
    s = Path(path).stat()
    return dict(inode=s.st_ino, bytes=s.st_size, mtime_ns=s.st_mtime_ns, ctime_ns=s.st_ctime_ns)


@contextmanager
def exclusive(path, blocking=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        try: fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError: raise RuntimeError(f'Already in use: {path}') from None
        try: yield
        finally: fcntl.flock(stream, fcntl.LOCK_UN)


class Cache:
    def __init__(self, root):
        self.root = Path(root)
        self.hits = self.hashes = 0

    def verify_file(self, path, expected):
        path = Path(path).resolve()
        key = digest([str(path), expected]); record = self.root/'files'/f'{key}.json'
        before = stamp(path)
        if record.exists():
            saved = read(record)
            if saved.get('sha256') == expected and saved.get('stamp') == before:
                self.hits += 1
                return expected
        actual = sha(path); self.hashes += 1
        require(before == stamp(path), f'File changed while hashing: {path}')
        require(actual == expected, f'Asset content differs: {path}; expected {expected}, got {actual}')
        write(record, dict(path=str(path), sha256=actual, stamp=before))
        return actual

    def import_fingerprints(self, run, dataset_id):
        run = Path(run); receipt = read(run/'asset_preflight.json'); fp = run/'current_data_fingerprints.json'
        require(receipt['status'] == 'passed', 'Source asset stage did not pass')
        require(receipt['config_sha256'] == sha(run/'resolved_config.yaml'), 'Source asset receipt/config mismatch')
        require(sha(fp) == receipt['current_fingerprints_sha256'], 'Source fingerprint receipt changed')
        # Preserve original scan time BEFORE copying anything to the cache.
        cutoff = fp.stat().st_mtime_ns
        rows = read(fp)['files']; verified = []
        require(len(rows) == receipt['checked_files'] and len({r['path'] for r in rows}) == len(rows), 'Incomplete/duplicate fingerprint members')
        for row in rows:
            path = Path(row['path']).resolve(); now = stamp(path)
            require(now['bytes'] == row['bytes'] and max(now['mtime_ns'], now['ctime_ns']) <= cutoff,
                    f'Data changed after the original scan: {path}; explicitly re-audit this asset')
            verified.append(dict(path=str(path), sha256=row['sha256'], stamp=now))
        content_id = digest([(r['path'], r['sha256']) for r in verified])
        target = self.root/'datasets'/f'{dataset_id}.json'
        record = dict(schema=1, id=dataset_id, content_id=content_id, files=verified,
                      origin_run=str(run), origin_fingerprint_sha256=sha(fp), original_scan_time_ns=cutoff,
                      comparison_limit=receipt.get('comparison_limit'), historical_exception=receipt.get('historical_exception'))
        with exclusive(target.with_suffix('.lock')):
            if target.exists(): require(read(target)['content_id'] == content_id, 'Dataset ID already registered with different content')
            write(target, record)
            for row in verified:
                key = digest([row['path'], row['sha256']]); write(self.root/'files'/f'{key}.json', row)
        return record

    def dataset(self, dataset_id):
        path = self.root/'datasets'/f'{dataset_id}.json'
        require(path.is_file(), f'Dataset {dataset_id} is not registered. Run train.sh import-checks CONFIG --from-run RUN; no automatic TB scan.')
        record = read(path)
        require(record['content_id'] == digest([(r['path'],r['sha256']) for r in record['files']]), 'Dataset cache manifest changed')
        for row in record['files']:
            current=stamp(row['path'])
            require(current==row['stamp'], f"Dataset metadata changed: {row['path']}; run train.sh audit CONFIG to revalidate changed files")
            self.hits+=1
        return record

    def get(self, kind, key):
        path = self.root/kind/f'{key}.json'
        if not path.exists(): return None
        record = read(path)
        require(record.get('key') == key and record.get('status') == 'passed', f'Invalid cache receipt: {path}')
        payload = record['payload']
        require(digest(payload) == record['payload_sha256'], f'Cache receipt content changed: {path}')
        return payload

    def put(self, kind, key, payload):
        write(self.root/kind/f'{key}.json', dict(schema=1,key=key,status='passed',payload=payload,
                                                payload_sha256=digest(payload), recorded_time=time.time()))
