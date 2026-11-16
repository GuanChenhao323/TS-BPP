"""Relay pinned public files to SSH storage without a local dataset copy."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
import hashlib
import http.client
import json
import posixpath
import re
import shlex
import stat
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

from tools.ops.remote_exec import connect


def ensure_remote_dir(sftp, path):
    try:
        if not stat.S_ISDIR(sftp.lstat(path).st_mode):
            raise ValueError('Destination parent must be a real directory')
    except FileNotFoundError:
        ensure_remote_dir(sftp, posixpath.dirname(path))
        sftp.mkdir(path)


def remote_sha256(client, path):
    script = ('import hashlib,sys\nh=hashlib.sha256()\n'
              'with open(sys.argv[1],"rb") as f:\n'
              ' for block in iter(lambda:f.read(8388608),b""):\n'
              '  h.update(block)\nprint(h.hexdigest())\n')
    _, stdout, stderr = client.exec_command('python3 -c ' + shlex.quote(script) + ' ' + shlex.quote(path))
    value = stdout.read().decode().strip()
    if stdout.channel.recv_exit_status() or len(value) != 64:
        raise RuntimeError('Remote checksum failed: ' + path)
    return value


def relay_file(client, sftp, item, target, *, max_attempts=4):
    """item contains url, bytes and sha256; caller enforces approved root/budget."""
    ensure_remote_dir(sftp, posixpath.dirname(target))
    started = time.monotonic()
    try:
        existing = sftp.lstat(target)
    except FileNotFoundError:
        existing = None
    if existing is not None:
        if not stat.S_ISREG(existing.st_mode) or existing.st_size != item['bytes'] or remote_sha256(client, target) != item['sha256']:
            raise ValueError('Existing destination differs from pinned source')
        return {'destination': target, 'remote_sha256_verified': True, 'reused': True}
    partial = target + '.part'
    try:
        previous = sftp.lstat(partial)
        if not stat.S_ISREG(previous.st_mode):
            raise ValueError('Partial must be a regular file')
        offset = previous.st_size
    except FileNotFoundError:
        previous = None
        offset = 0
    if offset > item['bytes']:
        raise ValueError('Partial exceeds pinned source size')
    initial_offset = offset
    partial_exists = previous is not None
    attempts, interruptions = 0, []
    if max_attempts < 1:
        raise ValueError('max_attempts must be positive')
    while offset < item['bytes'] and attempts < max_attempts:
        attempts += 1
        received, report_at = offset, offset + 64 * 1024 * 1024
        headers = {'User-Agent': 'TS-BPP-data-audit/1.0'}
        if offset:
            headers['Range'] = f'bytes={offset}-'
        request = urllib.request.Request(item['url'] + f'?download=true&offset={offset}', headers=headers)
        try:
            response = urllib.request.urlopen(request, timeout=60)
        except urllib.error.HTTPError as exc:
            if exc.code not in (408, 429, 500, 502, 503, 504):
                raise
            interruptions.append({'attempt': attempts, 'offset': offset, 'reason': f'HTTP {exc.code}'})
            exc.close()
            if attempts < max_attempts:
                time.sleep(min(2 ** attempts, 8))
            continue
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            interruptions.append({'attempt': attempts, 'offset': offset, 'reason': type(exc).__name__})
            if attempts < max_attempts:
                time.sleep(min(2 ** attempts, 8))
            continue
        with response:
            if response.status != (206 if offset else 200):
                raise ValueError('Unexpected HTTP range response')
            if offset:
                content_range = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
                if not content_range or tuple(map(int, content_range.groups())) != (offset, item['bytes'] - 1, item['bytes']):
                    raise ValueError('Source resumed with an incorrect Content-Range')
            read_error = None
            # A zero-byte owned .part is also resumable. Validate HTTP before
            # creating/opening it, and never query SFTP while writes are pending.
            with sftp.open(partial, 'ab' if partial_exists else 'wx') as output:
                output.set_pipelined(True)
                while True:
                    try:
                        block = response.read(4 * 1024 * 1024)
                    except (TimeoutError, ConnectionError, http.client.IncompleteRead) as exc:
                        read_error = type(exc).__name__
                        break
                    if not block:
                        break
                    received += len(block)
                    if received > item['bytes']:
                        raise ValueError('Source exceeds approved size')
                    output.write(block)
                    if received >= report_at:
                        print(f'{posixpath.basename(target)}: {received}/{item["bytes"]} bytes', flush=True)
                        report_at += 64 * 1024 * 1024
            partial_exists = True
        # Fixed-size HTTP reads can return EOF without raising IncompleteRead.
        # Distinguish that recoverable short body from an actual full-file hash failure.
        actual = sftp.lstat(partial)
        if not stat.S_ISREG(actual.st_mode) or actual.st_size != received:
            raise ValueError('Remote partial size differs from acknowledged transfer')
        offset = actual.st_size
        if offset < item['bytes']:
            interruptions.append({'attempt': attempts, 'offset': offset,
                                  'reason': read_error or 'HTTP body ended before pinned size'})
            print(f'Incomplete HTTP transfer: {offset}/{item["bytes"]} bytes; attempt {attempts}/{max_attempts}', flush=True)
            if attempts < max_attempts:
                time.sleep(min(2 ** attempts, 8))
    if offset != item['bytes']:
        raise RuntimeError(f'Incomplete HTTP transfer after {attempts} attempts: {offset}/{item["bytes"]} bytes; partial retained for Range resume')
    if sftp.lstat(partial).st_size != item['bytes'] or remote_sha256(client, partial) != item['sha256']:
        raise ValueError('Complete remote file failed pinned size/SHA-256 verification; partial retained')
    sftp.rename(partial, target)
    print('Verified remote SHA-256: ' + target, flush=True)
    return {'destination': target, 'resumed_bytes': initial_offset, 'remote_sha256_verified': True,
            'http_attempts': attempts, 'interruptions': interruptions,
            'elapsed_seconds': time.monotonic() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    assert sum(item['bytes'] for item in plan['files']) == plan['total_bytes']
    assert plan['total_bytes'] < plan['total_storage_cap_bytes']
    record = {'purpose': plan['purpose'], 'transport': 'official HTTPS -> RAM -> SSH SFTP',
              'plan_sha256': hashlib.sha256(args.plan.read_bytes()).hexdigest(),
              'started_utc': datetime.now(timezone.utc).isoformat(), 'files': []}
    with args.out.open('x') as output:
        json.dump(record, output, indent=2)
    client = connect(Path(__file__).resolve().parents[2] / 'password.txt')
    client.get_transport().set_keepalive(30)
    try:
        with client.open_sftp() as sftp:
            for item in plan['files']:
                target = posixpath.normpath(plan['remote_root'] + '/' + item['local_relative'])
                if not target.startswith(plan['remote_root'] + '/'):
                    raise ValueError('Destination must stay within approved root')
                record['files'].append({**item, **relay_file(client, sftp, item, target)})
                args.out.write_text(json.dumps(record, indent=2) + '\n')
    finally:
        client.close()
    record['completed_utc'] = datetime.now(timezone.utc).isoformat()
    args.out.write_text(json.dumps(record, indent=2) + '\n')


if __name__ == '__main__':
    main()
