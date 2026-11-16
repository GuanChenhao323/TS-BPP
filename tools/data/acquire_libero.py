"""Acquire the approved LIBERO manifest, one verified compact task at a time.

Runs on the network-connected workstation. Payload goes directly to SSH storage;
no local data copy, package install, environment change, or training is performed.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
import hashlib
import json
import posixpath
import re
import shlex
import stat
import uuid
from collections import Counter
from datetime import datetime, timezone

from tools.ops.download_probe_files import ensure_remote_dir, relay_file, remote_sha256
from tools.ops.remote_exec import connect

REMOTE_ROOT = '/data/guanchenhao/ts_bpp'
REMOTE_PYTHON = '/data/guanchenhao/envs/bpp-cu128/bin/python'
REMOTE_CONVERTER = '/home/guanchenhao/TS_BPP/tools/data/compact_libero_hdf5.py'
METADATA_RESERVE = 64 * 1024 * 1024


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def remote_python(client, script, *arguments):
    command = 'python3 -c ' + shlex.quote(script) + ''.join(' ' + shlex.quote(str(a)) for a in arguments)
    _, stdout, stderr = client.exec_command(command)
    value, error = stdout.read().decode(), stderr.read().decode()
    if stdout.channel.recv_exit_status():
        raise RuntimeError('Remote inspection failed: ' + error[-1500:])
    return json.loads(value)


def usage(client):
    return remote_python(client, '''from pathlib import Path
import json,shutil,stat
root=Path('/data/guanchenhao/ts_bpp')
counts={'data_and_required_cache':0,'staging':0,'checkpoints_logs_diagnostics':0}
for p in root.rglob('*'):
 try:
  info=p.stat()
 except FileNotFoundError:
  continue  # Concurrent training retention removed this entry; no bytes remain.
 if stat.S_ISREG(info.st_mode):
  part=p.relative_to(root).parts[0]
  category='data_and_required_cache' if part=='data' else ('staging' if part in ['staging','tmp'] else 'checkpoints_logs_diagnostics')
  counts[category]+=info.st_size
counts['total']=sum(counts.values())
counts['filesystem_free']=shutil.disk_usage(root).free
print(json.dumps(counts))
''')


def check_budget(current, limits):
    for key in limits:
        if current[key] > limits[key]:
            raise RuntimeError(f'Budget exceeded: {key} {current[key]} > {limits[key]}')


def storage_limits(plan, plan_sha256, allocation_path=None):
    """Keep dataset identity pinned when explicitly allocating authorized storage."""
    original = plan['storage_budget_bytes']
    allocation = None
    if allocation_path is not None:
        payload = allocation_path.read_bytes()
        allocation = json.loads(payload)
        if (allocation.get('schema') != 'tsbpp-storage-allocation-1'
                or allocation.get('plan_sha256') != plan_sha256):
            raise ValueError('Storage allocation must bind to the unchanged data plan')
        limits = allocation['storage_budget_bytes']
    else:
        limits = original
    categories = {'data_and_required_cache', 'staging', 'checkpoints_logs_diagnostics'}
    if (set(limits) != categories | {'total'}
            or any(type(value) is not int or value <= 0 for value in limits.values())
            or sum(limits[key] for key in categories) != limits['total']
            or limits['total'] > 400_000_000_000
            or limits['staging'] > original['staging']):
        raise ValueError('Invalid storage allocation or authorized peak budget exceeded')
    receipt = None if allocation is None else {
        'path': str(allocation_path.resolve()), 'sha256': hashlib.sha256(payload).hexdigest(),
        'record': allocation,
    }
    return limits, receipt


def regular_file(sftp, path):
    try:
        info = sftp.lstat(path)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError('Expected a regular file: ' + path)
    return info


def write_status(sftp, path, record, *, replace=True):
    """Publish complete JSON atomically; only owned status/journal paths replace."""
    temporary = path + '.new.' + uuid.uuid4().hex
    try:
        with sftp.open(temporary, 'wx') as output:
            output.write(json.dumps(record, indent=2).encode() + b'\n')
        if replace:
            sftp.posix_rename(temporary, path)
        else:
            sftp.rename(temporary, path)  # SFTP rename refuses an existing target.
    finally:
        if regular_file(sftp, temporary) is not None:
            sftp.remove(temporary)


def task_paths(item):
    digest = item['source_sha256']
    if not re.fullmatch(r'[0-9a-f]{64}', digest):
        raise ValueError('Expected a pinned lowercase source SHA-256')
    root = REMOTE_ROOT + '/data/canonical/'
    destination = posixpath.normpath(root + item['relative_path'])
    if not destination.startswith(root) or item['relative_path'].startswith('/'):
        raise ValueError('Canonical destination must remain inside the approved root')
    raw = REMOTE_ROOT + '/staging/' + digest + '.hdf5'
    stage = REMOTE_ROOT + '/staging/' + digest + '.compact.hdf5'
    return {'raw': raw, 'stage': stage, 'stage_manifest': stage + '.manifest.json',
            'commit': stage + '.commit.json', 'destination': destination,
            'manifest': destination + '.manifest.json'}


def read_record(sftp, path):
    if regular_file(sftp, path) is None:
        return None
    with sftp.open(path, 'r') as source:
        value = json.load(source)
    if not isinstance(value, dict):
        raise ValueError('Manifest must contain a JSON object: ' + path)
    return value


def verify_canonical(client, sftp, path, record, item, plan):
    """Validate the manifest contract and actual file before reuse or deletion."""
    if (not isinstance(record, dict) or record.get('status') != 'success' or record.get('verified') is not True
            or record.get('source_sha256') != item['source_sha256']
            or record.get('task_uid') != item['task_uid']
            or record.get('split') != item['split']):
        raise ValueError('Canonical manifest contract differs from this plan')
    episodes = record['episodes']
    counts = Counter(e['role'] for e in episodes)
    expected = ({'train': plan['train_demos_per_task'], 'val': plan['validation_demos_per_task']}
                if item['split'] == 'train' else {'test': record['selection']['source_demo_count']})
    if counts != expected or not episodes:
        raise ValueError('Canonical episode roles differ from this plan')
    names = [e['demo_key'] for e in episodes]
    if len(set(names)) != len(names) or any(e['episode_uid'] != item['task_uid'] + '::' + e['demo_key'] for e in episodes):
        raise ValueError('Canonical episode identities are duplicated or inconsistent')
    selection = record['selection']
    if selection['retained_demo_count'] != len(episodes):
        raise ValueError('Canonical retained demo count is inconsistent')
    for role in ('train', 'val', 'test'):
        if sorted(selection['partitions'][role]) != sorted(e['demo_key'] for e in episodes if e['role'] == role):
            raise ValueError('Canonical selection differs from its episode roles')
    canonical = record['canonical']
    info = regular_file(sftp, path)
    if info is None or not (info.st_size == record['output_bytes'] == canonical['bytes']):
        raise ValueError('Canonical bytes differ from manifest')
    digest = canonical['sha256']
    if not re.fullmatch(r'[0-9a-f]{64}', digest) or remote_sha256(client, path) != digest:
        raise ValueError('Canonical SHA-256 differs from actual file')
    return info.st_size


def remove_stage_files(sftp, paths, names, protected=()):
    """Only exact SHA-derived paths returned by task_paths may be removed."""
    allowed = {paths['raw'], paths['raw'] + '.part', paths['stage'],
               paths['stage'] + '.partial', paths['stage_manifest'], paths['commit']}
    protected = set(protected)
    protected |= {p + '.part' for p in protected}
    removed = []
    for path in names:
        if path not in allowed or not path.startswith(REMOTE_ROOT + '/staging/'):
            raise ValueError('Refusing to remove a path outside owned task staging')
        if path not in protected and regular_file(sftp, path) is not None:
            sftp.remove(path)
            removed.append(path)
    return removed


def finish_cleanup(client, sftp, paths, record, item, plan, protected=()):
    # Even crash recovery / prior-completion reuse must verify actual canonical bytes.
    verify_canonical(client, sftp, paths['destination'], record, item, plan)
    try:
        staged = read_record(sftp, paths['stage_manifest'])
    except (ValueError, UnicodeError):
        staged = {'status': 'invalid_json'}
    if staged is not None and (staged.get('status') != 'success' or staged.get('verified') is not True):
        archive_stage_manifest(sftp, paths)
    return remove_stage_files(sftp, paths, [paths['raw'], paths['raw'] + '.part',
                              paths['stage'], paths['stage'] + '.partial',
                              paths['stage_manifest'], paths['commit']], protected)


def commit_canonical(client, sftp, paths, record, item, plan, limits):
    """A successful stage manifest is the recovery journal until final publication."""
    destination_exists = regular_file(sftp, paths['destination']) is not None
    candidate = paths['destination'] if destination_exists else paths['stage']
    size = verify_canonical(client, sftp, candidate, record, item, plan)
    current = usage(client)
    check_budget(current, limits)
    final_record = {**record, 'canonical_path': paths['destination'],
                    'canonical': {**record['canonical'], 'path': paths['destination']},
                    'source_cleanup_record': 'source_deleted describes converter completion; subsequent deletions are recorded in acquisition status removed_staging'}
    metadata_bytes = len(json.dumps(final_record, indent=2).encode()) + 1
    projected = dict(current)
    projected['data_and_required_cache'] += (0 if destination_exists else size) + metadata_bytes
    projected['staging'] += metadata_bytes
    projected['total'] += metadata_bytes
    check_budget(projected, limits)
    if current['filesystem_free'] < metadata_bytes + 1000000000:
        raise RuntimeError('Insufficient disk for atomic manifest publication')
    # Complete JSON exists before HDF5 move. The original converter report remains
    # available across a crash after the move and before final manifest rename.
    write_status(sftp, paths['commit'], final_record)
    if not destination_exists:
        sftp.rename(paths['stage'], paths['destination'])
    sftp.rename(paths['commit'], paths['manifest'])
    return final_record


def recover_task(client, sftp, paths, item, plan, limits, protected=()):
    prior = read_record(sftp, paths['manifest'])
    if prior is not None:
        removed = finish_cleanup(client, sftp, paths, prior, item, plan, protected)
        return {'reused': True, 'removed_staging': removed, 'output_bytes': prior['output_bytes']}
    try:
        staged = read_record(sftp, paths['stage_manifest'])
    except (ValueError, UnicodeError):
        staged = None  # Preserved for archive after raw source verification.
    if staged is not None and staged.get('status') == 'success' and staged.get('verified') is True:
        committed = commit_canonical(client, sftp, paths, staged, item, plan, limits)
        removed = finish_cleanup(client, sftp, paths, committed, item, plan, protected)
        return {'recovered_commit': True, 'removed_staging': removed,
                'output_bytes': committed['output_bytes']}
    if regular_file(sftp, paths['destination']) is not None:
        raise ValueError('Canonical file has no verified recovery manifest; preserving it')
    return None


def select_source(sftp, item, paths, probes):
    probe = probes.get(item['source_sha256'])
    if probe is not None and regular_file(sftp, probe) is not None:
        return probe, False
    return paths['raw'], True


def archive_stage_manifest(sftp, paths):
    archived = None
    if regular_file(sftp, paths['stage_manifest']) is not None:
        directory = REMOTE_ROOT + '/audit/conversion_failures'
        ensure_remote_dir(sftp, directory)
        archived = directory + '/' + posixpath.basename(paths['stage_manifest']) + '.' + uuid.uuid4().hex
        sftp.rename(paths['stage_manifest'], archived)
    return archived


def prepare_retry(sftp, paths, source_path):
    """Call only after relay_file has SHA-verified the retained raw source."""
    if regular_file(sftp, source_path) is None:
        raise FileNotFoundError('Verified raw source must remain available for retry')
    archived = archive_stage_manifest(sftp, paths)
    remove_stage_files(sftp, paths, [paths['stage'], paths['stage'] + '.partial', paths['commit']])
    return archived


def conversion_limit(current, limits, raw_remaining=0):
    check_budget(current, limits)
    if current['checkpoints_logs_diagnostics'] + METADATA_RESERVE > limits['checkpoints_logs_diagnostics']:
        raise RuntimeError('Insufficient diagnostic budget for acquisition records')
    limit = min(limits['staging'] - current['staging'] - raw_remaining,
                limits['data_and_required_cache'] - current['data_and_required_cache'],
                limits['total'] - current['total'] - raw_remaining) - METADATA_RESERVE
    if limit <= 0 or current['filesystem_free'] < raw_remaining + limit + 1000000000:
        raise RuntimeError('Insufficient budget or free disk for the next bounded conversion')
    return limit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--limit', type=int, help='Bound this invocation; absent means all planned files')
    parser.add_argument('--probe-plan', type=Path, help='Reuse verified initial audit sources without deleting them')
    parser.add_argument('--storage-allocation', type=Path,
                        help='Explicit quota allocation bound to the unchanged data plan SHA-256')
    args = parser.parse_args()
    if not args.run_id.replace('_', '').replace('-', '').isalnum():
        parser.error('run-id must contain only letters, numbers, _ and -')
    plan_bytes = args.plan.read_bytes()
    plan = json.loads(plan_bytes)
    plan_sha256 = hashlib.sha256(plan_bytes).hexdigest()
    limits, allocation = storage_limits(plan, plan_sha256, args.storage_allocation)
    probes = {}
    if args.probe_plan:
        probe_plan = json.loads(args.probe_plan.read_text())
        probes = {p['sha256']: probe_plan['remote_root'] + '/' + p['local_relative'] for p in probe_plan['files']}
    # Alternate suites so interruptions do not silently select a single task family.
    queues = [[f for f in plan['files'] if f['suite'] == suite] for suite in ['combination', 'chain']]
    files = [q[i] for i in range(max(map(len, queues))) for q in queues if i < len(q)]
    # Pilot sources have already been downloaded and verified; inspect them first.
    files.sort(key=lambda item: item['source_sha256'] not in probes)
    if args.limit is not None:
        files = files[:args.limit]
    client = connect(Path(__file__).resolve().parents[2] / 'password.txt')
    client.get_transport().set_keepalive(30)
    lock = REMOTE_ROOT + '/staging/acquisition.lock'
    locked = False
    status_created = False
    record = {'run_id': args.run_id, 'started_utc': utc_now(), 'status': 'running',
              'plan_sha256': plan_sha256,
              'limits_bytes': limits, 'planned_this_invocation': len(files), 'completed': [],
              'scope': 'data acquisition only; no model training'}
    if allocation is not None:
        record['storage_allocation'] = allocation
        record['original_limits_bytes'] = plan['storage_budget_bytes']
    status_path = REMOTE_ROOT + '/audit/' + args.run_id + '.json'
    try:
        with client.open_sftp() as sftp:
            ensure_remote_dir(sftp, REMOTE_ROOT + '/staging')
            ensure_remote_dir(sftp, REMOTE_ROOT + '/audit')
            sftp.mkdir(lock)
            locked = True
            try:
                sftp.lstat(status_path)
            except FileNotFoundError:
                pass
            else:
                raise FileExistsError('Use a new run-id; completed canonical manifests will be reused')
            initial_usage = usage(client)
            check_budget(initial_usage, limits)
            for category in ('checkpoints_logs_diagnostics', 'total'):
                if initial_usage[category] + METADATA_RESERVE > limits[category]:
                    raise RuntimeError('Insufficient budget for acquisition status records')
            write_status(sftp, status_path, record, replace=False)
            status_created = True
            for item in files:
                record['current_task'] = item['task_uid']
                record['phase'] = 'checking_existing_artifacts'
                write_status(sftp, status_path, record)
                paths = task_paths(item)
                destination, manifest = paths['destination'], paths['manifest']
                ensure_remote_dir(sftp, posixpath.dirname(destination))
                check_budget(usage(client), limits)
                recovered = recover_task(client, sftp, paths, item, plan, limits, probes.values())
                if recovered is not None:
                    record['completed'].append({'task_uid': item['task_uid'], 'manifest': manifest, **recovered})
                    record['usage_bytes'] = usage(client)
                    check_budget(record['usage_bytes'], limits)
                    write_status(sftp, status_path, record)
                    continue
                source_path, owned_source = select_source(sftp, item, paths, probes)
                record.update(phase='relaying_or_verifying_source', current_source=source_path,
                              current_source_owned_staging=owned_source)
                write_status(sftp, status_path, record)
                if regular_file(sftp, source_path) is None:
                    # Missing probes always fall back to owned staging. Resumes reserve
                    # only missing bytes: an existing .part is already counted by usage.
                    partial = regular_file(sftp, source_path + '.part')
                    offset = partial.st_size if partial is not None else 0
                    if offset > item['source_bytes']:
                        raise ValueError('Partial exceeds pinned source size')
                    conversion_limit(usage(client), limits, item['source_bytes'] - offset)
                    if partial is not None and offset == 0 and owned_source:
                        remove_stage_files(sftp, paths, [source_path + '.part'])
                source_item = {'url': item['url'], 'bytes': item['source_bytes'], 'sha256': item['source_sha256']}
                transfer = relay_file(client, sftp, source_item, source_path)
                archived = prepare_retry(sftp, paths, source_path)
                if archived:
                    record.setdefault('archived_conversion_failures', []).append(archived)
                    write_status(sftp, status_path, record)
                output_limit = conversion_limit(usage(client), limits)
                staged_output, staged_manifest = paths['stage'], paths['stage_manifest']
                limit_script = ('import os,resource,sys\n'
                                'limit=int(sys.argv[1])\n'
                                'resource.setrlimit(resource.RLIMIT_FSIZE,(limit,limit))\n'
                                'resource.setrlimit(resource.RLIMIT_CORE,(0,0))\n'
                                'os.execv(sys.executable,[sys.executable,*sys.argv[2:]])\n')
                command = [REMOTE_PYTHON, '-c', limit_script, str(output_limit), REMOTE_CONVERTER,
                           '--source', source_path, '--out', staged_output,
                           '--manifest-out', staged_manifest, '--task-uid', item['task_uid'],
                           '--source-sha256', item['source_sha256'], '--revision', item['revision'],
                           '--split', item['split'], '--train-demos', str(plan['train_demos_per_task']),
                           '--val-demos', str(plan['validation_demos_per_task'])]
                record.update(phase='converting_and_verifying', current_output_limit_bytes=output_limit)
                write_status(sftp, status_path, record)
                print('Converting: ' + item['task_uid'], flush=True)
                _, stdout, stderr = client.exec_command(' '.join(map(shlex.quote, command)))
                text, error = stdout.read().decode(), stderr.read().decode()
                exit_code = stdout.channel.recv_exit_status()
                if exit_code:
                    raise RuntimeError('Conversion failed: ' + text[-1000:] + error[-1000:])
                record['phase'] = 'committing_verified_canonical'
                write_status(sftp, status_path, record)
                converted = commit_canonical(client, sftp, paths, read_record(sftp, staged_manifest), item, plan, limits)
                removed = finish_cleanup(client, sftp, paths, converted, item, plan, probes.values())
                size = converted['output_bytes']
                record['completed'].append({'task_uid': item['task_uid'], 'destination': destination,
                                            'manifest': manifest, 'output_bytes': size, 'transfer': transfer,
                                            'removed_staging': removed, 'probe_source_preserved': not owned_source})
                record['usage_bytes'] = usage(client)
                check_budget(record['usage_bytes'], limits)
                write_status(sftp, status_path, record)
                print(f'Committed {len(record["completed"])}/{len(files)}: {size} bytes', flush=True)
            record['status'] = 'completed_this_invocation'
            record['phase'] = 'finished'
            record['finished_utc'] = utc_now()
            write_status(sftp, status_path, record)
    except Exception as exc:
        record.update(status='stopped_with_error', error=f'{type(exc).__name__}: {exc}', finished_utc=utc_now())
        if status_created:
            with client.open_sftp() as sftp:
                write_status(sftp, status_path, record)
        raise
    finally:
        if locked:
            with client.open_sftp() as sftp:
                sftp.rmdir(lock)
        client.close()


if __name__ == '__main__':
    main()
