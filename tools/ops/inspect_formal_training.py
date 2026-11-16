"""Read-only formal 13/7-epoch run inspection; no torch/pickle/GPU imports.

Terminal checksum caching is caller-owned. This module writes no files and
never starts, stops or resumes a process. A verified completion is not an
evaluation or a proof that CUDA resume reproduces uninterrupted training.
"""

import sys
from pathlib import Path

import copy
import hashlib
import json
import re

import yaml


ROOT = Path('/data/guanchenhao/ts_bpp')
VERIFIED_CACHE = {}
PROC_ROOT = Path('/proc')
EPOCHS = {'combination': 13, 'chain': 7}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_stat(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError('Missing or symlinked file: ' + str(path))
    stat = path.stat()
    return {'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def process_identity(pid, out, entrypoint, *, worker):
    """PID alone is insufficient; match exact argv and expose process birth."""
    result = {'pid': pid, 'alive': False}
    if type(pid) is not int or pid <= 0:
        return result
    process = PROC_ROOT / str(pid)
    try:
        raw = (process / 'stat').read_text()
        fields = raw[raw.rfind(')') + 2:].split()
        args = (process / 'cmdline').read_bytes().decode().rstrip('\0').split('\0')
        state = fields[0]
        result.update(state=state, start_ticks=int(fields[19]),
                      boot_id=(PROC_ROOT / 'sys/kernel/random/boot_id').read_text().strip())
        exact_out = any(args[index:index+2] == ['--out', str(out)] for index in range(len(args)-1))
        correct_mode = '--worker' in args and (('torch.distributed.run' not in args) if worker
                                               else ('torch.distributed.run' in args))
        result['alive'] = bool(state not in {'Z', 'X'} and str(entrypoint) in args
                               and exact_out and correct_mode)
    except (FileNotFoundError, ProcessLookupError):
        result['state'] = 'missing'
    # Permission/encoding errors mean unknown, not proof that it is safe to resume.
    return result


def state_identity(cfg, world):
    """Same JSON identity as frozen EpochResumeMixin, without importing torch."""
    data = copy.deepcopy(cfg)
    runtime = data.pop('training_state')
    data.pop('logging', None)
    protocol = runtime['protocol']
    data.update(training_state_protocol=protocol, world_size=world,
        resume_implementation_sha256=protocol['implementation_files']['implementation/tsbpp/epoch_resume.py'],
        native_workspace_sha256=protocol['native_workspace_sha256'])
    return fingerprint(data)


def validate_config(out, prep):
    expected = EPOCHS[prep['suite']]
    raw = (out / 'resolved_config.yaml').read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != prep['config_sha256']:
        raise ValueError('Prepared configuration SHA changed')
    cfg = yaml.safe_load(raw)
    training, runtime = cfg['training'], cfg['training_state']
    if (type(prep['formal_epochs']) is not int or prep['formal_epochs'] != expected
            or type(training['num_epochs']) is not int or training['num_epochs'] != expected
            or prep['max_train_steps'] is not None or training['max_train_steps'] is not None
            or runtime.get('stop_after_epoch') is not None
            or cfg.get('stop_after_epoch') is not None or training.get('stop_after_epoch') is not None
            or cfg.get('debug', False) is not False or training.get('debug', False) is not False
            or runtime.get('save_final') is not True):
        raise ValueError('Formal training requires all 13/7 epochs, no debug/cutoff/early stop, final state')
    world = prep['world_size']
    if type(world) is not int or not 1 <= world <= 6:
        raise ValueError('Invalid formal world size')
    return cfg, digest, expected, world


def terminal_files(out, cfg, epochs, world):
    state = out / 'training_state' / f'epoch_{epochs:06d}'
    if state.parent.is_symlink() or state.is_symlink() or not state.is_dir():
        raise ValueError('Missing published final epoch state')
    complete = state / 'complete.json'
    raw = complete.read_bytes()
    record = json.loads(raw)
    identity = state_identity(cfg, world)
    if (record['schema'] != 'tsbpp-epoch-training-state-1' or record['identity'] != identity
            or record['next_epoch'] != epochs or record['world_size'] != world
            or record['output_dir'] != str(out.resolve())
            or record['boundary'] != 'after_validation_ema_restore_and_counters'):
        raise ValueError('Final state identity, epoch, world size or output path differs')
    required = {'pytorch_model.bin', 'optimizer.bin', 'scheduler.bin', 'custom_checkpoint_0.pkl',
                'resolved_config.yaml', *(f'rng_rank_{rank}.pt' for rank in range(world)),
                *(f'random_states_{rank}.pkl' for rank in range(world))}
    if cfg['training'].get('use_ema') is True:
        required.add('custom_checkpoint_1.pkl')
    members = record['files']
    if not required <= set(members) or {p.name for p in state.iterdir()} != set(members) | {'complete.json'}:
        raise ValueError('Final state lacks required model/optimizer/EMA/RNG members or has extra members')
    stats = {str(complete): file_stat(complete)}
    for name, receipt in members.items():
        if Path(name).name != name or not re.fullmatch('[0-9a-f]{64}', receipt['sha256']):
            raise ValueError('Unsafe state filename or missing member SHA')
        stats[str(state / name)] = file_stat(state / name)
        if stats[str(state / name)]['bytes'] != receipt['bytes'] or receipt['bytes'] <= 0:
            raise ValueError('Final state member size mismatch: ' + name)
    saved_cfg = yaml.safe_load((state / 'resolved_config.yaml').read_bytes())
    if state_identity(saved_cfg, world) != identity:
        raise ValueError('State resolved config differs from prepared training identity')
    latest = out / 'checkpoints/latest.ckpt'
    if latest.parent.is_symlink():
        raise ValueError('Inference checkpoint directory is a symlink')
    stats[str(latest)] = file_stat(latest)
    if stats[str(latest)]['bytes'] <= 0:
        raise ValueError('Final inference checkpoint is empty')
    return state, record, latest, stats, hashlib.sha256(raw).hexdigest()


def inspect_one(out, prep, cache):
    cfg, config_sha, epochs, world = validate_config(out, prep)
    entries = [name for name in cfg['training_state']['protocol']['implementation_files']
               if Path(name).name == 'train_bpp_formal.py']
    if len(entries) != 1 or Path(entries[0]).is_absolute() or '..' in Path(entries[0]).parts:
        raise ValueError('Require one recorded formal training entry')
    entry = Path(prep['source_root']) / entries[0]
    result = {'run_id': out.name, 'out': str(out), 'status': 'prepared', 'world_size': world,
              'expected_epochs': epochs, 'config_sha256': config_sha, 'progress': [],
              'launcher_alive': False, 'workers_alive': False, 'worker_processes': [],
              'completion_validated': False, 'verification_fingerprint': None}
    launch_path = out / 'launch.json'
    launch = json.loads(launch_path.read_text()) if launch_path.is_file() else None
    if launch:
        result['launcher_process'] = process_identity(launch.get('launcher_pid'), out, entry, worker=False)
        result['launcher_alive'] = result['launcher_process']['alive']
    paths = sorted(out.glob('progress.rank*.json'))
    ranks = {}
    for path in paths:
        record = json.loads(path.read_text())
        rank = record['rank']
        if (type(rank) is not int or rank not in range(world) or rank in ranks
                or path.name != f'progress.rank{rank}.json' or record['world_size'] != world
                or record['formal_epochs'] != epochs or record['max_train_steps'] is not None
                or record['config_sha256'] != config_sha):
            raise ValueError('Progress identity differs from prepared formal run')
        ranks[rank] = record
        process = process_identity(record['pid'], out, entry, worker=True)
        previous = cache.get(out.name, {})
        old_progress = next((row for row in previous.get('progress', []) if row.get('rank') == rank), {})
        old_process = next((row for row in previous.get('worker_processes', []) if row.get('rank') == rank), {})
        if (process['alive'] and old_progress.get('pid') == record['pid']
                and old_progress.get('started_utc') == record.get('started_utc')
                and old_process.get('start_ticks') is not None
                and (old_process.get('start_ticks'), old_process.get('boot_id'))
                    != (process['start_ticks'], process['boot_id'])):
            process.update(alive=False, identity_error='PID reused without a new rank progress attempt')
        process['rank'] = rank
        result['worker_processes'].append(process)
    result['progress'] = [ranks[rank] for rank in sorted(ranks)]
    result['workers_alive'] = len(ranks) == world and all(p['alive'] for p in result['worker_processes'])
    # Inference/state publication can be quiet between forward hooks. Expose its
    # bounded metadata activity, never hash large live/partial files.
    state_root = out / 'training_state'
    activity = []
    if state_root.is_dir():
        for directory in sorted(state_root.iterdir()):
            if directory.is_dir() and not directory.is_symlink():
                for member in sorted(directory.iterdir()):
                    if member.is_file() and not member.is_symlink():
                        stat = member.stat()
                        activity.append([directory.name, member.name, stat.st_size, stat.st_mtime_ns])
    result['progress_signature'] = fingerprint({'ranks': [
        {key: row.get(key) for key in ('rank', 'status', 'completed_epochs', 'gradient_steps', 'global_step')}
        for row in result['progress']], 'processes': [
            {key: p.get(key) for key in ('rank', 'pid', 'alive', 'start_ticks', 'boot_id')}
            for p in result['worker_processes']], 'state_activity': activity})
    if not launch and not ranks:
        return result
    if any(row.get('status') == 'failed' for row in ranks.values()):
        result.update(status='failed', error='A formal training rank reported failure')
        return result
    all_complete = len(ranks) == world and all(row.get('status') == 'complete'
        and row.get('completed_epochs') == epochs for row in ranks.values())
    if all_complete:
        if result['launcher_alive'] or any(p['alive'] for p in result['worker_processes']):
            result['status'] = 'finishing'
            return result
        state, record, latest, stats, complete_sha = terminal_files(out, cfg, epochs, world)
        digest = fingerprint({'config_sha256': config_sha, 'complete_sha256': complete_sha, 'files': stats})
        previous = cache.get(out.name, {})
        cached = (previous.get('verification_fingerprint') == digest
                  and previous.get('completion_validated') is True
                  and isinstance(previous.get('inference_sha256'), str))
        if not cached:
            for name, receipt in record['files'].items():
                if sha(state / name) != receipt['sha256']:
                    raise ValueError('Final state member SHA mismatch: ' + name)
            inference_sha = sha(latest)
            # Ensure no publisher or external write raced the terminal scan.
            if any(file_stat(Path(path)) != value for path, value in stats.items()) or sha(state / 'complete.json') != complete_sha:
                raise ValueError('Terminal files changed during full checksum validation')
            cache[out.name] = {'completion_validated': True, 'verification_fingerprint': digest,
                               'inference_sha256': inference_sha, 'state_identity': record['identity']}
        result.update(status='complete', completion_validated=True, verification_fingerprint=digest,
                      verification_cache_hit=cached, final_state=str(state), latest_checkpoint=str(latest),
                      inference_sha256=cache[out.name]['inference_sha256'])
        return result
    disappeared = [p for p in result['worker_processes']
                   if not p['alive'] and ranks[p['rank']].get('status') != 'complete']
    if disappeared or (not result['launcher_alive'] and len(ranks) < world):
        result.update(status='failed', error='Training process identity is absent before verified completion')
    elif any(row.get('status') == 'complete' and row.get('completed_epochs') != epochs for row in ranks.values()):
        result.update(status='failed', error='Rank claimed completion before the full epoch count')
    else:
        result['status'] = 'running'
    return result


def inspect_runs(root: Path, verified_cache: dict) -> dict:
    results = {}
    for path in sorted((Path(root) / 'runs').glob('*/preparation.json')):
        out = path.parent
        try:
            if out.is_symlink() or path.is_symlink():
                raise ValueError('Run/preparation symlinks are not accepted')
            prep = json.loads(path.read_text())
            if prep.get('suite') not in EPOCHS:
                continue
            results[out.name] = inspect_one(out, prep, verified_cache)
        except Exception as exc:
            results[out.name] = {'run_id': out.name, 'out': str(out), 'status': 'invalid',
                'world_size': None, 'expected_epochs': None, 'progress': [], 'launcher_alive': False,
                'workers_alive': False, 'completion_validated': False, 'verification_fingerprint': None,
                'progress_signature': fingerprint({'error': f'{type(exc).__name__}: {exc}'}),
                'error': f'{type(exc).__name__}: {exc}'}
    return results


if __name__ == '__main__':
    print(json.dumps(inspect_runs(ROOT, VERIFIED_CACHE)))
