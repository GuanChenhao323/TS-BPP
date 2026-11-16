#!/usr/bin/env python3
"""Check the archived v11.2/B experiment lock. This command never launches a job.

Default: check the reference artifacts. Optional checks inspect a prepared run,
its frozen source, external input files, runtime versions, or completed evaluation.
Unlisted config changes and unregistered variants fail closed.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import re
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCK = ROOT / 'docs/design/experiment_lock_20261030.json'


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def load(path):
    path = Path(path)
    if path.suffix == '.json':
        return json.loads(path.read_text())
    try:
        import yaml
    except ImportError:
        # macOS has Ruby/Psych; the training environment already has PyYAML.
        command = ['ruby', '-ryaml', '-rjson', '-e',
                   'puts JSON.generate(YAML.safe_load(File.read(ARGV[0]), aliases: true))', str(path)]
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        return json.loads(result.stdout)
    return yaml.safe_load(path.read_text())


def get(value, keys):
    for key in keys:
        value = value[key]
    return value


def set_value(value, keys, replacement):
    for key in keys[:-1]:
        value = value.setdefault(key, {})
    value[keys[-1]] = replacement


def remove(value, keys):
    for key in keys[:-1]:
        if not isinstance(value, dict) or key not in value:
            return
        value = value[key]
    if isinstance(value, dict):
        value.pop(keys[-1], None)


def differences(expected, actual, prefix=''):
    if isinstance(expected, dict) and isinstance(actual, dict):
        result = []
        for key in sorted(set(expected) | set(actual)):
            name = prefix + '/' + str(key)
            if key not in expected or key not in actual:
                result.append(name + ': added or missing')
            else:
                result.extend(differences(expected[key], actual[key], name))
        return result
    # Comparing full list values also locks episode order and data selection.
    if expected != actual or isinstance(expected, bool) != isinstance(actual, bool):
        return [prefix + ': value changed']
    return []


def pairing(trials_dir):
    rows = []
    for path in sorted(Path(trials_dir).glob('*/*.json')):
        record = load(path)
        rows.append({key: record[key] for key in
                     ('task_uid', 'init_index', 'prompt_episode_uid', 'prompt_index')})
    rows.sort(key=lambda row: (row['task_uid'], row['init_index'], row['prompt_episode_uid']))
    payload = json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()
    unique = {(row['task_uid'], row['init_index'], row['prompt_episode_uid']) for row in rows}
    return len(rows), len(unique), hashlib.sha256(payload).hexdigest()


def registered_sources(baseline_files, variant):
    """Apply explicitly registered relocations without dropping any source entry."""
    moves = variant.get('source_path_overrides', {})
    if not isinstance(moves, dict):
        raise ValueError('Source path overrides must be a mapping')
    destinations = set()
    for old, new in moves.items():
        if (not isinstance(old, str) or not isinstance(new, str)
                or any(not p.startswith('tools/') or '..' in Path(p).parts
                       or str(Path(p)) != p for p in (old, new))):
            raise ValueError('Source relocations must stay within tools/')
        if old not in baseline_files or new in baseline_files or new in destinations:
            raise ValueError('Source relocation is missing or collides: ' + old)
        if new not in variant['source_sha256_overrides']:
            raise ValueError('Relocated source requires a registered hash: ' + new)
        destinations.add(new)
    result = {moves.get(path, path): digest for path, digest in baseline_files.items()}
    result.update(variant['source_sha256_overrides'])
    return result


def check(args):
    lock = load(args.lock)
    errors, checked = [], []
    variant = lock['approved_variants'].get(args.variant)
    if variant is None:
        return ['Unregistered variant: ' + args.variant], checked
    for relative, expected in lock['reference_artifacts_sha256'].items():
        path = ROOT / relative
        if not path.is_file() or sha(path) != expected:
            errors.append('Reference artifact missing or changed: ' + relative)
    if errors:
        return errors, checked
    checked.append('reference_artifacts')
    baseline = load(ROOT / lock['reference_config'])
    expected = copy.deepcopy(baseline)
    for delta in variant['config_overrides']:
        set_value(expected, delta['path'], delta['value'])
    try:
        source_receipts = registered_sources(baseline['training_state']['protocol']['implementation_files'], variant)
    except ValueError as exc:
        return ['Source registration: ' + str(exc)], checked
    expected['training_state']['protocol']['implementation_files'] = source_receipts

    if args.config:
        if not args.preparation:
            errors.append('--config requires --preparation to verify GPU count and preparation hashes')
        else:
            candidate = load(args.config)
            left, right = copy.deepcopy(expected), copy.deepcopy(candidate)
            for keys in lock['allowed_run_metadata_paths']:
                remove(left, keys)
                remove(right, keys)
            errors.extend('Config' + item for item in differences(left, right))
            prep = load(args.preparation)
            prep_expected = dict(lock['preparation_fields'])
            prep_expected.update(variant.get('preparation_overrides', {}))
            for key, value in prep_expected.items():
                if prep.get(key) != value:
                    errors.append('Preparation/' + key + ': value changed')
            if prep.get('config_sha256') != sha(args.config):
                errors.append('Preparation config_sha256 does not match the actual config file')
            if args.source_root and Path(prep.get('source_root', '')).resolve() != args.source_root.resolve():
                errors.append('Checked source root differs from preparation.source_root')
            checked.append('prepared_config_and_gpu_count')
    elif args.preparation:
        errors.append('--preparation requires --config')

    if args.source_root:
        source = Path(args.source_root)
        for relative, expected_sha in source_receipts.items():
            path = source / relative
            if not path.is_file() or sha(path) != expected_sha:
                errors.append('Source missing or changed: ' + relative)
        scopes = {str(Path(path).parent) if len(Path(path).parts) < 3
                  else '/'.join(Path(path).parts[:2]) for path in source_receipts}
        for scope in sorted(scopes):
            for path in (source / scope).rglob('*.py'):
                relative = str(path.relative_to(source))
                if 'tests' in path.parts or '__pycache__' in path.parts:
                    continue
                if relative not in source_receipts:
                    errors.append('Unregistered source file: ' + relative)
        checked.append('actual_source_hashes')

    if args.verify_assets:
        for asset in lock['external_assets']:
            path = Path(asset['path'])
            if not path.is_file() or sha(path) != asset['sha256']:
                errors.append('External asset missing or changed: ' + asset['name'])
        checked.append('actual_external_asset_hashes')
    if args.normalizer:
        if sha(args.normalizer) != lock['normalizer']['sha256']:
            errors.append('Normalizer differs from the pinned reference bytes; do not accept a regenerated artifact silently')
        checked.append('normalizer_bytes')
    if args.selection:
        if sha(args.selection) != lock['training_selection_file_sha256']:
            errors.append('Training selection file differs from the reference')
        checked.append('training_selection_bytes')
    if args.check_environment:
        observed = {'python': platform.python_version(), 'packages': {}}
        for name in lock['environment_pin']['packages']:
            try:
                observed['packages'][name] = version(name)
            except PackageNotFoundError:
                observed['packages'][name] = None
        try:
            import torch
            observed['torch_build'] = torch.__version__
        except ImportError:
            observed['torch_build'] = None
        errors.extend('Environment' + item for item in differences(lock['environment_pin'], observed))
        checked.append('runtime_versions')

    if args.eval_run:
        record = load(args.eval_run)
        reference = load(ROOT / lock['reference_eval_run'])
        for keys in lock['eval_locked_paths']:
            try:
                wanted = get(reference, keys)
                for delta in variant['eval_overrides']:
                    if delta['path'] == keys:
                        wanted = delta['value']
                if wanted != get(record, keys):
                    errors.append('Evaluation/' + '/'.join(keys) + ': value changed')
            except KeyError:
                errors.append('Evaluation missing locked field: ' + '/'.join(keys))
        checkpoint_name = variant.get('eval_checkpoint_name', 'epoch_0002_ema.ckpt')
        if not isinstance(checkpoint_name, str) or not re.fullmatch(r'epoch_\d{4}_ema\.ckpt', checkpoint_name):
            errors.append('Invalid registered evaluation checkpoint name')
        elif Path(record.get('checkpoint', '')).name != checkpoint_name:
            errors.append('Evaluation must use the predetermined ' + checkpoint_name)
        if not record.get('checkpoint_sha256') or record.get('status') != 'success':
            errors.append('Evaluation must have a checkpoint hash and success status')
        if not args.eval_trials:
            errors.append('--eval-run requires --eval-trials to verify actual prompt/init pairing')
        else:
            count, unique, digest = pairing(args.eval_trials)
            pin = lock['evaluation_pairing']
            if (count, unique, digest) != (pin['count'], pin['unique_count'], pin['sha256']):
                errors.append('Evaluation actual trial pairing differs from the pinned 500 pairs')
        checked.append('evaluation_protocol_and_actual_pairing')
    elif args.eval_trials:
        errors.append('--eval-trials requires --eval-run')
    return errors, checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock', type=Path, default=DEFAULT_LOCK)
    parser.add_argument('--variant', default='baseline')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--preparation', type=Path)
    parser.add_argument('--source-root', type=Path)
    parser.add_argument('--verify-assets', action='store_true')
    parser.add_argument('--normalizer', type=Path)
    parser.add_argument('--selection', type=Path)
    parser.add_argument('--check-environment', action='store_true')
    parser.add_argument('--eval-run', type=Path)
    parser.add_argument('--eval-trials', type=Path)
    args = parser.parse_args()
    try:
        errors, checked = check(args)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        errors, checked = [str(exc)], []
    print(json.dumps({'ok': not errors, 'checked': checked, 'errors': errors,
                      'launch_authorized': False,
                      'scope': 'Only the listed checks ran. This verifier never launches training and does not replace the screening gate.'},
                     ensure_ascii=False, indent=2))
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
