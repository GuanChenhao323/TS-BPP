"""Read only complete canonical manifests; never read HDF5 array payloads.

This is a point-in-time manifest/stat audit, not a fresh whole-file SHA audit.
Canonical files published after the initial manifest list are excluded.
"""

import sys
from pathlib import Path

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import re


def summarize(plan, canonical_root, samples_per_group=2):
    started = datetime.now(timezone.utc).isoformat()
    by_uid = {item['task_uid']: item for item in plan['files']}
    if len(by_uid) != len(plan['files']):
        raise ValueError('Plan task UIDs are not unique')
    manifests = sorted(canonical_root.rglob('*.hdf5.manifest.json'))
    result = {'started_utc': started, 'canonical_root': str(canonical_root),
              'initial_manifest_count': len(manifests), 'files': [], 'invalid': [],
              'verification': 'published manifest contract and file stat only; recorded canonical hashes not recomputed',
              'array_payloads_read': False, 'label_fitting_performed': False}
    seen = set()
    for manifest in manifests:
        try:
            if manifest.is_symlink():
                raise ValueError('Manifest is a symlink')
            before = manifest.stat()
            raw = manifest.read_bytes()
            record = json.loads(raw)
            item = by_uid[record['task_uid']]
            path = canonical_root / item['relative_path']
            if path.parent.resolve() != manifest.parent.resolve() or str(path) + '.manifest.json' != str(manifest):
                raise ValueError('Manifest path differs from planned canonical path')
            if record['task_uid'] in seen:
                raise ValueError('Repeated task UID')
            if (record['status'] != 'success' or record['verified'] is not True
                    or record['source_sha256'] != item['source_sha256']
                    or record['source']['observed_sha256'] != item['source_sha256']
                    or record['source']['revision'] != item['revision']
                    or record['split'] != item['split']):
                raise ValueError('Manifest verification/provenance differs from plan')
            if record['source']['identity_before']['bytes'] != item['source_bytes']:
                raise ValueError('Source byte count differs from plan')
            if path.is_symlink() or not path.is_file():
                raise ValueError('Canonical is missing or not a regular file')
            stat = path.stat()
            if stat.st_size != record['output_bytes'] or stat.st_size != record['canonical']['bytes']:
                raise ValueError('Canonical file size differs from manifest')
            if not re.fullmatch('[0-9a-f]{64}', record['canonical']['sha256']):
                raise ValueError('Missing valid canonical SHA record')
            episodes = record['episodes']
            counts = Counter(e['role'] for e in episodes)
            expected = ({'train': plan['train_demos_per_task'], 'val': plan['validation_demos_per_task']}
                        if item['split'] == 'train' else {'test': record['selection']['source_demo_count']})
            if counts != expected:
                raise ValueError('Retained train/val/test demo quota differs')
            names = [e['demo_key'] for e in episodes]
            if len(set(names)) != len(names) or len(names) != record['selection']['retained_demo_count']:
                raise ValueError('Retained demo identities/count inconsistent')
            source_names = record['selection']['source_demo_names']
            if len(source_names) != len(set(source_names)) or len(source_names) != record['selection']['source_demo_count']:
                raise ValueError('Original demo names/count inconsistent')
            if not set(names).issubset(source_names) or any(e['episode_uid'] != item['task_uid'] + '::' + e['demo_key'] for e in episodes):
                raise ValueError('Episode provenance inconsistent')
            if item['split'] == 'test' and set(names) != set(source_names):
                raise ValueError('Test source demos were not all retained')
            for role in ('train', 'val', 'test'):
                if sorted(record['selection']['partitions'][role]) != sorted(e['demo_key'] for e in episodes if e['role'] == role):
                    raise ValueError('Selection/episode role lists inconsistent')
            after = manifest.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError('Manifest changed during inspection')
            seen.add(item['task_uid'])
            result['files'].append({'task_uid': item['task_uid'], 'suite': item['suite'], 'split': item['split'],
                                    'source_directory': Path(item['path']).parent.name,
                                    'canonical_path': str(path), 'manifest_path': str(manifest),
                                    'manifest_sha256': hashlib.sha256(raw).hexdigest(),
                                    'canonical_sha256_recorded': record['canonical']['sha256'],
                                    'canonical_mtime_ns': stat.st_mtime_ns, 'source_bytes': item['source_bytes'],
                                    'canonical_bytes': stat.st_size, 'manifest_bytes': len(raw),
                                    'source_demo_count': len(source_names), 'retained_demo_count': len(episodes),
                                    'episode_roles': dict(counts), 'retained_frames': sum(e['length'] for e in episodes),
                                    'selected_array_logical_bytes': sum(a['logical_bytes'] for a in record['arrays'].values()),
                                    'episodes': episodes})
        except (KeyError, TypeError, ValueError, OSError) as exc:
            result['invalid'].append({'manifest': str(manifest), 'error': f'{type(exc).__name__}: {exc}'})
    groups = {}
    for suite in ('combination', 'chain'):
        for split in ('train', 'test'):
            files = [f for f in result['files'] if (f['suite'], f['split']) == (suite, split)]
            roles = Counter()
            for f in files:
                roles.update(f['episode_roles'])
            groups[suite + '/' + split] = {
                'complete': len(files), 'planned': sum((f['suite'], f['split']) == (suite, split) for f in plan['files']),
                'episode_roles': dict(roles),
                **{key: sum(f[key] for f in files) for key in ('source_bytes', 'canonical_bytes', 'manifest_bytes',
                    'source_demo_count', 'retained_demo_count', 'retained_frames', 'selected_array_logical_bytes')}}
    result['suite_split_summary'] = groups
    strata = defaultdict(list)
    for f in result['files']:
        if f['split'] == 'train':
            strata[(f['suite'], f['source_directory'])].append(f)
    result['train_source_directory_counts'] = {suite + '/' + directory: len(files) for (suite, directory), files in sorted(strata.items())}
    result['selected_train_files_for_joint_audit'] = []
    for key, files in sorted(strata.items()):
        ranked = sorted(files, key=lambda f: hashlib.sha256(f['task_uid'].encode()).hexdigest())
        result['selected_train_files_for_joint_audit'].extend(
            {k: f[k] for k in ('task_uid', 'suite', 'split', 'source_directory', 'canonical_path', 'manifest_sha256', 'episode_roles')}
            for f in ranked[:samples_per_group])
    result['selection_rule'] = f'Within each train source-directory stratum, select first {samples_per_group} task UIDs ordered by SHA256(uid); no data-dependent selection'
    result['complete_validated'] = len(result['files'])
    result['completed_utc'] = datetime.now(timezone.utc).isoformat()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--canonical-root', required=True, type=Path)
    parser.add_argument('--out', default='-')
    args = parser.parse_args()
    plan_bytes = args.plan.read_bytes()
    report = summarize(json.loads(plan_bytes), args.canonical_root)
    report['plan_sha256'] = hashlib.sha256(plan_bytes).hexdigest()
    text = json.dumps(report, indent=2) + '\n'
    if args.out == '-':
        print(text, end='')
    else:
        with Path(args.out).open('x') as output:
            output.write(text)


if __name__ == '__main__':
    main()
