#!/usr/bin/env python3
"""Verify the original Screen E lists and historical content evidence.

The approved exception permits current-data fingerprints without claiming
historical equality; all other asset and input checks remain active.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import check_experiment_lock as checker
from action_cross_screen import REGISTRY, require, write
from nas_paths import normalize


def verify(run):
    write(run / 'asset_preflight.json', dict(status='checking'))
    cfg = checker.load(run / 'resolved_config.yaml')
    prep = checker.load(run / 'preparation.json')
    registration = checker.load(REGISTRY)
    data = cfg['task']['dataset']
    reference = normalize(checker.load(Path(prep['reference']) / 'resolved_config.yaml'))['task']['dataset']
    for key in ('manifest_paths', 'train_episode_uids', 'generated_manifest_paths', 'generated_train_episode_uids',
                'causal_sidecar_manifest', 'causal_sidecar_sha256', 'extra_causal_sidecars'):
        require(data[key] == reference[key], 'Training inputs changed: ' + key)
    require(checker.sha(data['causal_sidecar_manifest']) == data['causal_sidecar_sha256'], 'Natural causal sidecar changed')
    for item in data['extra_causal_sidecars']:
        require(checker.sha(item['manifest']) == item['sha256'], 'Augmentation causal sidecar changed')
    natural = set(data['train_episode_uids'])
    aug = set(data['generated_train_episode_uids'])
    require(len(natural) == 6220 and len(aug) == 5233 and not natural & aug, 'Episode identity/count changed')
    selected = natural | aug
    maps = [cfg['ksp9_data']['image_root_map'], cfg['ksp9_data']['aug_image_root_map']]
    raw_paths, rendered_paths, missing_aug_arrays = set(), set(), []
    all_uids = set()
    entries = [(path, None) for path in data['manifest_paths']]
    entries += [(item['path'], item['sha256']) for item in data['generated_manifest_paths']]
    for path, digest in entries:
        if digest is not None:
            require(checker.sha(path) == digest, 'Frozen augmentation manifest changed: ' + path)
        record = normalize(checker.load(path))
        raw = Path(record['canonical_path']).resolve()
        raw_paths.add(str(raw))
        matching = [m for m in maps if raw.is_relative_to(Path(m['from']).resolve())]
        require(len(matching) == 1, 'Ambiguous raw-to-render mapping: ' + str(raw))
        image = Path(matching[0]['to']).resolve() / raw.relative_to(Path(matching[0]['from']).resolve())
        rendered_paths.add(str(image))
        for ep in record['episodes']:
            uid = ep['episode_uid']
            if uid not in selected:
                continue
            require(uid not in all_uids, 'Duplicate episode UID: ' + uid)
            all_uids.add(uid)
            if uid in aug:
                require(ep.get('aug_distance') in (.03, .05), 'Augmentation outside 3/5 cm subset')
                parent = record['task_uid'] + '::' + ep['aug_of']
                require(parent in natural, 'Augmentation parent is not in the natural training selection')
                key = '/data/' + ep['demo_key'] + '/actions'
                if not record.get('arrays', {}).get(key, {}).get('canonical_sha256'):
                    missing_aug_arrays.append(uid)
    require(all_uids == selected, 'Manifest episode coverage differs from Screen E')
    result = dict(status='checking', config_sha256=checker.sha(run / 'resolved_config.yaml'),
                  natural_episodes=len(natural), augmented_episodes=len(aug), raw_files=len(raw_paths),
                  rendered_files=len(rendered_paths), frozen_manifests_equal=True,
                  augmented_episodes_without_array_fingerprints=len(missing_aug_arrays),
                  label_use='no simulation position labels read by training; fixed camera hash checked separately')
    write(run / 'asset_preflight.json', result)
    evidence = registration.get('historical_data_content_evidence')
    exception = registration.get('historical_fingerprint_exception', {})
    require(evidence is not None or exception.get('approved') is True,
            'No registered historical Screen E evidence or approved exception')
    historical_files = None
    if evidence is not None:
        require(checker.sha(evidence['path']) == evidence['sha256'], 'Historical evidence file changed')
        historical = normalize(checker.load(evidence['path']))
        require(historical['reference_run'] == 'k12E_l2', 'Evidence belongs to another run')
        historical_files = {str(Path(item['path']).resolve()): item['sha256'] for item in historical['files']}
    fingerprints = fingerprint_files(raw_paths | rendered_paths, run, historical_files)
    result.update(status='passed', checked_files=len(fingerprints),
                  current_fingerprints_sha256=checker.sha(run / 'current_data_fingerprints.json'),
                  current_content_matches_historical=True if historical_files is not None else None,
                  historical_exception=exception if historical_files is None else None,
                  comparison_limit=None if historical_files is not None else
                  'Current data fingerprinted; equality with historical Screen E data is unproven.')
    write(run / 'asset_preflight.json', result)


def fingerprint_files(paths, run, historical=None):
    """Hash complete files, reject concurrent changes and drift on later retries."""
    target = run / 'current_data_fingerprints.json'
    previous = checker.load(target) if target.exists() else None
    rows = []
    for index, name in enumerate(sorted(paths), 1):
        path = Path(name)
        before = path.stat()
        digest = checker.sha(path)
        after = path.stat()
        require((before.st_size, before.st_mtime_ns, before.st_ino) ==
                (after.st_size, after.st_mtime_ns, after.st_ino), 'Data changed while hashing: ' + name)
        if historical is not None:
            require(historical.get(name) == digest, 'Historical data content differs: ' + name)
        rows.append(dict(path=name, bytes=after.st_size, sha256=digest))
        print(f'Fingerprint {index}/{len(paths)}: {name}', flush=True)
    record = dict(reference_run='k12E_l2', scope='current files; no claim of historical equivalence', files=rows)
    require(previous is None or previous == record, 'Current data changed since the previous fingerprint scan')
    write(target, record)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    try:
        verify(args.run.resolve())
    except Exception as exc:
        path = args.run / 'asset_preflight.json'
        current = checker.load(path) if path.exists() else {}
        write(path, dict(current, status='blocked', reason=f'{type(exc).__name__}: {exc}'))
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
