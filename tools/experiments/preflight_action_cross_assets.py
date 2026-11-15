#!/usr/bin/env python3
"""Verify the original Screen E lists and historical content evidence.

A new digest of today's data cannot establish what the reference trained on.
Missing historical fingerprints produce a blocking receipt, never a success.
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
    evidence = registration.get('historical_data_content_evidence')
    if evidence is None:
        result.update(status='blocked', reason='No registered historical Screen E raw/render content fingerprints. '
                      'Manifest identity and size/mtime do not prove content equality. Register the original '
                      'content evidence before launching; do not create replacement history from a new scan.',
                      missing_aug_examples=missing_aug_arrays[:5])
        write(run / 'asset_preflight.json', result)
        raise ValueError(result['reason'])
    require(checker.sha(evidence['path']) == evidence['sha256'], 'Historical evidence file changed')
    historical = checker.load(evidence['path'])
    require(historical['reference_run'] == 'k12E_l2', 'Evidence belongs to another run')
    files = {str(Path(item['path']).resolve()): item['sha256'] for item in historical['files']}
    required = raw_paths | rendered_paths
    require(required <= files.keys(), 'Historical evidence does not cover every raw/rendered file')
    for path in sorted(required):
        require(checker.sha(path) == files[path], 'Historical data content differs: ' + path)
    result.update(status='passed', historical_evidence_sha256=evidence['sha256'],
                  current_content_matches_historical=True, checked_files=len(required))
    write(run / 'asset_preflight.json', result)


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
