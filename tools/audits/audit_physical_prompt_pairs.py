"""Read-only physical pair qualification audit; never admit training labels.

Measure actual target-object and end-effector transport paths from the existing
eight-episode P diagnostic bundle. Native task parsing and unchanged receipts
establish only the stated local physical evidence. Geometry does not certify
redundancy, full process equivalence, visibility or condition compatibility.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
import shutil

import h5py
import numpy as np

from tools.data.prepare_original_physical_fit_bundle import SOURCES, validate_receipt


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def load_checked(path, expected):
    if sha(path) != expected:
        raise ValueError('Pinned audit input changed: ' + str(path))
    return json.loads(Path(path).read_text())


def transport_profile(points, first, last):
    """Resample at normalized elapsed-time fractions, retaining speed confounding."""
    if not 0 <= first < last < len(points):
        raise ValueError('Require ordered observed transport endpoints')
    selected = np.asarray(points[first:last + 1, :3], dtype=np.float64)
    if selected.ndim != 2 or selected.shape[1] != 3 or not np.isfinite(selected).all():
        raise ValueError('Require actual finite xyz positions')
    source_t = np.linspace(0, 1, len(selected))
    target_t = np.linspace(0, 1, 64)
    absolute = np.column_stack([np.interp(target_t, source_t, selected[:, i]) for i in range(3)])
    return absolute, absolute - absolute[0], float(np.linalg.norm(np.diff(selected, axis=0), axis=1).sum())


def observed_support(refs):
    hold = (refs['current_hold_weight'] > 0) & (refs['current_hold_target'] == 1)
    goal = (refs['stable_goal_weight'] > 0) & (refs['stable_goal_target'] == 1)
    goal_negative = (refs['stable_goal_weight'] > 0) & (refs['stable_goal_target'] == 0)
    starts, finishes = np.flatnonzero(hold), np.flatnonzero(goal)
    if not len(starts) or not len(finishes) or starts[0] >= finishes[0]:
        raise ValueError('Receipt lacks ordered known holding and stable goal')
    first, last = int(starts[0]), int(finishes[0])
    # This is row support, not a native batch selection or independent trials.
    query_rows = np.flatnonzero(hold & goal_negative).tolist()
    grasp = (refs['grasp_event_weight'] > 0) & (refs['grasp_event_target'] == 1)
    if not grasp[first] or np.any(goal[:first]):
        raise ValueError('Known local grasp/hold/goal ordering contradicts this audit')
    return first, last, query_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--bundle-sha256', required=True)
    parser.add_argument('--bpp-root', type=Path, required=True)
    parser.add_argument('--clock-registry', type=Path, required=True)
    parser.add_argument('--clock-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Require a fresh audit output; preserve prior evidence')
    bundle = load_checked(args.bundle / 'manifest.json', args.bundle_sha256)
    if (bundle['schema'] != 'tsbpp-original-physical-fit-bundle-1'
            or bundle['label_source'] != 'privileged_offline'
            or bundle['new_executed_actions'] != 0
            or bundle['training_registered'] is not False
            or bundle['verified_distinct_episodes'] != 8
            or len(bundle['episodes']) != 8):
        raise ValueError('Require the original unregistered eight-episode P diagnostic')
    source = load_checked(bundle['source_manifest'], bundle['source_manifest_sha256'])
    if sha(bundle['source_path']) != bundle['source_sha256']:
        raise ValueError('Pinned original source bytes changed')
    clock = load_checked(args.clock_registry, args.clock_sha256)
    if clock['schema'] != 'tsbpp-canonical-clock-registry-1':
        raise ValueError('Require the reviewed canonical clock registry')
    tools = Path(__file__).resolve().parents[1]
    source_hashes = {key: sha(tools / name) for key, name in SOURCES.items()}
    if source_hashes != bundle['producer_sources']:
        raise ValueError('Unchanged physical producer sources are required')
    sys.path.insert(0, str(args.bpp_root / 'deps/LIBERO'))
    from libero.libero.envs.bddl_utils import robosuite_parse_problem
    from tools.data.prepare_original_physical_pilot import validate_task_binding

    rows, profiles, bindings = [], [], {}
    source_episodes = {row['episode_uid']: row for row in source['episodes']}
    if len({row['episode_uid'] for row in bundle['episodes']}) != 8:
        raise ValueError('Distinct source UIDs are required')
    with h5py.File(bundle['source_path'], 'r') as handle:
        for item in bundle['episodes']:
            directory = args.bundle / item['relative_directory']
            original_report = load_checked(directory / 'report.json', item['report_sha256'])
            bddl = Path(original_report['arguments']['bddl'])
            episode = source_episodes[item['episode_uid']]
            if item['demo_key'] != episode['demo_key']:
                raise ValueError('Bundle demo key differs from the bound source episode')
            if episode['role'] != 'train' or item['episode_uid'] not in bundle['train_source_episode_uids']:
                raise ValueError('Require an explicitly bound original TRAIN episode')
            report, refs = validate_receipt(directory, manifest=source,
                manifest_hash=bundle['source_manifest_sha256'], episode=episode,
                source_hashes=source_hashes, bpp_root=args.bpp_root, bddl=bddl,
                object_name=original_report['object'], place_site=original_report['place_site'])
            if item['source_seed'] != report['source_seed']:
                raise ValueError('Bundle seed differs from the validated source report')
            parsed = robosuite_parse_problem(str(bddl))
            validate_task_binding(report['task_metadata'], parsed['goal_state'],
                                  report['object'], report['place_site'])
            bindings[str(bddl)] = dict(bddl_sha256=sha(bddl),
                metadata_sha256=sha(bddl.parent / 'task_metadata.yaml'),
                initial_state=parsed['initial_state'], goal_state=parsed['goal_state'],
                execution_steps=report['task_metadata']['execution_steps'],
                parent_chain=report['task_metadata']['derived_from_full_chain_task'],
                parent_chain_types=report['task_metadata']['derived_full_chain_types'],
                native_current_task_is_full_parent_chain=False)
            raw_clock = np.asarray(handle['data/' + episode['demo_key'] + '/states'][:, 0], dtype='<f8')
            registered = clock['entries'][item['episode_uid']]
            if (registered['role'] != 'train' or registered['raw_length'] != len(raw_clock)
                    or hashlib.sha256(raw_clock.tobytes()).hexdigest() != registered['clock_sha256']):
                raise ValueError('Actual source clock differs from reviewed registry')
            observation_times = raw_clock[:-1] + .05
            error = float(np.max(np.abs(observation_times - refs['observation_time'])))
            if error > 1e-8:
                raise ValueError('R1 observation clock disagrees with physical references')
            with np.load(directory / 'physical_audit.npz', allow_pickle=False) as saved:
                physical = {key: saved[key].copy() for key in saved.files}
            first, last, queries = observed_support(refs)
            eef = transport_profile(physical['eef_pos'], first, last)
            obj = transport_profile(physical['object_pose'], first, last)
            profiles.append((eef, obj))
            rows.append(dict(episode_uid=episode['episode_uid'], demo_key=episode['demo_key'],
                report_sha256=item['report_sha256'], output_sha256=report['outputs'],
                source_seed=report['source_seed'], physical_rows=len(observation_times),
                first_known_holding_index=first, first_known_stable_goal_index=last,
                transport_duration_seconds=float(observation_times[last] - observation_times[first]),
                eef_transport_path_length_m=eef[2], object_transport_path_length_m=obj[2],
                raw_known_hold_and_goal_negative_query_rows=queries,
                known_query_row_count=len(queries), observation_clock_alignment_max_error_s=error,
                object_transport_start_xyz_m=obj[0][0].tolist(),
                object_transport_end_xyz_m=obj[0][-1].tolist(),
                local_ordered_grasp_hold_goal_physical_evidence=True,
                visual_observability_certified=False, full_process_equivalence_certified=False))
    pairs = []
    for i, j in itertools.combinations(range(len(rows)), 2):
        metrics = {}
        for channel, index in [('eef', 0), ('object', 1)]:
            a, b = profiles[i][index], profiles[j][index]
            metrics[channel + '_absolute_normalized_elapsed_time_rms_distance_m'] = float(np.sqrt(np.mean(np.sum((a[0] - b[0]) ** 2, axis=1))))
            metrics[channel + '_start_relative_normalized_elapsed_time_rms_distance_m'] = float(np.sqrt(np.mean(np.sum((a[1] - b[1]) ** 2, axis=1))))
        pairs.append(dict(prompt_uids=[rows[i]['episode_uid'], rows[j]['episode_uid']],
            local_native_role_and_ordered_effect_agree=True, geometry_metrics=metrics,
            redundancy_identified=False, current_condition_compatibility_certified=False,
            full_process_equivalence_certified=False, training_pair_admitted=False,
            pair_weight=0.0))
    result = dict(schema='tsbpp-physical-pair-qualification-audit-1',
        created_utc=datetime.now(timezone.utc).isoformat(),
        bundle_sha256=args.bundle_sha256, source_sha256=bundle['source_sha256'],
        source_manifest_sha256=bundle['source_manifest_sha256'],
        clock_registry_sha256=args.clock_sha256, producer_sources=source_hashes,
        audit_source_sha256=sha(__file__), native_parser_sha256=sha(
            args.bpp_root / 'deps/LIBERO/libero/libero/envs/bddl_utils.py'),
        native_task_bindings=bindings, episodes=rows, pairs=pairs,
        distinct_episode_count=8, unordered_candidate_pair_count=len(pairs),
        known_physical_query_rows=sum(row['known_query_row_count'] for row in rows),
        rows_are_independent_trials=False, stage_or_effect_targets_generated=False,
        training_manifest_generated=False, training_registered=False,
        new_executed_actions=0, actor_inputs_changed=False,
        interpretation='Actual local physical role/order and path measurements only. '
            'Comparisons align normalized elapsed-time fractions; relative-speed '
            'profiles can contribute to their distances. '
            'Start-relative path variation can still depend on scene conditions. '
            'Neither distance nor shared task identity identifies redundancy. '
            'Uncertified full process/current-condition compatibility keeps pair weight zero.')
    if source_hashes != {key: sha(tools / name) for key, name in SOURCES.items()}:
        raise ValueError('Producer changed during read-only audit')
    if sha(bundle['source_path']) != bundle['source_sha256']:
        raise ValueError('Original source changed during audit')
    args.output.mkdir(parents=True)
    shutil.copyfile(__file__, args.output / 'audit_source.py')
    (args.output / 'candidate_ledger.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='ascii')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for row, (eef, obj) in zip(rows, profiles):
        for axis, profile in zip(axes[:2], (eef, obj)):
            axis.plot(profile[0][:, 0], profile[0][:, 2], label=row['demo_key'])
            axis.scatter(*profile[0][0, [0, 2]], marker='o', s=10)
            axis.scatter(*profile[0][-1, [0, 2]], marker='x', s=15)
    for axis, title in zip(axes[:2], ['Actual EEF transport: x-z', 'Actual target-object transport: x-z']):
        axis.set(title=title, xlabel='World x (m)', ylabel='World z (m)')
        axis.grid(alpha=.2)
    axes[1].legend(fontsize=7)
    axes[2].barh([row['demo_key'] for row in rows], [row['known_query_row_count'] for row in rows])
    axes[2].set(title='Known holding + goal negative', xlabel='Overlapping physical query rows')
    fig.suptitle('P audit: eight native single-On demonstrations; NO pair admission or redundancy claim')
    fig.tight_layout()
    fig.savefig(args.output / 'physical_pair_audit.png', dpi=130)
    plt.close(fig)
    receipt = {name: sha(args.output / name) for name in ['audit_source.py', 'candidate_ledger.json', 'physical_pair_audit.png']}
    (args.output / 'artifact_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='ascii')
    print(json.dumps(dict(status='read_only_audit_complete', episodes=8, pairs=len(pairs),
                         admitted_pairs=0, known_query_rows=result['known_physical_query_rows'], artifacts=receipt)))


if __name__ == '__main__':
    main()
