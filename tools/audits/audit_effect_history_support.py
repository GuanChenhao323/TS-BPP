"""Read-only native sampling and physical history audit for the P diagnostic.

This audit does not admit labels or treat a close command as a model attempt.
It distinguishes sampled window starts from the reviewed command reference.
No RGB payload, model, environment or new simulator action is used.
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

import h5py
import hydra
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf

from tools.data.prepare_original_physical_fit_bundle import SOURCES, validate_receipt
from tsbpp.causal_history import build_causal_unroll


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def checked_json(path, expected):
    if sha(path) != expected:
        raise ValueError('Changed source receipt: ' + str(path))
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--bundle-sha256', required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--bpp-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    audit_bytes = Path(__file__).read_bytes()
    (args.output / 'audit_source.py').write_bytes(audit_bytes)
    config_hash = sha(args.config)
    bundle = checked_json(args.bundle / 'manifest.json', args.bundle_sha256)
    source = checked_json(bundle['source_manifest'], bundle['source_manifest_sha256'])
    if (bundle['verified_distinct_episodes'] != 8 or bundle['training_registered']
            or bundle['new_executed_actions'] != 0 or sha(bundle['source_path']) != bundle['source_sha256']):
        raise ValueError('Require the unchanged eight-episode offline diagnostic')
    producer_hashes = {key: sha(Path(__file__).resolve().parents[1] / name) for key, name in SOURCES.items()}
    if producer_hashes != bundle['producer_sources']:
        raise ValueError('Physical producer sources changed')
    cfg = OmegaConf.load(args.config)
    settings = OmegaConf.to_container(cfg.task.dataset, resolve=True)
    settings.update(manifest_paths=[bundle['source_manifest']], task_uids=[source['task_uid']],
                    train_episode_uids=bundle['train_source_episode_uids'])
    dataset = hydra.utils.instantiate(settings)
    replay = dataset.replay_buffer
    source_episodes = {row['episode_uid']: row for row in source['episodes']}
    positions = {ref.episode_uid: position for position, ref in enumerate(replay.episodes)}
    rows = []
    figure, axes = plt.subplots(8, 1, figsize=(12, 14), sharex=False, constrained_layout=True)
    for item, axis in zip(bundle['episodes'], axes):
        uid = item['episode_uid']
        directory = args.bundle / item['relative_directory']
        report = checked_json(directory / 'report.json', item['report_sha256'])
        report, refs = validate_receipt(directory, manifest=source,
            manifest_hash=bundle['source_manifest_sha256'], episode=source_episodes[uid],
            source_hashes=producer_hashes, bpp_root=args.bpp_root,
            bddl=Path(report['arguments']['bddl']), object_name=report['object'], place_site=report['place_site'])
        position = positions[uid]
        ref = replay.episodes[position]
        contract = replay.causal_contract.validate_episode(ref)
        n = len(refs['observation_time'])
        if not np.array_equal(contract.obs_source_index, np.arange(n)):
            raise ValueError('Require the audited dense R1 observation mapping')
        with h5py.File(ref.path, 'r') as handle:
            macro_observation_clock = np.asarray(handle['data/' + ref.demo_key + '/states'][:, 0]) + .05
        if (len(macro_observation_clock) != n + 1 or not np.allclose(
                macro_observation_clock[:-1], refs['observation_time'], atol=1e-8, rtol=0)):
            raise ValueError('Physical reference clocks differ from the source R1 macro clock')
        native_rows = np.asarray(dataset.sampler.indices)
        selected = native_rows[native_rows[:, 1] == position]
        if not (selected[:, 2] == position).all() or not dataset.sampler.mask[position]:
            raise ValueError('Native query identities or role mask changed')
        allowed = set(selected[:, 0].astype(int))
        hold = (refs['current_hold_target'] == 1) & (refs['current_hold_weight'] > 0)
        goal = (refs['stable_goal_target'] == 1) & (refs['stable_goal_weight'] > 0)
        incomplete = (refs['stable_goal_target'] == 0) & (refs['stable_goal_weight'] > 0)
        close_reference = report['preclosure_reference_observation_index']
        candidates = []
        for start in range(n):
            if not hold[start] or not incomplete[start]:
                continue
            queries = start + np.arange(4) * 12
            queries = queries[queries < n]
            if not goal[queries[1:]].any():
                continue
            plan = build_causal_unroll(uid, obs_time=macro_observation_clock,
                action_end_time=macro_observation_clock,
                action_valid=np.ones(n + 1, dtype=bool), manual_reset=np.zeros(n + 1, dtype=bool),
                query_obs_index=contract.obs_source_index, query_action_index=contract.act_source_index,
                start_query=start, unroll=4, query_stride=12, history_size=8, max_history_seconds=2.)
            actual = plan.query_obs_source_index[plan.query_valid]
            native_eligible = start in allowed and all(int(index) in allowed for index in actual)
            candidates.append(dict(first_query=start, query_indices=actual.tolist(),
                native_eligible=native_eligible,
                first_query_already_known_holding=True,
                first_query_seconds_after_preclosure_reference=float(
                    refs['observation_time'][start] - refs['observation_time'][close_reference]),
                reviewed_close_reference_in_first_recent_history=bool(np.any(
                    plan.history_obs_source_index[0, :, -1][plan.history_pair_valid[0, :, -1]]
                    == close_reference)),
                reviewed_close_reference_in_any_pair_member=bool(np.any(
                    plan.history_obs_source_index[0][plan.history_pair_valid[0]] == close_reference))))
        times = refs['observation_time']
        axis.scatter(times[hold], np.full(hold.sum(), .7), s=5, color='tab:blue', label='known holding')
        axis.scatter(times[goal], np.full(goal.sum(), 1.), s=12, color='tab:green', label='known stable goal')
        axis.axvline(times[close_reference], color='tab:purple', label='reviewed pre-close command reference')
        starts = [row['first_query'] for row in candidates]
        axis.scatter(times[starts], np.full(len(starts), .35), marker='|', s=50,
                     color='tab:orange', label='candidate training-window starts')
        axis.set_title(item['demo_key'] + ': starts are sampling boundaries, not certified attempts', fontsize=9)
        axis.set_xlim(times[0], times[-1])
        axis.set_ylim(.15, 1.15)
        axis.set_yticks([])
        axis.set_xlabel('Actual observation clock (s)')
        rows.append(dict(episode_uid=uid, demo_key=item['demo_key'],
            physical_rows=n, native_query_rows=len(selected),
            reviewed_preclosure_reference_index=close_reference,
            close_reference_is_model_attempt=False, candidates=candidates))
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc='outside upper center', ncol=2)
    figure.savefig(args.output / 'history_support.png', dpi=160)
    plt.close(figure)
    replay.close()
    candidates = [item for row in rows for item in row['candidates']]
    report = dict(schema='tsbpp-effect-history-support-audit-1', episodes=rows,
        unroll_steps=4, query_stride=12, history_size=8, history_seconds=2.,
        candidate_window_count=len(candidates),
        native_eligible_window_count=sum(row['native_eligible'] for row in candidates),
        candidate_starts_already_holding=sum(row['first_query_already_known_holding'] for row in candidates),
        recent_histories_containing_preclosure_reference=sum(
            row['reviewed_close_reference_in_first_recent_history'] for row in candidates),
        candidate_windows_are_independent_trials=False, real_effect_labels_admitted=False,
        supervised_nodes_assigned=False, model_attempts_inferred=False,
        rgb_payloads_read=False, new_executed_actions=0, formal_training_started=False,
        bundle_sha256=args.bundle_sha256, config_sha256=config_hash,
        source_manifest_sha256=bundle['source_manifest_sha256'], source_sha256=bundle['source_sha256'],
        producer_sources=producer_hashes, audit_source_sha256=sha(__file__),
        visual_sha256=sha(args.output / 'history_support.png'))
    if sha(bundle['source_path']) != bundle['source_sha256']:
        raise ValueError('Original source changed during the audit')
    if sha(args.config) != config_hash or Path(__file__).read_bytes() != audit_bytes:
        raise ValueError('Audit source or dataset configuration changed during execution')
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='ascii')
    print(json.dumps({key: value for key, value in report.items() if key != 'episodes'}))


if __name__ == '__main__':
    main()
