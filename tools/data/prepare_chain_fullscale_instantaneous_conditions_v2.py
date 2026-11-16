"""Produce full selected Chain P-I supervision from unchanged native states.

Independent CPU restoration shards write disjoint task directories. The final
loss-only source and P-I ontology are published only after every selected
TRAIN/VAL episode has been restored and its pinned sources rechecked. No
actions, RGB payloads, TEST predicates, or latent stage labels are generated.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing

import numpy as np

from tools.data.collect_libero_recovery import sha256
from tools.audits.libero_alignment_probe import load_environment_dependencies
from tools.data.prepare_native_predicate_supervision import prepare_task
from tsbpp.instantaneous_condition_events import compile_instantaneous_events
from tsbpp.predicate_supervision import NativePredicateSupervision


APPROVAL_ID = 'A05-user-20261003-fullscale-P-I'
APPROVAL_SHA256 = 'e356dda74c85916b666fc8d6ef8c8843e6d5758eecc50cd7ce7ba34020b6e4c4'


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='ascii')


def restore_shard(selection, indices, output, bpp_root, seed, markers):
    # Initialize the explicit official dependency paths before native imports.
    load_environment_dependencies(bpp_root)
    output.mkdir(parents=True, exist_ok=False)
    for index in indices:
        prepare_task(selection, index, output, bpp_root, seed, markers)
        write_json(output / f'task_{index:04d}' / 'complete.json',
            dict(task_index=index, status='complete', task_uid=selection['task_uids'][index]))
    return str(output / 'episodes.jsonl')


def join_shards(selection, output, shard_receipts):
    expected_roles = {uid: role for role, field in
        (('train', 'train_episode_uids'), ('val', 'validation_episode_uids'))
        for uid in selection[field]}
    if len(expected_roles) != len(selection['train_episode_uids']) + len(selection['validation_episode_uids']):
        raise ValueError('Selected TRAIN/VAL episode identities overlap')
    records = {}
    for receipt in shard_receipts:
        path = Path(receipt)
        for line in path.read_text(encoding='ascii').splitlines():
            row = json.loads(line)
            uid = row['episode_uid']
            if uid in records or expected_roles.get(uid) != row['role']:
                raise ValueError('Shard episode is repeated, unselected, or bound to another role')
            row['arrays_path'] = str((path.parent / row['arrays_path']).relative_to(output))
            records[uid] = row
    if set(records) != set(expected_roles):
        raise ValueError('Full Chain supervision must contain every selected TRAIN/VAL episode')
    with (output / 'episodes.jsonl').open('x', encoding='ascii', newline='\n') as stream:
        for uid in (*selection['train_episode_uids'], *selection['validation_episode_uids']):
            stream.write(json.dumps(records[uid], allow_nan=False) + '\n')
    return records


def produce(args):
    if args.approval_evidence_sha256 != APPROVAL_SHA256:
        raise ValueError('Require the explicit full-scale P-I user approval evidence')
    selection_digest = sha256(args.selection)
    selection = json.loads(args.selection.read_text())
    tasks = len(selection['task_uids'])
    if (selection['suite'] != 'chain' or selection['time_protocol'] != 'r1_post_action'
            or tasks != 311 or selection['expected_train_demos'] != 20
            or selection['expected_val_demos'] != 5
            or len(selection['train_episode_uids']) != tasks * 20
            or len(selection['validation_episode_uids']) != tasks * 5):
        raise ValueError('Require the complete original selected Chain 20 TRAIN/5 VAL pool')
    if not 1 <= args.workers <= 16:
        raise ValueError('Use one to sixteen independent CPU restoration shards')
    args.output.mkdir(parents=True, exist_ok=False)
    source_path = args.output / 'manifest.json'
    source = dict(schema='tsbpp-native-goal-predicate-P-1', status='running',
        approval_id=APPROVAL_ID, approval_evidence_sha256=APPROVAL_SHA256,
        experiment_name='TS-BPP(P-I) Chain privileged full-scale diagnostic',
        label_source='privileged_offline', selection_path=str(args.selection),
        selection_sha256=selection_digest, time_contract_sha256=selection['causal_sidecar_sha256'],
        stable_frames=10, stable_P_source_modified=False,
        semantics='Raw instantaneous native conjunctive goal facts; persistence is quality evidence only',
        physical_mapping='source observation[t] -> saved state[t+1]; final observation unavailable',
        per_uid_pixel_time_verified=False, visual_observability_validated=False,
        new_executed_actions=0, rgb_payloads_read=False, test_sources_read=False,
        goal_predicates_are_policy_inputs=False, latent_stage_labels=False,
        training_registered=False, task_indices=list(range(tasks)),
        reconstruction_seed=args.reconstruction_seed,
        reconstruction_seed_semantics='Restorer initialization only; saved XML/states define every labeled observation',
        asset_markers=args.asset_marker, workers=args.workers,
        producer_sha256=sha256(Path(__file__)),
        restoration_producer_sha256=sha256(Path(__file__).with_name('prepare_native_predicate_supervision.py')),
        created_utc=datetime.now(timezone.utc).isoformat())
    write_json(source_path, source)
    with ProcessPoolExecutor(max_workers=args.workers,
            mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs = [pool.submit(restore_shard, selection, list(range(shard, tasks, args.workers)),
            args.output / 'shards' / f'shard_{shard:02d}', args.bpp_root,
            args.reconstruction_seed, args.asset_marker) for shard in range(args.workers)]
        shard_receipts = [job.result() for job in jobs]
    records = join_shards(selection, args.output, shard_receipts)
    if sha256(args.selection) != selection_digest:
        raise ValueError('Selected full Chain source definition changed during extraction')
    source.update(status='complete', episodes=len(records),
        episodes_sha256=sha256(args.output / 'episodes.jsonl'))
    write_json(source_path, source)
    source_sha256 = sha256(source_path)
    native = NativePredicateSupervision(source_path, source_sha256, approval_id=APPROVAL_ID)
    coverage = []
    for uid, arrays in native.arrays.items():
        annotation = compile_instantaneous_events(arrays['observation_time'],
            arrays['predicate_values'], arrays['predicate_known'])
        row = dict(episode_uid=uid, role=native.records[uid]['role'],
            task_uid=native.records[uid]['task_uid'], status=annotation['status'],
            available_physical_rows=len(arrays['observation_time']),
            terminal_observation='unknown_not_filled',
            persistence_known_rows=int(arrays['predicate_known'].all(-1).sum()))
        if annotation['status'] == 'supported':
            row.update(raw_event_intervals=annotation['intervals'].tolist(),
                raw_first_true_times=annotation['anchors'].tolist(),
                stable_confirm_times=[float(t) if np.isfinite(t) else None
                    for t in annotation['stable_confirm_time']],
                stable_delays=[float(t) if np.isfinite(t) else None for t in annotation['stable_delay']])
        coverage.append(row)
    ontology_dir = args.output / 'instantaneous'
    ontology_dir.mkdir(exist_ok=False)
    coverage_path = ontology_dir / 'coverage.json'
    write_json(coverage_path, coverage)
    ontology = dict(schema='tsbpp-native-instantaneous-condition-event-P-I-1', status='complete',
        P_diagnostic='P-I', approval_id=APPROVAL_ID, approval_evidence_sha256=APPROVAL_SHA256,
        experiment_name='TS-BPP(P-I) Chain privileged full-scale diagnostic',
        source_predicate_manifest=str(source_path), source_predicate_sha256=source_sha256,
        source_approval_id=APPROVAL_ID, source_bundle_modified=False,
        stable_P_source_modified=False, state_semantics='exact_anchor_native_occupancy',
        event_semantics='raw_native_flip_bracket_containment',
        effect_semantics='instantaneous_realization_since_reference',
        stability_semantics='separate_persistence_diagnostic_not_physical_availability',
        latent_stage_labels=False, new_actions=0, inference_predicate_inputs=False,
        coverage_sha256=hashlib.sha256(coverage_path.read_bytes()).hexdigest(),
        episodes=len(coverage), supported_episodes=sum(row['status'] == 'supported' for row in coverage),
        unsupported_episodes_masked=sum(row['status'] != 'supported' for row in coverage),
        created_utc=datetime.now(timezone.utc).isoformat())
    write_json(ontology_dir / 'manifest.json', ontology)
    print(json.dumps(dict(status='complete', source_manifest=str(source_path),
        source_sha256=source_sha256, P_I_manifest=str(ontology_dir / 'manifest.json'),
        P_I_sha256=sha256(ontology_dir / 'manifest.json'), episodes=len(coverage),
        supported_episodes=ontology['supported_episodes']), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--bpp-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--approval-evidence-sha256', required=True)
    parser.add_argument('--workers', type=int, required=True)
    parser.add_argument('--reconstruction-seed', type=int, required=True)
    parser.add_argument('--asset-marker', required=True, action='append')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Preserve existing full-scale source bundles')
    # One run-level failure receipt keeps failed partial bundles non-consumable.
    # Imports and restoration errors are never suppressed or converted to labels.
    try:
        produce(args)
    except (Exception, KeyboardInterrupt) as error:
        path = args.output / 'manifest.json'
        if path.is_file():
            manifest = json.loads(path.read_text(encoding='ascii'))
            manifest.update(status='failed', failure_type=type(error).__name__,
                failure_message=str(error), failed_utc=datetime.now(timezone.utc).isoformat())
            write_json(path, manifest)
        raise


if __name__ == '__main__':
    main()
