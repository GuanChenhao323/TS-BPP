"""Count actual action-source identities in completed native-size TS audits.

The native BPP U1 comparison is a counterfactual on the same first queries,
not a BPP execution or an equal-compute claim. No labels or training change.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import shutil

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'implementation'))
from tsbpp.causal_replay import CausalReplayContract
from tsbpp.hdf5_replay import episode_refs_from_manifests


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked(path, expected):
    if sha(path) != expected:
        raise ValueError('Pinned source/report changed: ' + str(path))
    return json.loads(Path(path).read_text())


def count_positions(batch, contract, train_refs, *, unroll):
    """Use authoritative action indices; count repeated positions and identities."""
    horizon, stride = batch['horizon'], batch['query_stride']
    if (type(horizon) is not int or horizon != 16 or type(stride) is not int
            or stride != 12 or unroll not in {1, 4}):
        raise ValueError('Require the actually measured H16/stride12 U1-or-U4 comparison')
    per_episode, per_row, total = defaultdict(set), [], 0
    rows = batch['query_starts']
    positions = {ref.episode_uid: index for index, ref in enumerate(train_refs)}
    if batch['prompt_uid'] not in positions or len(positions) != len(train_refs):
        raise ValueError('Prompt and unique TRAIN UID positions must bind the actual source')
    if len(rows) != 100 or len(batch['native_query_indices']) != len(rows):
        raise ValueError('Require every actual B100 query metadata row')
    for row, native in zip(rows, batch['native_query_indices']):
        uid, start = row['episode_uid'], row['start_query']
        if (type(start) is not int or start < 0 or len(native) != 3
                or any(type(value) is not int for value in native)
                or native[0] != start or uid == batch['prompt_uid']
                or uid not in positions or native[1] != positions[uid]
                or native[2] != positions[uid]):
            raise ValueError('Actual native starts/prompt exclusion disagree')
        entry = contract.episodes[uid]
        if entry.source['split'] != 'train':
            raise ValueError('Only actually selected TRAIN identities may be counted')
        row_ids = set()
        for step in range(unroll):
            query = start + step * stride
            if query >= entry.logical_length:
                raise ValueError('Expected real unpadded query leaves causal mapping')
            first = int(entry.act_source_index[query])
            ids = np.arange(first, first + horizon)
            if ids[-1] >= entry.source['raw_length'] or not entry.action_has_stored_pre_obs[ids].all():
                raise ValueError('Expected real H16 targets leave audited stored pre-observation support')
            row_ids.update(int(index) for index in ids)
            per_episode[uid].update(int(index) for index in ids)
            total += len(ids)
        per_row.append(len(row_ids))
    return dict(target_positions=total, unique_per_row_sum=sum(per_row),
        unique_per_row_counts=sorted(set(per_row)),
        repeated_positions_within_rows=total - sum(per_row),
        distinct_episode_count=len(per_episode),
        distinct_episode_action_identities=sum(len(ids) for ids in per_episode.values()),
        per_episode_unique_action_count={uid: len(ids) for uid, ids in sorted(per_episode.items())}), per_episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--time-contract', type=Path, required=True)
    parser.add_argument('--time-sha256', required=True)
    parser.add_argument('--rank-report', type=Path, nargs=2, required=True)
    parser.add_argument('--rank-report-sha256', nargs=2, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError('Require a new audit directory')
    contract = CausalReplayContract(args.time_contract, expected_sha256=args.time_sha256)
    ranks, global_u4, global_u1 = [], defaultdict(set), defaultdict(set)
    for rank, (path, expected) in enumerate(zip(args.rank_report, args.rank_report_sha256)):
        report = checked(path, expected)
        if (report['status'] != 'passed_native_size_engineering' or report['rank'] != rank
                or report['world_size'] != 2 or report['optimizer_steps'] != 1
                or report['ema_steps'] != 1 or report['batch_size'] != 100
                or report['batch']['unroll'] != 4 or report['last_step']['valid_action_targets'] != 6400):
            raise ValueError('Require the completed exact two-rank engineering measurement')
        inputs = report['source_inputs']
        if inputs['time_sha256'] != args.time_sha256:
            raise ValueError('Actual report uses a different causal time contract')
        source = checked(inputs['source_manifest_path'], inputs['source_manifest_sha256'])
        train_refs = tuple(ref for ref in episode_refs_from_manifests([source]) if ref.role == 'train')
        if len(train_refs) != 20 or len({ref.task_uid for ref in train_refs}) != 1:
            raise ValueError('Require the actual single-task 20-episode TRAIN view')
        for ref in train_refs:
            entry = contract.validate_episode(ref)
            if entry.source['source_hash'] != inputs['source_manifest_sha256']:
                raise ValueError('Actual TRAIN source manifest differs from causal provenance')
        actual, ids = count_positions(report['batch'], contract, train_refs, unroll=4)
        counterfactual, initial = count_positions(report['batch'], contract, train_refs, unroll=1)
        if actual['target_positions'] != report['last_step']['denominators']['action']:
            raise ValueError('Source-derived action position count differs from measured denominator')
        for uid, values in ids.items():
            global_u4[uid].update(values)
        for uid, values in initial.items():
            global_u1[uid].update(values)
        ranks.append(dict(rank=rank, report_sha256=expected,
                          source_manifest_sha256=inputs['source_manifest_sha256'], actual_u4=actual,
                          counterfactual_same_first_queries_u1=counterfactual))
    result = dict(schema='tsbpp-matched-supervision-budget-audit-1',
        created_utc=datetime.now(timezone.utc).isoformat(), audit_source_sha256=sha(__file__),
        causal_time_contract_sha256=args.time_sha256, ranks=ranks,
        actual_global_u4_target_positions=sum(r['actual_u4']['target_positions'] for r in ranks),
        actual_global_u4_unique_episode_action_identities=sum(len(v) for v in global_u4.values()),
        counterfactual_global_u1_target_positions=sum(r['counterfactual_same_first_queries_u1']['target_positions'] for r in ranks),
        counterfactual_global_u1_unique_episode_action_identities=sum(len(v) for v in global_u1.values()),
        counterfactual_bpp_was_executed=False, targets_are_independent_trials=False,
        new_imitation_quality_certification=False, labels_generated=False,
        training_or_sampling_changed=False, benchmark_success_measured=False,
        interpretation='U4 supervises four overlapping H16 chunks separated by12 source steps. '
            '64 target positions per row correspond to52 unique episode action indices, '
            'with further duplication between query rows and ranks. '
            'U1 is an unexecuted counterfactual on the same first queries, not a runtime baseline. '
            'Counts do not establish equal compute, unique successful trials, label quality '
            'or full-epoch data exposure. Exact history/endpoint inputs also need matching controls.')
    args.out.mkdir(parents=True)
    shutil.copyfile(__file__, args.out / 'audit_source.py')
    (args.out / 'report.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='ascii')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axis = plt.subplots(figsize=(8.5, 4.5))
    labels = ['TS U4: measured sources', 'U1: same-query counterfactual']
    positions = [result['actual_global_u4_target_positions'], result['counterfactual_global_u1_target_positions']]
    identities = [result['actual_global_u4_unique_episode_action_identities'], result['counterfactual_global_u1_unique_episode_action_identities']]
    x = np.arange(2)
    axis.bar(x - .18, positions, width=.36, label='Supervised target positions')
    axis.bar(x + .18, identities, width=.36, label='Unique episode/action identities')
    axis.set(xticks=x, xticklabels=labels, ylabel='Count across two ranks',
             title='Action-source exposure: no BPP execution or success-rate claim')
    axis.legend()
    fig.tight_layout()
    fig.savefig(args.out / 'action_source_exposure.png', dpi=140)
    plt.close(fig)
    receipt = {name: sha(args.out / name) for name in ['audit_source.py', 'report.json', 'action_source_exposure.png']}
    (args.out / 'artifact_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='ascii')
    print(json.dumps(dict(status='read_only_source_count_audit_complete',
        actual_positions=result['actual_global_u4_target_positions'],
        actual_unique=result['actual_global_u4_unique_episode_action_identities'],
        counterfactual_positions=result['counterfactual_global_u1_target_positions'],
        counterfactual_unique=result['counterfactual_global_u1_unique_episode_action_identities'],
        artifacts=receipt)))


if __name__ == '__main__':
    main()
