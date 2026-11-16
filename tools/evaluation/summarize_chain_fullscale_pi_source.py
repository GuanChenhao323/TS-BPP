"""Read-only full P-I source coverage summary and native-fact visualization.

This is post-publication reporting, never a model-readiness gate. Native source
coverage is distinct from actual predicted-stage loss admission during training.
"""

import sys
from pathlib import Path

import argparse
from collections import Counter
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Preserve existing source summary artifacts')
    if sha256(args.manifest) != args.manifest_sha256:
        raise ValueError('P-I publication changed')
    ontology = json.loads(args.manifest.read_text())
    if (ontology['status'] != 'complete' or ontology['approval_id'] != 'A05-user-20261003-fullscale-P-I'
            or ontology['schema'] != 'tsbpp-native-instantaneous-condition-event-P-I-1'):
        raise ValueError('Require the explicitly approved completed full-scale P-I publication')
    source_path = Path(ontology['source_predicate_manifest'])
    if sha256(source_path) != ontology['source_predicate_sha256']:
        raise ValueError('Pinned raw physical source changed')
    source = json.loads(source_path.read_text())
    receipt = source_path.parent / 'episodes.jsonl'
    coverage_path = args.manifest.parent / 'coverage.json'
    if (source['status'] != 'complete' or source['episodes'] != 7775
            or sha256(receipt) != source['episodes_sha256']
            or sha256(coverage_path) != ontology['coverage_sha256']):
        raise ValueError('Require exact full Chain source and immutable coverage receipts')
    records = [json.loads(line) for line in receipt.read_text().splitlines()]
    coverage = json.loads(coverage_path.read_text())
    by_uid = {row['episode_uid']: row for row in records}
    if (len(records) != 7775 or len(by_uid) != 7775 or len(coverage) != 7775
            or len({row['episode_uid'] for row in coverage}) != 7775
            or {row['episode_uid'] for row in coverage} != set(by_uid)):
        raise ValueError('Source and coverage must describe the same exact 7775 selected episodes')
    tasks = {}
    role_status, role_events = {}, {}
    for row in coverage:
        record = by_uid[row['episode_uid']]
        if row['role'] != record['role'] or row['task_uid'] != record['task_uid']:
            raise ValueError('Coverage role or native task binding changed')
        uid, count = record['task_uid'], len(record['atoms'])
        if uid in tasks and tasks[uid] != count:
            raise ValueError('One native task cannot change its goal-atom count across episodes')
        tasks[uid] = count
        role_status.setdefault(row['role'], Counter())[row['status']] += 1
        event_key = str(len(row['raw_event_intervals'])) if row['status'] == 'supported' else 'masked'
        role_events.setdefault(row['role'], Counter())[event_key] += 1
    if len(tasks) != 311 or {role: sum(counts.values()) for role, counts in role_status.items()} != {'train': 6220, 'val': 1555}:
        raise ValueError('Reported task or TRAIN/VAL cardinality differs from the approved full source')
    summary = dict(schema='tsbpp-full-chain-P-I-source-summary-1', status='complete',
        P_I_manifest=str(args.manifest), P_I_sha256=args.manifest_sha256,
        source_sha256=ontology['source_predicate_sha256'], task_count=len(tasks), episodes=7775,
        native_goal_atom_count_per_task=dict(Counter(tasks.values())),
        compiler_status_per_role={role: dict(counts) for role, counts in role_status.items()},
        raw_event_count_per_role={role: dict(counts) for role, counts in role_events.items()},
        available_physical_rows=sum(row['available_physical_rows'] for row in coverage),
        unsupported_terminal_images=7775,
        supported_episode_semantics='Monotone native condition patterns; may contain zero events',
        event_admission_at_predicted_stages='Not measured here; use actual training logs',
        visual_observability='Unverified', policy_performance='Not measured',
        producer_sha256=sha256(Path(__file__)))
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    atom_counts = Counter(tasks.values())
    atoms = sorted(atom_counts)
    axes[0, 0].bar([str(count) for count in atoms], [atom_counts[count] for count in atoms])
    axes[0, 0].set(title='Native goal atoms per selected task', xlabel='Atom count', ylabel='Tasks')
    statuses = sorted({status for counts in role_status.values() for status in counts})
    for offset, role in enumerate(('train', 'val')):
        axes[0, 1].bar(np.arange(len(statuses)) + offset * .35,
            [role_status[role][status] / sum(role_status[role].values()) for status in statuses],
            width=.35, label=role.upper())
    axes[0, 1].set(xticks=np.arange(len(statuses)) + .175,
        xticklabels=[status.replace('_', '\n') for status in statuses],
        title='Unchanged P-I compiler coverage', ylabel='Fraction of role episodes', ylim=(0, 1))
    axes[0, 1].legend()
    event_keys = sorted({key for counts in role_events.values() for key in counts})
    for offset, role in enumerate(('train', 'val')):
        axes[1, 0].bar(np.arange(len(event_keys)) + offset * .35,
            [role_events[role][key] / sum(role_events[role].values()) for key in event_keys],
            width=.35, label=role.upper())
    axes[1, 0].set(xticks=np.arange(len(event_keys)) + .175, xticklabels=event_keys,
        title='Raw events in compiler-supported episodes', xlabel='Event count / masked episode',
        ylabel='Fraction of role episodes', ylim=(0, 1))
    axes[1, 0].legend()
    candidates = [row for row in coverage if row['role'] == 'train' and row['status'] == 'supported'
        and len(row['raw_event_intervals']) == 2]
    if candidates:
        row = candidates[0]
        record = by_uid[row['episode_uid']]
        arrays_path = (source_path.parent / record['arrays_path']).resolve()
        if not arrays_path.is_relative_to(source_path.parent.resolve()) or sha256(arrays_path) != record['arrays_sha256']:
            raise ValueError('Native example arrays escaped or changed')
        with np.load(arrays_path, allow_pickle=False) as arrays:
            for column, atom in enumerate(record['atoms']):
                axes[1, 1].step(arrays['observation_time'], arrays['predicate_values'][:, column],
                    where='post', label=' '.join(atom), linestyle='-' if column == 0 else '--')
        for left, right in row['raw_event_intervals']:
            axes[1, 1].axvspan(left, right, color='black', alpha=.2)
        axes[1, 1].set(title='One existing two-event TRAIN source (native facts)',
            xlabel='Exact saved successor-state clock (s)', ylabel='Instantaneous goal truth',
            yticks=(0, 1), ylim=(-.1, 1.1))
        axes[1, 1].legend(fontsize=7)
        summary['two_event_example_uid'] = row['episode_uid']
    else:
        axes[1, 1].text(.5, .5, 'No supported two-event TRAIN source', ha='center', va='center')
        axes[1, 1].set_axis_off()
    fig.suptitle('Offline physical label coverage; no model or recovery-performance claim')
    fig.tight_layout()
    args.output.mkdir(parents=True, exist_ok=False)
    fig.savefig(args.output / 'source_coverage.png', dpi=150)
    plt.close(fig)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='ascii')
    print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
