"""Audit complete author-reference shards before publishing an aggregate score."""

import sys
from pathlib import Path


import argparse
from datetime import datetime, timezone
import hashlib
import json


def read_record(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def summarize(launch_path):
    launch, launch_hash = read_record(launch_path)
    expected = launch['expected_task_uids']
    if len(expected) != 10 or len(set(expected)) != 10 or launch['expected_trials'] != 500:
        raise ValueError('Expected a fixed ten-task, 500-trial author reference')
    # Older Combination launch receipts predate the explicit protocol record.
    # Keep their exact pinned contract; new launchers record the checkpoint config.
    protocol = launch.get('reference_protocol', dict(
        seed=2, checkpoint_task='liberogen_spatial_combination',
        checkpoint_sha256='74e0f841f3b86f1383adda23dab59fddee8806a4bcb5685ed7f826afb320c097',
        max_steps=550, n_inits=50, n_envs=10))
    if (protocol['n_inits'] != 50 or protocol['n_envs'] != 10
            or protocol['checkpoint_task'] not in {'liberogen_spatial_combination', 'liberogen_goal_chain'}
            or protocol['max_steps'] < 1):
        raise ValueError('Invalid complete-reference protocol')
    tasks, provenance, pending = [], [], []
    legacy_attention_note = False
    for worker in launch['workers']:
        path = Path(worker['result'])
        if not path.exists():
            pending.append(dict(rank=worker['rank'], status='no_report'))
            continue
        report, digest = read_record(path)
        legacy_attention_note |= 'may select a different attention kernel' in report.get(
            'runner_execution_settings', {}).get('attention_note', '')
        if report['status'] == 'failed':
            raise ValueError(f"Worker {worker['rank']} failed: {report.get('error')}")
        if report['status'] != 'success':
            pending.append(dict(rank=worker['rank'], status=report['status'],
                                completed_tasks=len(report.get('tasks', []))))
            continue
        if (report['purpose'] != 'reference_evaluation' or report['seed'] != protocol['seed']
                or report['checkpoint_task'] != protocol['checkpoint_task']
                or report['n_inits'] != 50 or report['n_envs'] != 10
                or report['max_steps_before_native_gripper_settling'] != protocol['max_steps']
                or report['policy_or_normalizer_fitting'] or report['cache_created']
                or report['checkpoint_observed_sha256'] != protocol['checkpoint_sha256']
                or report['strict_loading'] != dict(missing=[], unexpected=[])):
            raise ValueError('A completed worker differs from the fixed reference protocol')
        if {t['task_uid'] for t in report['tasks']} != {i['task_uid'] for i in report['inputs']}:
            raise ValueError('Completed tasks differ from the worker input manifests')
        for task in report['tasks']:
            scores = {key: value for key, value in task['metrics'].items() if key.startswith('score/')}
            indices = [int(key.rsplit('_', 1)[-1]) for key in scores]
            if (sorted(indices) != list(range(50)) or any(s not in (0, 1) for s in scores.values())
                    or task['trials'] != 50 or task['successes'] != sum(scores.values())):
                raise ValueError('Require exactly one binary score for every initial-state index 0..49')
            tasks.append(dict(task_uid=task['task_uid'], successes=task['successes'], trials=50,
                              success_fraction=task['successes'] / 50,
                              elapsed_seconds=task['elapsed_seconds'], media=task['media']))
        provenance.append(dict(rank=worker['rank'], report=str(path), report_sha256=digest,
                               peak_allocated_bytes=report['peak_allocated_bytes'],
                               peak_reserved_bytes=report['peak_reserved_bytes']))
    if pending:
        return dict(status='pending', workers=pending,
                    note='No aggregate score is published before all planned workers complete')
    if len(tasks) != 10 or {t['task_uid'] for t in tasks} != set(expected):
        raise ValueError('Final results do not cover the ten planned tasks exactly once')
    successes = sum(t['successes'] for t in tasks)
    return dict(status='success', created_utc=datetime.now(timezone.utc).isoformat(),
                launch=str(launch_path), launch_sha256=launch_hash, workers=provenance,
                tasks=sorted(tasks, key=lambda t: t['task_uid']), trials=500, successes=successes,
                success_fraction=successes / 500,
                macro_task_success_fraction=sum(t['success_fraction'] for t in tasks) / 10,
                reference_protocol=protocol,
                interpretation=f"Single published seed-{protocol['seed']} author checkpoint reference; not multi-training-seed paper reproduction or TS-BPP results",
                prompting='Native numeric demo order; first ten prompts reused across five chunks of initial states',
                reporting_correction=('The worker attention_note was overly cautious: pinned native _mha_block hardcodes need_weights=True; disabling visualization only suppresses returned weights/plots here'
                                      if legacy_attention_note else None),
                attention_evidence='BPP/behavior_prompting/train_network/model/common/transformer_decoder_with_attention.py:142',
                summary_tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.launch)
    if report['status'] == 'success':
        with args.out.open('x') as stream:
            json.dump(report, stream, indent=2)
            stream.write('\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
