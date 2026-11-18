"""Run complete LIBERO tasks on persistent, independently scheduled GPU workers."""
from __future__ import annotations

import copy
import os
from pathlib import Path
import sys

from tools.training.cache import read, write
from tools.training.config import require
from tools.ksp import eval_run


def shared_options(args):
    # Only these fields are consumed per task by rollout_task. Everything used
    # during model / prompt / simulator setup must agree before reusing it.
    return {k: v for k, v in vars(args).items()
            if k not in ('out', 'gpu', 'label', 'relocation', 'relocation_param')}


def worker_args(command, gpu, out):
    argv = list(command)
    argv[argv.index('--gpu') + 1] = str(gpu)
    argv[argv.index('--out') + 1] = str(out)
    return argv


def run_worker(plan, attempt, rank):
    gpu = plan['gpus'][rank]
    work = attempt / f'gpu_{gpu}'
    commands = plan['commands']
    parser = eval_run.argument_parser()
    options = {name: parser.parse_args(argv) for name, argv in commands.items()}
    first = next(iter(options.values()))
    for opts in options.values():
        require(shared_options(opts) == shared_options(first), 'Incompatible evaluator setup across conditions')
        mode = eval_run.parse_kv(opts.relocation_param).get('mode', 'independent')
        require(mode in ('independent', 'relational'), f'Unknown relocation mode {mode}')

    def dispatch(records, base, worker_run, rollout):
        by_uid = {r['task_uid']: r for r in records}
        for i, job in enumerate(plan['jobs']):
            try:
                (attempt / f'claim_{i}').touch(exist_ok=False)
            except FileExistsError:
                continue
            name, uid, stem = job['condition'], job['uid'], job['stem']
            opts = options[name]
            record = by_uid[uid]
            require(Path(eval_run.canonical_path(record)).stem == stem, f'Task stem mismatch: {uid}')
            args = copy.copy(base)
            args.out = work / f'job_{i}'
            args.relocation, args.relocation_param = opts.relocation, opts.relocation_param
            args.label = opts.label
            label = args.label or eval_run.condition_label(args)
            argv = worker_args(commands[name], gpu, args.out) + ['--task-filter', stem]
            manifest = dict(worker_run, tasks=[], command=[worker_run['command'][0], *argv],
                            label=label, relocation=dict(enabled=args.relocation,
                            params=eval_run.parse_kv(args.relocation_param)), started_utc=eval_run.utc())
            rows = []
            print(f'GPU {gpu}: {name} {stem}', flush=True)
            rollout(record, args, label, manifest, lambda: None, rows)
            task_dir = args.out / 'trials' / stem
            require(len(rows) == args.n_inits and all(r['status'] == 'ok' for r in rows),
                    f'Incomplete task: {name} {stem}')
            require(not (work / 'forbidden-replay-cache').exists(), 'Unexpected replay cache')
            manifest.update(status='success', finished_utc=eval_run.utc(), plan_id=job['plan_id'],
                            gpu=gpu, worker_dir=str(work), init_order=[r['init_index'] for r in rows])
            # The receipt travels with the JSON and NPZ files in a single rename.
            # Its suffix keeps existing trial glob patterns unchanged.
            write(task_dir / '.shard', manifest)
            task_dir.rename(opts.out / 'trials' / stem)

    argv = worker_args(next(iter(commands.values())), gpu, work)
    eval_run.main(argv, dispatch_tasks=dispatch)


if __name__ == '__main__':
    path = Path(sys.argv[1])
    run_worker(read(path), path.parent, int(os.environ['LOCAL_RANK']))
