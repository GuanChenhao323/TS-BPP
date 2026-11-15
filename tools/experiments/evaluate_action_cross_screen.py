#!/usr/bin/env python3
"""Fixed epoch-2 EMA evaluation and paired Screen E screening decision."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
from pathlib import Path
import socket
import subprocess
import sys

import check_experiment_lock as checker
from nas_paths import normalize
from action_cross_screen import (REGISTRY, THRESHOLDS, check, environment,
                                 require, write)

EVAL_PATHS = [(key,) for key in (
    'policy_kind', 'transform', 'transform_params', 'keep_application', 'batching', 'perturbation',
    'perturbation_params', 'wrong_task_prompt', 'n_inits', 'n_envs', 'prompt_slots', 'seed', 'log_attention',
    'overlength', 'key_swap', 'belief', 'relocation', 'image_root', 'image_suffix', 'native_environment_seed',
    'native_prompt_sampler_seed', 'inputs', 'torch', 'python', 'max_steps', 'exec_action_horizon',
    'max_prompt_chunks', 'checkpoint_task', 'prompt_time_protocol')]
EVAL_PATHS += [('load', key) for key in ('state_key', 'model_config_overrides', 'strict_loading')]
EVAL_PATHS += [('ksp11', key) for key in ('switches', 'ksp10_switches', 'world_view_key', 'labels_root', 'knockout')]


def replace_argument(command, flag, value):
    command = list(command)
    if flag in command:
        command[command.index(flag) + 1] = str(value)
    else:
        command += [flag, str(value)]
    return command


def eval_command(reference, source, prep, checkpoint, digest, gpu, out):
    command = [sys.executable, str(source / 'tools/experiments/nas_runtime.py'), str(source / 'tools/ksp/eval_run.py')] + normalize(reference['command'][1:])
    command = [arg for arg in command if arg != '--allow-busy-gpu']
    for flag, value in [('--checkpoint', checkpoint), ('--checkpoint-sha256', digest), ('--out', out),
                        ('--gpu', gpu), ('--bpp-root', prep['bpp_root']), ('--state-key', 'ema_model'),
                        ('--batching', 'by-prompt'), ('--prompt-slots', 10)]:
        command = replace_argument(command, flag, value)
    return command


def trials(path):
    result = {}
    for file in sorted(path.glob('*/*.json')):
        value = checker.load(file)
        key = tuple(value[name] for name in ('task_uid', 'init_index', 'prompt_episode_uid', 'prompt_index'))
        require(key not in result and value['status'] == 'ok', 'Duplicate or incomplete evaluation trial')
        result[key] = value
    require(len(result) == 500, 'Both conditions must contain all 500 valid trials')
    return result


def prepare_evaluation_attempt(out):
    """Reuse complete success records; preserve and retry failed/incomplete attempts."""
    if not out.exists():
        return False
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            command = path.read_bytes().replace(b'\x00', b' ').decode(errors='replace')
        except OSError:
            continue
        require(not ('eval_run.py' in command and str(out) in command), 'Evaluation is still running: ' + str(out))
    try:
        record = checker.load(out / 'run.json')
        if record.get('status') == 'success':
            trials(out / 'trials')
            return True
    except (OSError, ValueError, KeyError):
        pass
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out.rename(out.with_name(out.name + '.incomplete.' + stamp))
    return False


def paired_report(baseline, candidate, condition):
    import numpy as np
    require(baseline.keys() == candidate.keys(), 'Actual task/init/prompt pairs differ')
    grouped, regressions, improvements = {}, [], []
    for key in sorted(baseline):
        old, new = baseline[key], candidate[key]
        # Also compare the actual applied reset relocation, not just its requested seed/distance.
        require(old.get('relocation') == new.get('relocation'), 'Applied relocation differs for ' + str(key))
        require(old['transform'] == new['transform'], 'Actual prompt frames differ for ' + str(key))
        a, b = int(old['success']), int(new['success'])
        grouped.setdefault(key[0], []).append((a, b))
        if a and not b:
            regressions.append(new['trial_id'])
        if b and not a:
            improvements.append(new['trial_id'])
    require(len(grouped) == 10 and all(len(rows) == 50 for rows in grouped.values()), 'Expected ten tasks x 50 inits')
    rng = np.random.default_rng(0)
    bootstrap = np.zeros(10000)
    per_task = {}
    for task, values in grouped.items():
        arr = np.asarray(values, dtype=np.float64)
        delta = arr[:, 1] - arr[:, 0]
        bootstrap += delta[rng.integers(0, len(delta), size=(10000, len(delta)))].sum(1) / 500
        per_task[task] = dict(reference_successes=int(arr[:, 0].sum()), candidate_successes=int(arr[:, 1].sum()), n=50)
    old_count = sum(v['reference_successes'] for v in per_task.values())
    new_count = sum(v['candidate_successes'] for v in per_task.values())
    require(old_count == {'clean': 303, 'reloc_0.05': 176}[condition], 'Reference success records changed')
    return dict(reference_successes=old_count, candidate_successes=new_count, n=500,
                difference_percentage_points=(new_count - old_count) / 5,
                paired_stratified_95_ci_percentage_points=(100 * np.quantile(bootstrap, [.025, .975])).tolist(),
                per_task=per_task, regressions=regressions, improvements=improvements,
                criterion_successes=THRESHOLDS[condition], passed=new_count >= THRESHOLDS[condition])


def evaluate(args):
    run = args.run.resolve()
    prep = check(run)
    source = Path(prep['source_root'])
    for rank in range(4):
        progress = checker.load(run / f'progress.rank{rank}.json')
        require(progress['completed_epochs'] == 2 and progress['gradient_steps'] == 13062 and
                progress['status'] == 'stopped_after_epoch', 'Four-rank screening training is incomplete')
    checkpoint = run / 'checkpoints/epoch_0002_ema.ckpt'
    digest = checker.sha(checkpoint)
    write(run / 'evaluation_checkpoint.json', dict(path=str(checkpoint), sha256=digest))
    sys.path.insert(0, str(source / 'implementation'))
    from ksp11 import config as C
    from ksp10 import config as C10
    cfg = checker.load(run / 'resolved_config.yaml')
    enc = C.resolve(cfg['model']['obs_encoder']['ksp11'])
    registration = checker.load(REGISTRY)
    env = environment(source, prep, run)
    env.pop('CUDA_VISIBLE_DEVICES', None)
    reports, failures = {}, {}
    for condition in THRESHOLDS:
        reference_dir = Path(prep['reference_eval']) / condition
        reference = checker.load(reference_dir / 'run.json')
        out = run / 'eval' / condition
        try:
            if not prepare_evaluation_attempt(out):
                out.parent.mkdir(parents=True, exist_ok=True)
                with (run / (condition + '_evaluation.log')).open('a') as stream:
                    subprocess.run(eval_command(reference, source, prep, checkpoint, digest, args.gpu, out),
                                   env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
            result = checker.load(out / 'run.json')
            require(result['checkpoint_sha256'] == digest, 'Evaluation checkpoint content differs')
            # Run the existing verifier with a condition-specific lock and registered method differences.
            lock = copy.deepcopy(checker.load(run / 'experiment_lock.json'))
            lock.update(reference_eval_run=str(reference_dir / 'run.json'),
                        eval_locked_paths=[list(path) for path in EVAL_PATHS],
                        evaluation_pairing=registration['evaluation_pairing'])
            variant = lock['approved_variants']['action_cross']
            variant['eval_overrides'] = [dict(path=list(path), value=normalize(checker.get(reference, path)))
                                       for path in EVAL_PATHS if normalize(checker.get(reference, path)) != checker.get(reference, path)] + [dict(path=['ksp11', 'switches'], value=C.switches(enc)),
                                         dict(path=['ksp11', 'ksp10_switches'], value=C10.switches(C.ksp10_view(enc)))]
            lock_path = run / (condition + '_eval_lock.json')
            write(lock_path, lock)
            ns = argparse.Namespace(lock=lock_path, variant='action_cross', config=None, preparation=None,
                                    source_root=None, verify_assets=False, normalizer=None, selection=None,
                                    check_environment=False, eval_run=out / 'run.json', eval_trials=out / 'trials')
            errors, checked = checker.check(ns)
            require(not errors, '\n'.join(errors))
            reports[condition] = paired_report(trials(reference_dir / 'trials'), trials(out / 'trials'), condition)
            reports[condition]['checks'] = checked
        except Exception as exc:
            failures[condition] = f'{type(exc).__name__}: {exc}'
    complete = len(reports) == 2 and not failures
    write(run / 'screening_result.json', dict(status='complete' if complete else 'incomplete',
          passed=complete and all(r['passed'] for r in reports.values()), conditions=reports, failures=failures,
          checkpoint_sha256=digest, formal_training_started=False,
          data_comparison=checker.load(run / 'asset_preflight.json')))
    require(complete, 'Both complete paired evaluations are required: ' + str(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    evaluate(args)


if __name__ == '__main__':
    main()
