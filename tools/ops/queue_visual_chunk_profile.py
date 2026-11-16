"""Queue complete single-query chunk profiles on a genuinely idle GPU.

The active formal run is never signalled, edited, resumed or replaced. This
compares execution chunk sizes, not batch size or scientific input changes.
"""

import sys
from pathlib import Path

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import statistics
import subprocess
import time


def publish(path, record):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n', encoding='ascii')
    temporary.replace(path)


def idle_devices():
    result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
        '--format=csv,noheader,nounits'], check=True, capture_output=True, text=True)
    return [gpu for gpu, memory, utilization in
        (tuple(int(value.strip()) for value in line.split(',')) for line in result.stdout.splitlines())
        if memory <= 8 and utilization == 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--python', type=Path, required=True)
    parser.add_argument('--profile-tool', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=20)
    args = parser.parse_args()
    if args.output.exists() or args.steps < 10:
        raise ValueError('Require a fresh queue directory and at least ten real updates per profile')
    prepared = json.loads((args.run / 'preparation.json').read_text())
    source = Path(prepared['source_root'])
    bound_paths = [args.run / 'resolved_config.yaml', args.run / 'normalizer.pkl',
        args.profile_tool, args.profile_tool.parent / 'check_native_policy.py',
        args.profile_tool.parent / 'profile_bpp_native_step.py']
    bound_hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in bound_paths}
    if bound_hashes[str(args.run / 'resolved_config.yaml')] != prepared['config_sha256']:
        raise ValueError('Formal configuration differs from the preparation receipt')
    args.output.mkdir(parents=True)
    recipe = args.output / 'recipe'
    recipe.mkdir()
    (recipe / 'resolved_config.yaml').symlink_to(args.run / 'resolved_config.yaml')
    (recipe / 'normalizer.pkl').symlink_to(args.run / 'normalizer.pkl')
    record = dict(status='waiting_for_idle_gpu', pid=os.getpid(),
        started_utc=datetime.now(timezone.utc).isoformat(), formal_run=str(args.run),
        frozen_source=str(source), chunks=[64, 128], steps_per_candidate=args.steps,
        profiler_sha256=hashlib.sha256(args.profile_tool.read_bytes()).hexdigest(),
        bound_file_sha256=bound_hashes,
        active_training_modified=False, results=[],
        scope='complete-model execution profiles; no batch, loss or module changes; not task success')
    publish(args.output / 'status.json', record)
    while True:
        idle = idle_devices()
        if idle:
            gpu = idle[0]
            break
        time.sleep(30)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(source / 'implementation') + ':'
        + str(args.profile_tool.parent) + ':/home/guanchenhao/BPP', PYTHONDONTWRITEBYTECODE='1')
    for chunk in record['chunks']:
        if any(hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest
                for path, digest in bound_hashes.items()):
            record.update(status='failed', reason='Bound recipe or profiler changed while queued')
            publish(args.output / 'status.json', record)
            return 1
        output = args.output / ('chunk' + str(chunk))
        command = [str(args.python), '-u', str(args.profile_tool), '--run', str(recipe),
            '--source-root', str(source), '--out', str(output), '--gpu', str(gpu),
            '--temporal-visual', '--visual-chunk-size', str(chunk),
            '--microbatch-size', '100', '--steps', str(args.steps)]
        record.update(status='profiling', gpu=gpu, current_chunk=chunk, command=command)
        publish(args.output / 'status.json', record)
        with (args.output / ('chunk' + str(chunk) + '.log')).open('wb', buffering=0) as stream:
            result = subprocess.run(command, env=env, stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT)
        report_path = output / 'report.json'
        if result.returncode != 0 or not report_path.exists():
            record.update(status='failed', exit_code=result.returncode,
                reason='Profiler did not exit cleanly; preserve logs and do not apply a candidate')
            publish(args.output / 'status.json', record)
            return 1
        report = json.loads(report_path.read_text())
        if report['status'] != 'complete' or report['optimizer_state_step_counts'] != [args.steps]:
            record.update(status='failed', reason='Incomplete declared optimizer updates')
            publish(args.output / 'status.json', record)
            return 1
        record['results'].append(dict(chunk=chunk, gpu=gpu,
            median_update_seconds=statistics.median(row['total_seconds'] for row in report['steps'][1:]),
            peak_allocated_gib=max(row['peak_cuda_allocated_bytes'] for row in report['steps']) / 2**30,
            task_sequence=[row['task_uid'] for row in report['steps']],
            prompt_sequence=[row['prompt_uid'] for row in report['steps']]))
        publish(args.output / 'status.json', record)
    if (record['results'][0]['task_sequence'] != record['results'][1]['task_sequence']
            or record['results'][0]['prompt_sequence'] != record['results'][1]['prompt_sequence']):
        record.update(status='failed', reason='Chunk candidates used different prompt/task batches')
        publish(args.output / 'status.json', record)
        return 1
    record.update(status='complete_profiles_not_applied', finished_utc=datetime.now(timezone.utc).isoformat())
    publish(args.output / 'status.json', record)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
