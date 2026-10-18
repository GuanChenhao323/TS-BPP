"""Measurement-only wrapper around `train_ksp7.py --worker` (single process): per-step wall time, main-process wait for
the next batch, and either the CUDA host-sync sites (default) or a short torch.profiler window. It does not change the
model, losses, data, config or RNG use; run it on a prepared smoke directory on an otherwise idle GPU.

  CUDA_VISIBLE_DEVICES=<g> PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP_ROOT:$BPP_ROOT/deps/LIBERO:$BPP_ROOT/deps/robomimic \
      python tools/ksp7/checks/perf_probe.py RUN_DIR [--start 60] [--steps 10] [--profile]

Outputs in RUN_DIR: probe_timing.json (per-step times), probe_sync_sites.txt (syncs per step by source line, from
torch.cuda.set_sync_debug_mode) or probe_profile_*.txt/json (GPU-busy fraction, kernels per step), and probe_summary.json
(median / p90 step time outside the measurement window, median data wait, syncs per step). Rules: ENGINEERING_PERF.md.
"""
import argparse
import collections
import importlib.util
import json
import os
import statistics
import sys
import time
import traceback
import warnings
from pathlib import Path

import torch
import torch.utils.data.dataloader as dl

ap = argparse.ArgumentParser()
ap.add_argument('run', type=Path)
ap.add_argument('--start', type=int, default=60, help='first step of the measurement window')
ap.add_argument('--steps', type=int, default=10, help='steps in the measurement window')
ap.add_argument('--profile', action='store_true', help='torch.profiler window instead of sync-site attribution')
ap.add_argument('--launcher', type=Path, default=Path(__file__).resolve().parents[1] / 'train_ksp7.py')
args = ap.parse_args()
OUT = args.run
MAIN = os.getpid()
rec = dict(wait=[], t_ret=[])
state = dict(n=0, prof=None)
sync_sites = collections.Counter()
_orig_next = dl._BaseDataLoaderIter.__next__
_orig_showwarning = warnings.showwarning


def _record_sync(message, category, filename, lineno, file=None, line=None):
    if 'synchronizing' not in str(message):
        return _orig_showwarning(message, category, filename, lineno, file, line)
    frames = [f for f in traceback.extract_stack()[:-1]
              if 'site-packages' not in f.filename and 'perf_probe' not in f.filename and '/lib/python' not in f.filename]
    key = ' <- '.join(f'{f.filename.split("/run_sources/")[-1]}:{f.lineno} {f.line}' for f in frames[::-1][:3])
    sync_sites[key] += 1


def _start():
    if args.profile:
        torch.cuda.synchronize()
        state['prof'] = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
        state['prof'].__enter__()
    else:
        warnings.simplefilter('always')
        warnings.showwarning = _record_sync
        torch.cuda.set_sync_debug_mode('warn')


def _stop():
    if args.profile:
        torch.cuda.synchronize()
        p, state['prof'] = state['prof'], None
        p.__exit__(None, None, None)
        _dump_profile(p)
    else:
        torch.cuda.set_sync_debug_mode(0)
        warnings.showwarning = _orig_showwarning
        total = sum(sync_sites.values())
        with open(OUT / 'probe_sync_sites.txt', 'w') as f:
            f.write(f'steps={args.steps} total_syncs={total} per_step={total / args.steps:.1f}\n\n')
            for k, v in sync_sites.most_common():
                f.write(f'{v / args.steps:8.1f}/step  {k}\n')


def _dump_profile(p):
    ka = p.key_averages()
    (OUT / 'probe_profile_cuda.txt').write_text(ka.table(sort_by='self_cuda_time_total', row_limit=40))
    (OUT / 'probe_profile_cpu.txt').write_text(ka.table(sort_by='self_cpu_time_total', row_limit=40))
    iv = sorted((e.time_range.start, e.time_range.end) for e in p.events()
                if e.device_type == torch.autograd.DeviceType.CUDA)
    busy, cs, ce = 0.0, None, None                      # GPU busy = union of kernel / memcpy intervals
    for s, e in iv:
        if ce is None or s > ce:
            busy += 0.0 if ce is None else ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    busy += 0.0 if ce is None else ce - cs
    cpu = [e for e in p.events() if e.device_type == torch.autograd.DeviceType.CPU]
    wall = (max(e.time_range.end for e in cpu) - min(e.time_range.start for e in cpu)) if cpu else 0.0
    (OUT / 'probe_profile_summary.json').write_text(json.dumps(dict(
        steps=args.steps, wall_us=wall, gpu_busy_us=busy, gpu_busy_frac=busy / wall if wall else None,
        cuda_events_per_step=len(iv) / args.steps), indent=2))


def timed_next(self):
    if os.getpid() != MAIN or getattr(self, '_num_workers', 0) == 0:    # inner per-sample loaders run in the workers
        return _orig_next(self)
    if state['n'] == args.start:
        _start()
    if state['n'] == args.start + args.steps:
        _stop()
    t0 = time.perf_counter()
    batch = _orig_next(self)
    t1 = time.perf_counter()
    rec['wait'].append(t1 - t0)
    rec['t_ret'].append(t1)
    state['n'] += 1
    return batch


def _summary():
    (OUT / 'probe_timing.json').write_text(json.dumps(rec))
    t = rec['t_ret']
    st = [b - a for a, b in zip(t, t[1:])]
    lo, hi = args.start - 2, args.start + args.steps + 2              # measurement window (sync-debug / profiler cost)
    idx = [i for i in range(15, len(st)) if not lo <= i <= hi]
    if not idx:
        return
    out = dict(steps_measured=len(idx), median_step_s=statistics.median(st[i] for i in idx),
               p90_step_s=sorted(st[i] for i in idx)[int(0.9 * (len(idx) - 1))],
               median_data_wait_ms=1000 * statistics.median(rec['wait'][i + 1] for i in idx))
    sites = OUT / 'probe_sync_sites.txt'
    if sites.exists():
        out['syncs_per_step'] = float(sites.read_text().split('per_step=')[1].split()[0])
    (OUT / 'probe_summary.json').write_text(json.dumps(out, indent=2))
    print('probe summary:', json.dumps(out))


dl._BaseDataLoaderIter.__next__ = timed_next
spec = importlib.util.spec_from_file_location('ksp7_launcher', args.launcher)
mod = importlib.util.module_from_spec(spec)
sys.argv = [str(args.launcher), '--worker', '--out', str(OUT)]
try:
    spec.loader.exec_module(mod)          # imported under another name: the launcher's __main__ block does not run
    mod.worker(argparse.Namespace(out=OUT, worker=True, resume_state=None))
finally:
    _summary()
