#!/usr/bin/env python3
"""Diagnostics only: run tools/ksp/eval_run.py unchanged, but record the explicit-correspondence internals of every call
of ksp11.matcher.Correspondence.correspond (the dual-softmax match quality q over the current frame's patches, the key
frames' footprint weights omega, kinds, grid). Nothing in the method changes (the wrapped function returns exactly what
the original returns). Use with --n-envs 1 so each recorded call has batch size 1 and calls follow the trials in order.

usage: HEAT_OUT=DIR eval_heat.py <eval_run.py arguments ...>   -> DIR/heat_calls.npz (object arrays, one entry per call)
"""
import atexit
import os
import runpy
import sys
from pathlib import Path

import numpy as np

OUT = Path(os.environ['HEAT_OUT'])
OUT.mkdir(parents=True, exist_ok=True)
REC = dict(q=[], omega=[], kinds=[], grid=[], m_soft=[], kappa=[])


def _install():
    from ksp11 import matcher as M
    orig = M.Correspondence.correspond

    def correspond(self, X_cur, keys):
        st = orig(self, X_cur, keys)
        REC['q'].append(st['q'].detach().float().cpu().numpy())
        REC['omega'].append(keys['omega'].detach().float().cpu().numpy())
        REC['kinds'].append(keys['kinds'].detach().cpu().numpy() if hasattr(keys['kinds'], 'detach') else np.asarray(keys['kinds']))
        REC['grid'].append(int(keys['grid']))
        REC['m_soft'].append(st['m_soft'].detach().float().cpu().numpy())
        REC['kappa'].append(st['kappa'].detach().float().cpu().numpy())
        return st

    M.Correspondence.correspond = correspond


def _save():
    arr = {k: np.array(v + [None], dtype=object)[:-1] for k, v in REC.items()}
    np.savez(OUT / 'heat_calls.npz', **arr)
    print(f'[eval_heat] saved {len(REC["q"])} correspond calls -> {OUT / "heat_calls.npz"}', flush=True)


if __name__ == '__main__':
    _install()
    atexit.register(_save)
    script = Path(__file__).resolve().parent.parent / 'ksp' / 'eval_run.py'
    script = Path(os.environ.get('EVAL_RUN', str(script)))
    sys.argv = [str(script)] + sys.argv[1:]
    runpy.run_path(str(script), run_name='__main__')
