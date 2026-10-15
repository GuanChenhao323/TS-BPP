"""§K.1 natural-mess prompts: held-out prompt demos whose redundancy is REAL (not a synthetic transform).

A demo is 'messy' if the v8 Tier-1 compiler (ksp7.effects, default config) rejects or merges at least one of its
contact pairs (short / failed grasp, re-grasp at the same spot, touch, set down and picked up again) or if it holds
a natural dwell: >= `dwell_s` seconds without EE motion (< `still_m` per step) and without a gripper change, away
from the first / last `edge_s` seconds. The selection reads only the stored demo (full episode, no time-protocol
shift), so every model is evaluated on the SAME prompt demos.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

CONTROL_HZ = 20


def _max_dwell_steps(pos: np.ndarray, grip: np.ndarray, still_m: float, edge: int) -> int:
    T = len(pos)
    if T < 2:
        return 0
    still = np.zeros(T, dtype=bool)
    still[1:] = (np.linalg.norm(np.diff(pos, axis=0), axis=1) < still_m) & (np.sign(grip[1:]) == np.sign(grip[:-1]))
    best, t = 0, 0
    while t < T:                                   # whole still runs that start and end away from the demo's edges
        if not still[t]:
            t += 1
            continue
        start = t
        while t < T and still[t]:
            t += 1
        if start > edge and t - 1 < T - 1 - edge:
            best = max(best, t - start)
    return best


def mess_record(actions: np.ndarray, ee_pos: Optional[np.ndarray] = None, ee_ori: Optional[np.ndarray] = None, *,
                dwell_s: float = 2.0, still_m: float = 1e-3, edge_s: float = 1.0) -> Dict:
    """-> dict(mess, reasons, max_dwell_s, n_pairs). Raw (T, 10) actions (absolute EE targets + gripper)."""
    from ksp7.effects import effect_plan
    a = np.asarray(actions, dtype=np.float64)
    pos = np.asarray(ee_pos, dtype=np.float64)[:, :3] if ee_pos is not None else a[:, :3]
    ori = np.asarray(ee_ori, dtype=np.float64)[:, :6] if ee_ori is not None else a[:, 3:9]
    ep = effect_plan(a, pos, ori)
    reasons = sorted({p['reason'] for p in ep.pairs if p.get('reason')})
    dwell = _max_dwell_steps(pos, a[:, 9], still_m, int(edge_s * CONTROL_HZ))
    if dwell >= int(round(dwell_s * CONTROL_HZ)):
        reasons.append('dwell')
    return dict(mess=bool(reasons), reasons=reasons, max_dwell_s=dwell / CONTROL_HZ, n_pairs=len(ep.pairs))


def natural_mess_pool(psource, **kw) -> Dict:
    """-> dict(indices=[prompt indices of messy demos, native order], records={episode_uid: mess_record})."""
    rb = psource.sampler.prepared_replay_buffer
    out, recs = [], {}
    for i in range(psource.n_prompts):
        _, s, e = psource._bounds(i)
        actions = np.asarray(rb['action'][s:e])
        low = {}
        for key in ('ee_pos', 'ee_ori'):
            try:
                low[key] = np.asarray(rb[key][s:e])
            except (KeyError, IndexError, ValueError):
                low[key] = None
        rec = mess_record(actions, low['ee_pos'], low['ee_ori'], **kw)
        recs[psource.episode_uid(i)] = rec
        if rec['mess']:
            out.append(i)
    return dict(indices=out, records=recs)


__all__ = ['mess_record', 'natural_mess_pool']
