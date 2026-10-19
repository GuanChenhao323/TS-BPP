"""Relational relocation (runbook Phase 1e, Phase 2 item 4; spec §4.2) - an eval condition, pure numpy.

`--relocation --relocation-param mode=relational`: the stage-1 grasp target AND its landmark (the object named in the pick-up
clause of the task name: `…_{on,next_to,in}_the_<landmark>_and_…`) are shifted by the SAME displacement (one shared candidate
list; the first candidate in bounds and collision-free for both); every other object stays where it is. A fixture landmark
(stove, cabinet, drawer), `table_center` or no relation -> no landmark: the grasp target moves alone (`landmark: None` +
reason). The default mode `independent` is ksp9.eval.relocation_plan / apply_relocation, unchanged.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence

import numpy as np

MODES = ('independent', 'relational')
# landmark phrase of a task name -> substring of the env's movable object name (LIBERO object names)
LANDMARK_ALIASES = {'cookie_box': 'cookies', 'ramekin': 'ramekin', 'plate': 'plate', 'black_bowl': 'black_bowl'}
_REL = re.compile(r'_(?:on|next_to|in)_the_(.+)$')


def landmark_phrase(task_name: str) -> Optional[str]:
    """The landmark phrase of the pick-up clause (the part before `_and_`), or None (no on / next_to / in relation)."""
    name = str(task_name).split('/')[-1].replace('_demo.hdf5', '').replace('.hdf5', '')
    clause = name.split('_and_')[0]
    m = _REL.search(clause)
    return m.group(1) if m else None


def resolve_landmark(phrase: Optional[str], movable: Sequence[str], target: str):
    """-> (env object name or None, reason)."""
    if phrase is None:
        return None, 'no_relation_in_pickup_clause'
    key = next((k for k in LANDMARK_ALIASES if phrase == k or phrase.endswith('_' + k) or phrase.startswith(k + '_')
                or k == phrase.split('_of_')[-1]), None)
    if key is None:
        return None, f'fixture_or_region:{phrase}'
    cands = [o for o in movable if LANDMARK_ALIASES[key] in o and o != target]
    if not cands:
        return None, f'not_movable:{phrase}'
    return sorted(cands)[0], 'ok'


def grasp_target(stages: Sequence[str]) -> Optional[str]:
    for s in stages:
        parts = str(s).split()
        if len(parts) >= 2 and parts[0].lower() == 'grasp':
            return parts[1]
    return None


def relational_targets(task_name: str, stages: Sequence[str], movable: Sequence[str]) -> Dict:
    target = grasp_target(stages)
    if target is None or target not in movable:
        return dict(target=None, landmark=None, phrase=None, reason='no_movable_grasp_target')
    phrase = landmark_phrase(task_name)
    landmark, reason = resolve_landmark(phrase, movable, target)
    return dict(target=target, landmark=landmark, phrase=phrase, reason=reason)


def relational_plan(rng: np.random.Generator, names: Sequence[str], obj_pos: np.ndarray, targets: Dict,
                    cfg: Dict) -> Dict:
    """One shared list of displacements (n_dir, 3) for the target and its landmark (lift_m on z)."""
    from ksp.eval.perturbations import displacement_candidates
    d = displacement_candidates(rng, float(cfg['distance_m']), int(cfg['n_directions']))
    disp = np.concatenate([d, np.full((len(d), 1), float(cfg['lift_m']))], 1)
    group = [targets['target']] + ([targets['landmark']] if targets.get('landmark') else [])
    idx = [list(names).index(n) for n in group]
    return dict(group=group, index=idx, displacements=disp, targets=targets)


def apply_relational(plan: Dict, snap: Dict, ops, cfg: Dict) -> Dict:
    """Teleport the group by the first shared displacement that keeps every member inside the (initial-layout) table bounds
    and collision-free; otherwise restore all and record applied False."""
    from ksp.eval.perturbations import in_bounds, table_bounds
    obj_pos = np.asarray(snap['obj_pos'], np.float64)
    obj_quat = np.asarray(snap['obj_quat'], np.float64)
    bounds = table_bounds(obj_pos[:, :2], float(cfg['table_margin_m']))
    t = plan['targets']
    rec = dict(kind='relocation', mode='relational', distance_m=float(cfg['distance_m']), target=t['target'],
               landmark=t.get('landmark'), landmark_phrase=t.get('phrase'), landmark_reason=t.get('reason'), objects=[])
    pos0 = {n: obj_pos[i].copy() for n, i in zip(plan['group'], plan['index'])}
    q0 = {n: obj_quat[i].copy() for n, i in zip(plan['group'], plan['index'])}
    chosen = None
    hits = {}
    for j, d in enumerate(np.asarray(plan['displacements'], np.float64)):
        new = {n: pos0[n] + d for n in plan['group']}
        if not all(in_bounds(p[:2], bounds) for p in new.values()):
            continue
        for n in plan['group']:
            ops.teleport(n, new[n], q0[n])
        # contacts between group members do not count: they move together, their relative pose is unchanged
        col = {}
        for n in plan['group']:
            c = ops.collisions(n)
            if not isinstance(c, bool):
                c = [b for b in (c or []) if not any(str(b).startswith(m) for m in plan['group'])]
            col[n] = c
        if not any(col.values()):
            chosen = (j, d, new)
            break
        for n, c in col.items():                         # diagnostics: who blocked the group
            for b in (c if isinstance(c, (list, tuple, set)) else [c]):
                if b:
                    hits[str(b)] = hits.get(str(b), 0) + 1
        for n in plan['group']:
            ops.teleport(n, pos0[n], q0[n])
    if chosen is None:
        rec.update(applied=False, reason='no_shared_collision_free_direction', blocking=hits,
                   objects=[dict(name=n, from_pos=pos0[n].tolist(), applied=False) for n in plan['group']])
        return rec
    j, d, new = chosen
    rec.update(applied=True, tried=j + 1, displacement=np.asarray(d).tolist(),
               objects=[dict(name=n, from_pos=pos0[n].tolist(), to_pos=np.asarray(new[n]).tolist(), applied=True)
                        for n in plan['group']])
    return rec


__all__ = ['MODES', 'LANDMARK_ALIASES', 'landmark_phrase', 'resolve_landmark', 'grasp_target', 'relational_targets',
           'relational_plan', 'apply_relational']
