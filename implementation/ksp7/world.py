"""v8.2 (design/v8_insight_fable.md §M): "a key is a change of the world that persists; progress is which persistent
changes the live scene shows". Pure numpy (unit tested on CPU).

* candidates      where a change could be: a 1 Hz grid of event steps plus every gripper-command crossing, plus the
                  FINAL candidate; candidate b has a PRE frame b - 10 and a POST frame b + 10.
* world_labels    training-only targets from the offline object-state sidecar (tools/ksp7/gen_k8_world_sidecar.py):
                  per candidate the world change, its kind (GRASP / PLACE / NONE), persistence to the end of the demo,
                  and the TEACHER keys (a persisting change, or a grasp whose release persists, plus FINAL).
* targets         "does scene t show the changed state of key k" for query rows (another demo of the task) and self
                  rows (the prompt's own frames), revocable by definition (a dropped object is not held / not placed).
* compile_keys    the test-time rule that turns the learned effect function E into keys (no task thresholds: 0.5 on
                  probabilities, one chunk, BPP's 40-step padding).
* align_keys      compiled keys -> teacher keys (same kind, |db| <= one chunk).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from .prompt_plan import _gripper_signs

KIND_GRASP, KIND_PLACE, KIND_FINAL, KIND_NONE = 0, 1, 2, 3
KIND_NAMES = ('grasp', 'place', 'final', 'none')
CT_GRID, CT_CLOSE, CT_OPEN, CT_FINAL = 0, 1, 2, 3
MAX_KEYS = 8

DEFAULT_WORLD = dict(chunk=20, offset=10, max_cand=32, gripper_threshold=0.5, final_gap=40,
                     eps_pos=0.01, eps_rot_deg=10.0, eps_joint=0.02,          # "changed"
                     epsf_pos=0.02, epsf_rot_deg=10.0, epsf_joint=0.02,       # "the same state" (persistence, targets)
                     held_fill=3, final_window=10,
                     # §L/§M.11: a key's action chunk is sampled by PATH LENGTH (+-arc_half_m around the event; |dpos|
                     # + arc_rot_m_per_rad x rotation + arc_grip_m x gripper switch per delta action), each sample the
                     # aggregate of its path interval, so tempo and pauses cannot leak through it (E1: speed_0.5
                     # -14.8 pt with the step chunk); frames stay at b -/+ offset steps
                     # arc_half_m = half of the frozen per-suite window (median native-window path length at gripper
                     # crossings of the training demos, clamped to [2, 6] cm; k8_world_stats.py -> --arc-window-m)
                     chunk_mode='arc', arc_half_m=0.075, arc_rot_m_per_rad=0.05, arc_grip_m=0.01,
                     # raw LIBERO actions are NORMALISED OSC_POSE commands (robosuite osc_pose output_max): one unit =
                     # 0.05 m of set-point offset (position) / 0.5 rad (rotation) per step
                     act_pos_unit_m=0.05, act_rot_unit_rad=0.5,
                     # kinematic holding (the sim grasp check misses rim grasps of bowls): while the gripper is closed,
                     # an object that keeps its offset to the EE within hold_rel_m and is carried >= hold_move_m is held
                     hold_rel_m=0.02, hold_move_m=0.02)


# ------------------------------------------------------------------------------------------------ candidates
def candidates(actions: np.ndarray, cfg: Optional[dict] = None) -> Dict[str, np.ndarray]:
    """-> steps (C,), types (C,) CT_*, pre (C,), post (C,), T. The last candidate is FINAL (b = T - 1 - offset)."""
    c = dict(DEFAULT_WORLD)
    c.update(cfg or {})
    a = np.asarray(actions, dtype=np.float64)
    T = len(a)
    off, ch = int(c['offset']), int(c['chunk'])
    s = _gripper_signs(a, float(c['gripper_threshold']))
    closes = [t for t in range(1, T) if s[t - 1] < 0 < s[t]]
    opens = [t for t in range(1, T) if s[t - 1] > 0 > s[t]]
    final_b = max(0, T - 1 - off)
    # crossings up to the last step (demos often end < 0.5 s after the release); FINAL stays the last candidate
    cross = {t: CT_CLOSE for t in closes if t < T - 1}
    cross.update({t: CT_OPEN for t in opens if t < T - 1})
    grid = [ch * i for i in range(1, max(0, (T - 1 - off)) // ch + 1) if ch * i < final_b and ch * i not in cross]
    room = int(c['max_cand']) - 1 - len(cross)
    if room < len(grid):                                  # subsample the grid, never drop crossings or FINAL
        keep = np.unique(np.round(np.linspace(0, len(grid) - 1, max(room, 0))).astype(np.int64)) if room > 0 else []
        grid = [grid[i] for i in keep]
    items = sorted([(t, CT_GRID) for t in grid] + list(cross.items()))
    items.append((final_b, CT_FINAL))
    steps = np.asarray([t for t, _ in items], dtype=np.int64)
    types = np.asarray([k for _, k in items], dtype=np.int64)
    pre = np.clip(steps - off, 0, T - 1)
    post = np.clip(steps + off, 0, T - 1)
    post[-1] = T - 1
    return dict(steps=steps, types=types, pre=pre, post=post, T=np.int64(T))


def self_steps(T: int, cfg: Optional[dict] = None) -> np.ndarray:
    """Scene frames used for the self rows and the compile: one frame per second (10 + 20 i) and the final frame."""
    c = dict(DEFAULT_WORLD)
    c.update(cfg or {})
    ch, off = int(c['chunk']), int(c['offset'])
    s = list(range(off, T - 1, ch)) + [T - 1]
    return np.unique(np.asarray(s, dtype=np.int64))


def frame_layout(cand: Dict[str, np.ndarray], cfg: Optional[dict] = None) -> Dict[str, np.ndarray]:
    """Unique prompt frames (steps) and index maps: pre_index / post_index (C,), self_index (S,) into frame_steps."""
    T = int(cand['T'])
    ss = self_steps(T, cfg)
    fs = np.unique(np.concatenate([cand['pre'], cand['post'], ss]).astype(np.int64))
    idx = {int(f): i for i, f in enumerate(fs)}
    return dict(frame_steps=fs, pre_index=np.asarray([idx[int(x)] for x in cand['pre']], np.int64),
                post_index=np.asarray([idx[int(x)] for x in cand['post']], np.int64),
                self_index=np.asarray([idx[int(x)] for x in ss], np.int64), self_steps=ss)


def step_lengths(actions: np.ndarray, rot_m_per_rad: float = 0.05, grip_m: float = 0.01,
                 gripper_threshold: float = 0.5, pos_unit_m: float = 0.05, rot_unit_rad: float = 0.5) -> np.ndarray:
    """(T,) path length of every raw DELTA action [dpos, drot rot6d, gripper] (ksp.data.timewarp convention):
    |dpos| + rot_m_per_rad * angle(drot) + grip_m * |change of the debounced gripper sign| (a full close or open = 2
    units = 2 grip_m, so the event is represented in the chunk). A pause (zero delta, held gripper) has length 0."""
    from ksp.data.timewarp import rot6d_to_matrix
    a = np.asarray(actions, dtype=np.float64)
    R = rot6d_to_matrix(a[:, 3:9])
    ang = np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0))
    sg = _gripper_signs(a, gripper_threshold)
    dg = np.zeros(len(a))
    dg[1:] = np.abs(np.diff(sg))
    return (float(pos_unit_m) * np.linalg.norm(a[:, :3], axis=1) + float(rot_m_per_rad) * float(rot_unit_rad) * ang
            + float(grip_m) * dg)


def native_window_lengths(actions: np.ndarray, cand: Dict[str, np.ndarray], cfg: Optional[dict] = None) -> np.ndarray:
    """Path length of the native step window b - offset ... b + offset - 1 at every gripper crossing (for the
    frozen per-suite chunk window, §M.11)."""
    c = dict(DEFAULT_WORLD)
    c.update(cfg or {})
    ell = step_lengths(actions, float(c['arc_rot_m_per_rad']), float(c['arc_grip_m']), float(c['gripper_threshold']),
                       float(c['act_pos_unit_m']), float(c['act_rot_unit_rad']))
    T, off = len(ell), int(c['offset'])
    out = [ell[max(0, int(b) - off):min(T, int(b) + off)].sum() for b, t in zip(cand['steps'], cand['types'])
           if t in (CT_CLOSE, CT_OPEN)]
    return np.asarray(out, dtype=np.float64)


def _aggregate_interval(a: np.ndarray, ell: np.ndarray, c0: np.ndarray, lo: float, hi: float, fallback: int):
    """One chunk sample = the aggregate of every delta action whose path segment [c0_t, c0_t + ell_t) overlaps
    [lo, hi): positions summed by overlap fraction, rotations scaled (axis-angle) and composed in time order, gripper
    = the last overlapping step (as ksp.data.timewarp.warp_actions does for speed warps)."""
    from ksp.data.timewarp import _scaled_rot, matrix_to_rot6d
    out = np.zeros(a.shape[1])
    total = np.eye(3)
    last = None
    t0 = max(0, int(np.searchsorted(c0 + ell, lo, side='right')))
    for t in range(t0, len(a)):
        if c0[t] >= hi:
            break
        if ell[t] <= 0:
            continue
        ov = min(hi, c0[t] + ell[t]) - max(lo, c0[t])
        if ov <= 0:
            continue
        f = min(1.0, ov / ell[t])
        out[:3] += f * a[t, :3]
        total = _scaled_rot(a[t, 3:9], f) @ total
        last = t
    out[3:9] = matrix_to_rot6d(total)
    out[9] = a[last if last is not None else fallback, 9]
    return out


def candidate_chunks(actions: np.ndarray, cand: Dict[str, np.ndarray], cfg: Optional[dict] = None) -> np.ndarray:
    """(C, chunk, 10) raw delta actions of every candidate.
    chunk_mode 'arc' (default, §M.11): the path window [s_b - arc_half_m, s_b + arc_half_m] (s = cumulative
    step_lengths, s_b = path position of step b) is split into `chunk` equal path intervals and every sample is the
    aggregate of the deltas in its interval, so pauses (no path) and tempo (re-timing only) leave the chunk unchanged.
    'step': the native b - offset ... b + offset - 1 (zero padded)."""
    c = dict(DEFAULT_WORLD)
    c.update(cfg or {})
    a = np.asarray(actions, dtype=np.float64)
    T, ch, off = len(a), int(c['chunk']), int(c['offset'])
    out = np.zeros((len(cand['steps']), ch, a.shape[1]), dtype=np.float32)
    if c.get('chunk_mode', 'arc') == 'arc' and T > 0:
        ell = step_lengths(a, float(c['arc_rot_m_per_rad']), float(c['arc_grip_m']), float(c['gripper_threshold']),
                           float(c['act_pos_unit_m']), float(c['act_rot_unit_rad']))
        c0 = np.concatenate([[0.0], np.cumsum(ell)[:-1]])
        total = float(ell.sum())
        L = float(c['arc_half_m'])
        for k, b in enumerate(cand['steps']):
            b = min(int(b), T - 1)
            sb = c0[b]
            edges = np.linspace(max(0.0, sb - L), min(total, sb + L), ch + 1)
            for i in range(ch):
                out[k, i] = _aggregate_interval(a, ell, c0, edges[i], edges[i + 1], fallback=b)
        return out
    if c.get('chunk_mode', 'arc') not in ('arc', 'step'):
        raise ValueError(f"chunk_mode must be 'arc' or 'step', got {c.get('chunk_mode')}")
    for k, b in enumerate(cand['steps']):
        s0 = int(b) - off
        lo, hi = max(0, s0), min(T, s0 + ch)
        if hi > lo:
            out[k, lo - s0:hi - s0] = a[lo:hi]
    return out


# ------------------------------------------------------------------------------------------------ world track
@dataclass
class WorldTrack:
    """Per observation frame of one demo (from the sidecar): object poses, held flags, articulation joints."""
    obj_pos: np.ndarray        # (T, O, 3)
    obj_quat: np.ndarray       # (T, O, 4) wxyz
    held: np.ndarray           # (T, O) bool (sim grasp check, gaps <= held_fill filled)
    joints: np.ndarray         # (T, J)
    names: Sequence[str] = ()

    @property
    def T(self) -> int:
        return int(self.obj_pos.shape[0])

    def truncate(self, T: int) -> 'WorldTrack':
        # the sidecar has every stored frame; the training segment (R1 post-action protocol) may be one shorter.
        # Anything else is a misaligned demo, never silently cut.
        if self.T - T not in (0, 1):
            raise ValueError(f'world track has {self.T} frames, the demo segment has {T}')
        return WorldTrack(self.obj_pos[:T], self.obj_quat[:T], self.held[:T], self.joints[:T], self.names)


def fill_gaps(x: np.ndarray, n: int) -> np.ndarray:
    """Close False gaps of length <= n between True runs (per column) - debounces the sim grasp check."""
    x = np.asarray(x, bool).copy()
    if x.ndim == 1:
        x = x[:, None]
        squeeze = True
    else:
        squeeze = False
    T = x.shape[0]
    for o in range(x.shape[1]):
        col = x[:, o]
        on = np.flatnonzero(col)
        for a_, b_ in zip(on[:-1], on[1:]):
            if 1 < b_ - a_ <= n + 1:
                col[a_:b_] = True
    return x[:, 0] if squeeze else x


def track_from_record(rec: Dict[str, np.ndarray], cfg: Optional[dict] = None) -> WorldTrack:
    c = dict(DEFAULT_WORLD)
    c.update(cfg or {})
    held = fill_gaps(np.asarray(rec['grasped'], bool), int(c['held_fill']))
    J = np.asarray(rec.get('joint_values', np.zeros((len(held), 0))), dtype=np.float64)
    if J.ndim == 1:
        J = J.reshape(len(held), -1)
    return WorldTrack(np.asarray(rec['obj_pos'], np.float64), np.asarray(rec['obj_quat'], np.float64), held, J,
                      list(rec.get('object_names', [])))


def _quat_angle_deg(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    d = np.abs(np.sum(np.asarray(q1) * np.asarray(q2), axis=-1))
    return np.degrees(2.0 * np.arccos(np.clip(d, 0.0, 1.0)))


def _moved(w: WorldTrack, t1: int, t2: int, eps_pos: float, eps_rot: float) -> np.ndarray:
    dp = np.linalg.norm(w.obj_pos[t2] - w.obj_pos[t1], axis=-1)
    dr = _quat_angle_deg(w.obj_quat[t1], w.obj_quat[t2])
    return (dp > eps_pos) | (dr > eps_rot)


def _joint_moved(w: WorldTrack, t1: int, t2: int, eps: float) -> np.ndarray:
    if w.joints.shape[1] == 0:
        return np.zeros(0, bool)
    return np.abs(w.joints[t2] - w.joints[t1]) > eps


# ------------------------------------------------------------------------------------------------ labels
def kinematic_holding(w: WorldTrack, actions: np.ndarray, ee_pos: np.ndarray, cfg: Optional[dict] = None,
                      stats: Optional[dict] = None) -> WorldTrack:
    """held |= "carried": inside every closed span [c, e) of the gripper command, from c + offset (fingers closed) on,
    an object whose offset to the EE stays within hold_rel_m of its value at c + offset and that is carried at least
    hold_move_m is held (until its offset first drifts: a slip / drop). Independent of the contact geometry, so rim
    grasps of bowls count (the sim grasp check misses them, §M.3 audit)."""
    c = dict(DEFAULT_WORLD)
    c.update(cfg or {})
    T = min(w.T, len(actions), len(ee_pos))
    held = w.held[:T].copy()
    sg = _gripper_signs(np.asarray(actions, np.float64), float(c['gripper_threshold']))[:T]
    ee = np.asarray(ee_pos, np.float64).reshape(len(ee_pos), -1)[:T, :3]
    t = 0
    while t < T:
        if sg[t] <= 0:
            t += 1
            continue
        c0 = t
        while t < T and sg[t] > 0:
            t += 1
        e = t                                             # closed on [c0, e)
        c1 = min(e - 1, c0 + int(c['offset']))
        if e - c1 < 5:
            continue
        for o in range(held.shape[1]):
            rel = w.obj_pos[c1:e, o] - ee[c1:e]
            dev = np.linalg.norm(rel - rel[0], axis=1)
            drift = np.flatnonzero(dev > float(c['hold_rel_m']))
            end = c1 + (int(drift[0]) if drift.size else e - c1)
            if end - c1 >= 5 and np.linalg.norm(w.obj_pos[end - 1, o] - w.obj_pos[c1, o]) >= float(c['hold_move_m']):
                held[c1:end, o] = True
                if stats is not None:                     # §N.1: holds ending by drift while still closed (swing)
                    stats['holds'] = stats.get('holds', 0) + 1
                    if end < e - 1:
                        stats['drift_mid_span'] = stats.get('drift_mid_span', 0) + 1
    return WorldTrack(w.obj_pos[:T], w.obj_quat[:T], held, w.joints[:T], w.names)


def world_labels(w: WorldTrack, cand: Dict[str, np.ndarray], cfg: Optional[dict] = None, actions: Optional[np.ndarray] = None,
                 ee_pos: Optional[np.ndarray] = None) -> Dict:
    """Per candidate: change (C,), change_mask (C,) (FINAL excluded), kind (C,), persist (C,), objs / joints changed,
    grasp objects; TEACHER keys: teacher (C,) bool, teacher_kind (C,) (-1 = not a key), partner (C,) (candidate
    index of a teacher grasp's release, else -1); and teacher_order = candidate indices of the teacher keys."""
    c = dict(DEFAULT_WORLD)
    c.update(cfg or {})
    T = int(cand['T'])
    w = w.truncate(T)
    if actions is not None and ee_pos is not None:
        w = kinematic_holding(w, actions, ee_pos, cfg)
    steps, types, pre, post = cand['steps'], cand['types'], cand['pre'], cand['post']
    C = len(steps)
    end = T - 1
    change = np.zeros(C, bool)
    kind = np.full(C, KIND_NONE, np.int64)
    persist = np.zeros(C, bool)
    objs: List[np.ndarray] = []
    jnts: List[np.ndarray] = []
    gobj: List[np.ndarray] = []
    for k in range(C):
        a, b = int(pre[k]), int(post[k])
        if types[k] == CT_FINAL:
            kind[k] = KIND_FINAL
            objs.append(np.zeros(0, np.int64)); jnts.append(np.zeros(0, np.int64)); gobj.append(np.zeros(0, np.int64))
            continue
        mv = _moved(w, a, b, float(c['eps_pos']), float(c['eps_rot_deg']))
        flip = w.held[a] != w.held[b]
        acq = w.held[b] & ~w.held[a]
        if types[k] == CT_CLOSE:                    # the grasp check lags the closing: look one more offset ahead
            b2 = min(end, b + int(c['offset']))
            acq = acq | (w.held[b2] & ~w.held[a])
        jm = _joint_moved(w, a, b, float(c['eps_joint']))
        o_idx = np.flatnonzero(mv | flip)
        j_idx = np.flatnonzero(jm)
        objs.append(o_idx); jnts.append(j_idx); gobj.append(np.flatnonzero(acq))
        change[k] = bool(len(o_idx) or len(j_idx) or acq.any())
        if acq.any():
            kind[k] = KIND_GRASP
        elif change[k]:
            kind[k] = KIND_PLACE
            ok = True
            for o in o_idx:                         # a placement rests (not held) and is still there at the end
                if w.held[b, o] or w.held[end, o]:
                    ok = False
                    break
                if (np.linalg.norm(w.obj_pos[end, o] - w.obj_pos[b, o]) > float(c['epsf_pos'])
                        or _quat_angle_deg(w.obj_quat[end, o], w.obj_quat[b, o]) > float(c['epsf_rot_deg'])):
                    ok = False
                    break
            if ok:
                for j in j_idx:
                    if abs(w.joints[end, j] - w.joints[b, j]) > float(c['epsf_joint']):
                        ok = False
                        break
            persist[k] = ok
    # teacher PLACE keys: persisting placements, one per group (same object/joint within one chunk)
    place = [k for k in range(C) if kind[k] == KIND_PLACE and persist[k] and types[k] in (CT_GRID, CT_OPEN)]
    reps = _merge_groups(place, steps, lambda k1, k2: _share(objs, jnts, k1, k2), chunk=int(c['chunk']))
    teacher_kind = np.full(C, -1, np.int64)
    partner = np.full(C, -1, np.int64)
    for k in reps:
        teacher_kind[k] = KIND_PLACE
    terminal = False
    for k in range(C):
        if types[k] != CT_CLOSE or kind[k] != KIND_GRASP:
            continue
        r = _first_open_after(types, k)
        if r is None:                               # never released: kept iff still held at the end
            if any(w.held[end, o] for o in gobj[k]):
                teacher_kind[k] = KIND_GRASP
                terminal = True
            continue
        q = _release_place(teacher_kind, steps, k, r, int(c['chunk']))
        if q is not None:
            teacher_kind[k] = KIND_GRASP
            partner[k] = q
    _final_rule(teacher_kind, steps, types, terminal, T, int(c['final_gap']))
    _cap_keys(teacher_kind, partner, steps, score=np.ones(C))
    order = np.flatnonzero(teacher_kind >= 0)
    change_mask = types != CT_FINAL
    return dict(change=change, change_mask=change_mask, kind=kind, persist=persist, objs=objs, joints=jnts,
                grasp_objs=gobj, teacher=teacher_kind >= 0, teacher_kind=teacher_kind, partner=partner,
                teacher_order=order, T=T, steps=np.asarray(steps, np.int64), post_steps=np.asarray(post, np.int64))


def _share(objs, jnts, k1, k2) -> bool:
    return bool(set(objs[k1].tolist()) & set(objs[k2].tolist()) or set(jnts[k1].tolist()) & set(jnts[k2].tolist()))


def _release_place(kinds, steps, k: int, r: int, chunk: int) -> Optional[int]:
    """The PLACE key that a grasp's release r produced: the place key nearest to the release (within one chunk, after
    the grasp). The release frame itself may still show the object settling; the persisting member of its group is
    the place (teacher and compile use the same rule)."""
    best = None
    for q in np.flatnonzero(np.asarray(kinds) == KIND_PLACE):
        d = abs(int(steps[q]) - int(steps[r]))
        if int(steps[q]) > int(steps[k]) and d <= chunk and (best is None or d < best[0]):
            best = (d, int(q))
    return None if best is None else best[1]


def _first_open_after(types, k) -> Optional[int]:
    for r in range(k + 1, len(types)):
        if types[r] == CT_OPEN:
            return r
    return None


def _merge_groups(members: List[int], steps, same, chunk: int) -> List[int]:
    """Group time-adjacent members (<= one chunk apart, `same` effect) and keep the EARLIEST member of each group
    (§M.5: the first moment the persisting state is shown); teacher and compile use the same rule."""
    reps, group = [], []
    for k in sorted(members, key=lambda i: int(steps[i])):
        if group and int(steps[k]) - int(steps[group[-1]]) <= chunk and same(group[-1], k):
            group.append(k)
            continue
        if group:
            reps.append(group[0])
        group = [k]
    if group:
        reps.append(group[0])
    return reps


def _final_rule(kinds: np.ndarray, steps, types, terminal: bool, T: int, final_gap: int) -> None:
    f = len(types) - 1
    places = [k for k in range(len(kinds)) if kinds[k] == KIND_PLACE]
    near_end = bool(places) and (T - 1) - int(steps[places[-1]]) <= final_gap
    kinds[f] = KIND_FINAL if (terminal or not near_end or not places) else -1


def _cap_keys(kinds: np.ndarray, partner: np.ndarray, steps, score, max_keys: int = MAX_KEYS) -> None:
    """At most max_keys keys: drop the lowest-score effect (ties -> the latest) but never the goal (FINAL, or the last
    key when FINAL was not added); a dropped place drops its grasp; a dropped grasp leaves its place. The teacher
    passes equal scores."""
    keys = [k for k in np.flatnonzero(kinds >= 0) if kinds[k] != KIND_FINAL]
    has_final = bool((kinds == KIND_FINAL).any())
    budget = max_keys - (1 if has_final else 0)
    while len(keys) > budget:
        goal = None if has_final else max(keys, key=lambda k: int(steps[k]))
        cand_ = [k for k in keys if k != goal]
        drop = min(cand_, key=lambda k: (score[k], -int(steps[k])))
        kinds[drop] = -1
        for g in np.flatnonzero(partner == drop):
            kinds[g] = -1
            partner[g] = -1
        partner[drop] = -1
        keys = [k for k in np.flatnonzero(kinds >= 0) if kinds[k] != KIND_FINAL]


# ------------------------------------------------------------------------------------------------ targets
def state_target(w: WorldTrack, lab: Dict, k: int, t: np.ndarray, cfg: Optional[dict] = None) -> np.ndarray:
    """Does scene t show the changed state of candidate k of the same demo? GRASP: its object is held; PLACE: every
    changed object rests within epsf of its POST pose (and is not held), every changed joint is within epsf; FINAL:
    t >= T - 1 - final_window. NaN for NONE candidates."""
    c = dict(DEFAULT_WORLD)
    c.update(cfg or {})
    t = np.clip(np.asarray(t, dtype=np.int64).reshape(-1), 0, w.T - 1)
    kd = int(lab['kind'][k])
    if kd == KIND_FINAL:
        return (t >= int(lab['T']) - 1 - int(c['final_window'])).astype(np.float32)
    if kd == KIND_GRASP:
        o = lab['grasp_objs'][k]
        return w.held[t][:, o].any(axis=1).astype(np.float32) if len(o) else np.zeros(len(t), np.float32)
    if kd == KIND_PLACE:
        b = int(lab['post_steps'][k])
        y = np.ones(len(t), bool)
        for o in lab['objs'][k]:
            dp = np.linalg.norm(w.obj_pos[t, o] - w.obj_pos[b, o], axis=-1)
            dr = _quat_angle_deg(w.obj_quat[t, o], w.obj_quat[b, o])
            y &= (dp <= float(c['epsf_pos'])) & (dr <= float(c['epsf_rot_deg'])) & ~w.held[t, o]
        for j in lab['joints'][k]:
            y &= np.abs(w.joints[t, j] - w.joints[b, j]) <= float(c['epsf_joint'])
        return y.astype(np.float32)
    return np.full(len(t), np.nan, np.float32)


def attach_steps(lab: Dict, cand: Dict) -> Dict:
    lab = dict(lab)
    lab['post_steps'] = np.asarray(cand['post'], np.int64)
    lab['steps'] = np.asarray(cand['steps'], np.int64)
    return lab


def self_targets(w: WorldTrack, lab: Dict, s_steps: np.ndarray, cfg: Optional[dict] = None):
    """(S, C) targets of every candidate at the prompt's own scene frames, and the mask (NONE candidates masked)."""
    S, C = len(s_steps), len(lab['kind'])
    y = np.zeros((S, C), np.float32)
    m = np.zeros((S, C), bool)
    for k in range(C):
        if int(lab['kind'][k]) == KIND_NONE:
            continue
        y[:, k] = state_target(w, lab, k, s_steps, cfg)
        m[:, k] = True
    return y, m


def query_targets(w_q: WorldTrack, lab_q: Dict, prompt_kinds: Sequence[int], t: int,
                  cfg: Optional[dict] = None, max_keys: int = MAX_KEYS):
    """Targets of the PROMPT's teacher keys at query time t, through the query demo's own teacher keys of the same
    ordinal. -> (y (max_keys,), n_valid): n_valid = number of prompt keys if the kinds sequences match, else 0."""
    y = np.zeros(max_keys, np.float32)
    order = lab_q['teacher_order']
    qk = [int(lab_q['teacher_kind'][k]) for k in order]
    pk = [int(x) for x in prompt_kinds]
    if qk != pk or len(pk) == 0:
        return y, 0
    for i, k in enumerate(order[:max_keys]):
        kd = int(lab_q['teacher_kind'][k])
        if kd == KIND_FINAL:
            v = float(t >= int(lab_q['T']) - 1 - int(dict(DEFAULT_WORLD, **(cfg or {}))['final_window']))
        else:
            v = float(state_target(w_q, lab_q, int(k), np.array([t]), cfg)[0])
        y[i] = v
    return y, len(pk)


def teacher_partner_order(lab: Dict) -> np.ndarray:
    """Partner pointers in teacher-key order (index of a grasp's release among the teacher keys, else -1)."""
    order = list(lab['teacher_order'])
    pos = {int(k): i for i, k in enumerate(order)}
    return np.asarray([pos.get(int(lab['partner'][k]), -1) for k in order], dtype=np.int64)


# ------------------------------------------------------------------------------------------------ compile (test time)
def compile_keys(h: np.ndarray, G: np.ndarray, cand: Dict[str, np.ndarray], s_steps: np.ndarray,
                 foot: Optional[np.ndarray] = None, mode: str = 'full', cfg: Optional[dict] = None) -> Dict:
    """The learned effect function -> keys (§M.5). h (C,) P(world changed pre -> post); G (C, S) P(scene s shows the
    post state of candidate b) for the scene frames s_steps (last = final frame); foot (C, N) change attention of the
    static camera (merge test). mode 'full' | 'change_only' (S82_nopersist: no persistence test).
    -> dict(index (n,) candidate indices in time order, kinds (n,), partner (n,) into index, score (n,))."""
    c = dict(DEFAULT_WORLD)
    c.update(cfg or {})
    h = np.asarray(h, np.float64).reshape(-1)
    G = np.asarray(G, np.float64)
    steps, types, pre, post = cand['steps'], cand['types'], cand['pre'], cand['post']
    T = int(cand['T'])
    C = len(steps)
    fin = len(s_steps) - 1
    persist = G[:, fin] if mode == 'full' else h
    changed = h >= 0.5
    place = [k for k in range(C) if changed[k] and types[k] in (CT_GRID, CT_OPEN) and persist[k] >= 0.5]

    def same(k1, k2):
        if foot is None:
            return True
        return float(np.minimum(foot[k1], foot[k2]).sum()) >= 0.5

    reps = _merge_groups(place, steps, same, chunk=int(c['chunk']))
    kinds = np.full(C, -1, np.int64)
    partner = np.full(C, -1, np.int64)
    score = np.zeros(C)
    for k in reps:
        kinds[k] = KIND_PLACE
        score[k] = min(h[k], persist[k])
    terminal = False
    for k in range(C):
        if types[k] != CT_CLOSE or not changed[k]:
            continue
        r = _first_open_after(types, k)
        if r is None:
            if persist[k] >= 0.5:
                kinds[k] = KIND_GRASP
                score[k] = min(h[k], persist[k])
                terminal = True
            continue
        q = _release_place(kinds, steps, k, r, int(c['chunk']))
        if q is None:
            continue
        if mode == 'full':
            between = [i for i, s in enumerate(s_steps) if int(post[k]) < int(s) < int(pre[r])]
            if between and not (G[k, between] >= 0.5).all():
                continue                                  # not held all the way to the release
        kinds[k] = KIND_GRASP
        partner[k] = q
        score[k] = min(h[k], score[q])
    _final_rule(kinds, steps, types, terminal, T, int(c['final_gap']))
    _cap_keys(kinds, partner, steps, score=score)
    idx = np.flatnonzero(kinds >= 0)
    pos = {int(k): i for i, k in enumerate(idx)}
    return dict(index=idx.astype(np.int64), kinds=kinds[idx].astype(np.int64),
                partner=np.asarray([pos.get(int(partner[k]), -1) for k in idx], dtype=np.int64),
                score=score[idx])


def teacher_keys(lab: Dict) -> Dict:
    idx = np.asarray(lab['teacher_order'], np.int64)
    return dict(index=idx, kinds=lab['teacher_kind'][idx].astype(np.int64), partner=teacher_partner_order(lab))


def align_keys(steps_a: np.ndarray, kinds_a: np.ndarray, steps_b: np.ndarray, kinds_b: np.ndarray,
               tol: int = 20) -> np.ndarray:
    """For every key of A the index of the matching key of B (same kind, |step difference| <= tol; one-to-one,
    nearest first), else -1."""
    pairs = []
    for i in range(len(steps_a)):
        for j in range(len(steps_b)):
            if int(kinds_a[i]) == int(kinds_b[j]):
                d = abs(int(steps_a[i]) - int(steps_b[j]))
                if d <= tol:
                    pairs.append((d, i, j))
    out = np.full(len(steps_a), -1, np.int64)
    used = set()
    for d, i, j in sorted(pairs):
        if out[i] < 0 and j not in used:
            out[i] = j
            used.add(j)
    return out


def precision_recall(match: np.ndarray, n_a: int, n_b: int) -> Dict[str, float]:
    tp = int((np.asarray(match) >= 0).sum())
    return dict(precision=tp / n_a if n_a else 1.0, recall=tp / n_b if n_b else 1.0, tp=tp, n_pred=n_a, n_ref=n_b)


__all__ = ['DEFAULT_WORLD', 'KIND_GRASP', 'KIND_PLACE', 'KIND_FINAL', 'KIND_NONE', 'KIND_NAMES', 'CT_GRID', 'CT_CLOSE',
           'CT_OPEN', 'CT_FINAL', 'MAX_KEYS', 'WorldTrack', 'align_keys', 'attach_steps', 'candidate_chunks',
           'candidates', 'compile_keys', 'fill_gaps', 'frame_layout', 'precision_recall', 'query_targets',
           'self_steps', 'self_targets', 'state_target', 'teacher_keys', 'teacher_partner_order', 'track_from_record',
           'world_labels', 'kinematic_holding']


# ------------------------------------------------------------------------------------------------ sidecar access
class WorldSidecar:
    """Read-only access to a gen_k8_world_sidecar.py directory (lazy per-episode loading, small LRU cache)."""

    def __init__(self, root, cache: int = 256):
        import json
        from pathlib import Path
        self.root = Path(root)
        self.index = json.loads((self.root / 'index.json').read_text())
        self._cache: Dict[str, WorldTrack] = {}
        self._order: List[str] = []
        self._max = int(cache)

    def __contains__(self, uid: str) -> bool:
        return uid in self.index['episodes']

    def track(self, uid: str, cfg: Optional[dict] = None) -> WorldTrack:
        if uid in self._cache:
            return self._cache[uid]
        info = self.index['episodes'].get(uid)
        if info is None:
            raise KeyError(f'episode {uid} is not in the world sidecar {self.root} '
                           f'(failures: {self.index.get("failures", {}).get(uid)})')
        with np.load(self.root / 'ep' / info['file']) as z:
            rec = {k: z[k] for k in z.files}
        rec['object_names'] = info.get('object_names', [])
        w = track_from_record(rec, cfg)
        self._cache[uid] = w
        self._order.append(uid)
        if len(self._order) > self._max:
            self._cache.pop(self._order.pop(0), None)
        return w


# ------------------------------------------------------------------------------------------------ prompt metadata
def prompt_metadata(cand: Dict[str, np.ndarray], lay: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Model-visible layout of a v8.2 prompt (no labels): every candidate is a potential key."""
    C = len(cand['steps'])
    return dict(ksp7_n=np.array([C], np.int64), ksp7_post_index=lay['post_index'].astype(np.int64),
                ksp7_event_index=lay['post_index'].astype(np.int64), ksp7_changepoint=np.zeros(C, np.float32),
                ksp8_pre_index=lay['pre_index'].astype(np.int64), ksp8_self_index=lay['self_index'].astype(np.int64),
                ksp8_cand_steps=cand['steps'].astype(np.int64), ksp8_cand_types=cand['types'].astype(np.int64),
                ksp8_self_steps=lay['self_steps'].astype(np.int64), ksp8_T=np.array([int(cand['T'])], np.int64),
                ksp8_frame_steps=lay['frame_steps'].astype(np.int64))


def label_metadata(w: WorldTrack, cand: Dict[str, np.ndarray], lay: Dict[str, np.ndarray],
                   cfg: Optional[dict] = None, actions: Optional[np.ndarray] = None,
                   ee_pos: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Training targets of a v8.2 prompt from its own world track: change rows, teacher keys, self rows."""
    if actions is not None and ee_pos is not None:
        w = kinematic_holding(w.truncate(int(cand['T'])), actions, ee_pos, cfg)
    lab = world_labels(w, cand, cfg)
    y, m = self_targets(w, lab, lay['self_steps'], cfg)
    return dict(ksp8_change=lab['change'].astype(np.float32), ksp8_change_m=lab['change_mask'].astype(bool),
                ksp8_teacher_kind=lab['teacher_kind'].astype(np.int64), ksp8_partner=lab['partner'].astype(np.int64),
                ksp8_self_y=y.astype(np.float32), ksp8_self_m=m.astype(bool))


def prompt_teacher_kinds(meta: Dict) -> List[int]:
    tk = np.asarray(meta['ksp8_teacher_kind']).reshape(-1)
    return [int(x) for x in tk[tk >= 0]]
