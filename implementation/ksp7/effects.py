"""v8 (EKP) effect-key compiler, Tier 1 (pure numpy; design/v8_insight_fable.md §C.1, §G, §H).

A prompt is compiled into its EFFECT keys: the scene states right after each persistent effect, plus the goal.
Tier 1 detects effects from the prompt's own contact channel (gripper command) with a persistence rule:

    contact pair (close c_i, next open o_i) is an effect iff
      (a) the gripper stayed closed >= min_closed steps, and
      (c) the NEXT closing does not happen within regrasp_radius_m of p(c_i) (a re-grasp at the same spot means
          the earlier contact achieved nothing: failed grasp / retry).
    (b) "the EE moved while closed" was DROPPED (§I round 4): a knob turn / press moves nothing but is an effect.
    (d) set down and picked up again: if an accepted pair's close c_{i+1} lies within regrasp_radius_m of the
        previous accepted pair's release position p(o_i), the two pairs are MERGED into one effect (grasp at c_i,
        release at o_{i+1}; holding = closed within either pair).

Keys (time order): a GRASP key at c_i and a RELEASE key at o_i for every effect pair (no release key if the
demo never opens again), plus a FINAL key at the end unless the last release is within `final_gap` steps of the
end (then that release key is the goal). Pauses, tempo, detours and back-off-and-retry segments produce no
contact pair and therefore no key; failed grasps are removed by (a)-(c).

Each key k has an event step e_k, a PRE frame (e_k - offset) and a POST frame (e_k + offset). v8.1 (§K.4,
`anchor='arc'`): PRE / POST are instead the last / first step whose EE pose differs from the event pose by
>= anchor_dist_m or >= anchor_rot_deg (bounded by the neighbouring keys), and the key's action chunk is resampled
uniformly in arc length between PRE and POST, so a key is invariant to tempo and pauses by construction. The same compiler
run on a query demo of the same task gives the self-supervised effect labels: GRASP k = 'holding' =
[c_k <= t < o_k] (revocable: a dropped object is not held), RELEASE / FINAL k = [t >= e_k]. Progress aggregates a grasp
with its own release (the release supersedes the grasp): g~_grasp = max(g_grasp, g_release of the same pair), so clean
demos give a monotone progress and a drop sends the pending key back to the grasp (Fable review of 1ed1b99).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .prompt_plan import GRIPPER_INDEX, PromptPlan, _gripper_signs

KIND_GRASP, KIND_RELEASE, KIND_FINAL = 0, 1, 2
KIND_NAMES = ('grasp', 'release', 'final')
MAX_KEYS = 8

# min_travel_m / min_rot_deg are only reported (rule (b) dropped, §I)
DEFAULT_EFFECT = dict(min_closed=10, min_travel_m=0.03, min_rot_deg=30.0, regrasp_radius_m=0.04, offset=10,
                      final_gap=40, gripper_threshold=0.5, chunk=20, max_keys=MAX_KEYS,
                      # §J: weak no-motion rule (a 'touch': < 1 cm and < 10 deg while closed, not the last contact)
                      touch_travel_m=0.01, touch_rot_deg=10.0,
                      # §J: set-down-and-regrasp merge radius (bowls are grasped at the rim, ~10 cm across)
                      merge_radius_m=0.10,
                      # §K.4 v8.1: 'step' (v8: e -/+ offset steps, chunk = 20 steps from pre) | 'arc' (pose anchors)
                      anchor='step', anchor_dist_m=0.04, anchor_rot_deg=20.0, arc_rot_m_per_rad=0.05)


@dataclass
class EffectPlan:
    n: int
    event_steps: np.ndarray          # (n,) e_k
    pre_steps: np.ndarray            # (n,) e_k - offset (clipped)
    post_steps: np.ndarray           # (n,) e_k + offset (clipped)
    kinds: np.ndarray                # (n,) KIND_*
    T: int
    partner: np.ndarray = None       # (n,) for a GRASP key the index of its RELEASE key, else -1
    pairs: List[Dict] = field(default_factory=list)       # every contact pair with its verdict
    hold: List = field(default_factory=list)              # per key: [(close, open), ...] holding spans (GRASP) or None
    inbound: np.ndarray = None       # (n, 4) net EE displacement (m) and rotation (rad) from the previous key's event
    chunk_index: np.ndarray = None   # (n, chunk) v8.1: step index of every key-chunk action (arc-length resampled)

    def labels(self, t) -> np.ndarray:
        """y (len(t), n): RELEASE / FINAL = achieved by step t; GRASP = holding (closed since c_k, not yet reopened)."""
        t = np.asarray(t, dtype=np.int64).reshape(-1, 1)
        y = (t >= self.event_steps.reshape(1, -1))
        part = self.partner if self.partner is not None else np.full(self.n, -1)
        for k in range(self.n):
            if self.kinds[k] == KIND_GRASP and part[k] >= 0:
                spans = self.hold[k] if (self.hold and self.hold[k]) else [(self.event_steps[k], self.event_steps[part[k]])]
                held = np.zeros(len(t), dtype=bool)
                for c0, o0 in spans:
                    held |= (t[:, 0] >= c0) & (t[:, 0] < o0)
                y[:, k] = held
        return y.astype(np.float32)


def _rot_angle_deg(r6_a: np.ndarray, r6_b: np.ndarray) -> float:
    from ksp.data.timewarp import rot6d_to_matrix
    ra, rb = rot6d_to_matrix(r6_a), rot6d_to_matrix(r6_b)
    c = (np.trace(ra.T @ rb) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def contact_pairs(actions: np.ndarray, threshold: float = 0.5) -> List[tuple]:
    """[(close step, open step or T-1 if it never opens)] from the gripper command (+1 close, -1 open)."""
    a = np.asarray(actions, dtype=np.float64)
    T = len(a)
    s = _gripper_signs(a, threshold)
    closes = [t for t in range(1, T) if s[t - 1] < 0 < s[t]]
    if T and s[0] > 0:
        closes = [0] + closes
    opens = [t for t in range(1, T) if s[t - 1] > 0 > s[t]]
    out = []
    for c in closes:
        nxt = [o for o in opens if o > c]
        out.append((int(c), int(nxt[0]) if nxt else T - 1))
    return out


def effect_plan(actions: np.ndarray, ee_pos: Optional[np.ndarray] = None, ee_ori: Optional[np.ndarray] = None,
                cfg: Optional[dict] = None) -> EffectPlan:
    """Tier-1 effect keys of one demonstration (raw (T, 10) actions; ee_pos (T, 3) m and ee_ori (T, 6) rot6d at the
    same steps; without ee_pos rule (b) and (c) are skipped and every long-enough contact is an effect)."""
    c = dict(DEFAULT_EFFECT)
    c.update(cfg or {})
    a = np.asarray(actions, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] <= GRIPPER_INDEX or len(a) == 0:
        raise ValueError(f'expected raw (T, 10) actions, got {a.shape}')
    T = len(a)
    pos = None if ee_pos is None else np.asarray(ee_pos, dtype=np.float64).reshape(T, -1)[:, :3]
    ori = None if ee_ori is None else np.asarray(ee_ori, dtype=np.float64).reshape(T, -1)[:, :6]
    pairs = contact_pairs(a, float(c['gripper_threshold']))
    verdicts = []
    for i, (cs, oe) in enumerate(pairs):
        dur = oe - cs
        travel = rot = None
        ok_a = dur >= int(c['min_closed'])
        ok_b = ok_c = True
        if pos is not None:
            travel = float(np.max(np.linalg.norm(pos[cs:oe + 1] - pos[cs], axis=1))) if oe > cs else 0.0
            if ori is not None and oe > cs:
                rot = _rot_angle_deg(ori[cs], ori[oe])
            if i + 1 < len(pairs):
                ok_c = float(np.linalg.norm(pos[pairs[i + 1][0]] - pos[cs])) >= float(c['regrasp_radius_m'])
                # §J weak rule (b'): a touch moves nothing and does not turn the wrist; the last contact is exempt
                ok_b = not (travel < float(c['touch_travel_m']) and
                            (rot is None or rot < float(c['touch_rot_deg'])))
        reason = None if (ok_a and ok_b and ok_c) else ('short' if not ok_a else 'regrasp' if not ok_c else 'touch')
        verdicts.append(dict(close=cs, open=oe, closed_steps=dur, travel_m=travel, rot_deg=rot,
                             effect=reason is None, reason=reason))
    # (d) merge "set down and picked up again" into one effect
    effects = []                                            # [close, open, [spans]]
    for v in verdicts:
        if not v['effect']:
            continue
        if effects and pos is not None and effects[-1][1] < T - 1:
            dist = float(np.linalg.norm(pos[v['close']] - pos[effects[-1][1]]))
            v['dist_to_prev_release_m'] = dist
            if dist < float(c['merge_radius_m']):
                effects[-1][1] = v['open']
                effects[-1][2].append((v['close'], v['open']))
                v['reason'] = 'merged'
                continue
        effects.append([v['close'], v['open'], [(v['close'], v['open'])]])
    events, kinds, partner, hold = [], [], [], []
    for cs, oe, spans in effects:
        events.append(cs)
        kinds.append(KIND_GRASP)
        partner.append(-1)
        hold.append(spans)
        if oe < T - 1:
            partner[-1] = len(events)
            events.append(oe)
            kinds.append(KIND_RELEASE)
            partner.append(-1)
            hold.append(None)
    # §J: a terminal GRASP that is never released (e.g. the knob is held at the end) always gets the FINAL key
    if not events or kinds[-1] == KIND_GRASP or (T - 1) - events[-1] > int(c['final_gap']):
        events.append(max(0, T - 1 - int(c['offset'])))
        kinds.append(KIND_FINAL)
        partner.append(-1)
        hold.append(None)
    mk = int(c['max_keys'])
    if len(events) > mk:                       # keep the first mk-1 effects and the goal
        events = events[:mk - 1] + events[-1:]
        kinds = kinds[:mk - 1] + kinds[-1:]
        partner = [p if p < mk - 1 else -1 for p in partner[:mk - 1]] + [-1]
        hold = hold[:mk - 1] + hold[-1:]
    ev = np.asarray(events, dtype=np.int64)
    inbound = np.zeros((len(ev), 4), dtype=np.float32)
    if pos is not None:
        prev = 0
        for k, e in enumerate(ev):                 # path statistics, invariant to tempo, pauses and detours
            inbound[k, :3] = pos[e] - pos[prev]
            if ori is not None:
                inbound[k, 3] = np.radians(_rot_angle_deg(ori[prev], ori[e]))
            prev = int(e)
    off = int(c['offset'])
    kinds_a = np.asarray(kinds, dtype=np.int64)
    chunk_index = None
    if c.get('anchor', 'step') == 'arc' and pos is not None:
        pre, post, chunk_index = _arc_anchors(ev, kinds_a, pos, ori, T, c)
    else:
        if c.get('anchor', 'step') not in ('step', 'arc'):
            raise ValueError(f"anchor must be 'step' or 'arc', got {c.get('anchor')}")
        pre = np.clip(ev - off, 0, T - 1)
        post = np.clip(ev + off, 0, T - 1)
    return EffectPlan(n=len(ev), event_steps=ev, pre_steps=pre, post_steps=post,
                      kinds=kinds_a, T=T, pairs=verdicts,
                      partner=np.asarray(partner, dtype=np.int64), hold=hold, inbound=inbound,
                      chunk_index=chunk_index)


def _pose_far(pos, ori, t, e, c) -> bool:
    if float(np.linalg.norm(pos[t] - pos[e])) >= float(c['anchor_dist_m']):
        return True
    return ori is not None and _rot_angle_deg(ori[t], ori[e]) >= float(c['anchor_rot_deg'])


def _arc_anchors(ev, kinds, pos, ori, T, c):
    """v8.1 (§K.4): pose-anchored PRE / POST frames and arc-length key chunks. PRE = the last step before e_k whose
    pose is >= anchor_dist_m / anchor_rot_deg from the event pose (not before the previous key's event); POST = the
    first such step after e_k (not after the next key's event; the FINAL key's POST is the last step). Steps without
    motion (pauses) add no arc length, and the chunk is sampled by arc length, so tempo and pauses cancel."""
    n, L = len(ev), int(c['chunk'])
    # the FINAL key is anchored at the end of the demo (its event step stays e = T-1-offset for the query labels)
    anchor_e = np.array([T - 1 if kinds[k] == KIND_FINAL else int(ev[k]) for k in range(n)], dtype=np.int64)
    pre = np.zeros(n, dtype=np.int64)
    post = np.zeros(n, dtype=np.int64)
    for k in range(n):
        e = int(anchor_e[k])
        lo = int(ev[k - 1]) if k > 0 else 0
        hi = int(ev[k + 1]) if k + 1 < n else T - 1
        hi = max(hi, e)
        t = e
        while t > lo and not _pose_far(pos, ori, t, e, c):
            t -= 1
        pre[k] = t
        if kinds[k] == KIND_FINAL:
            post[k] = T - 1
        else:
            t = e
            while t < hi and not _pose_far(pos, ori, t, e, c):
                t += 1
            post[k] = t
    # arc length per step: translation + arc_rot_m_per_rad * rotation (rotation from consecutive rot6d)
    step = np.zeros(T, dtype=np.float64)
    if T > 1:
        step[1:] = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        if ori is not None:
            from ksp.data.timewarp import rot6d_to_matrix
            R = np.stack([rot6d_to_matrix(o) for o in ori])
            cosang = (np.einsum('tij,tij->t', R[:-1], R[1:]) - 1.0) / 2.0
            step[1:] += float(c['arc_rot_m_per_rad']) * np.arccos(np.clip(cosang, -1.0, 1.0))
    s = np.cumsum(step)
    idx = np.zeros((n, L), dtype=np.int64)
    for k in range(n):
        a0, a1 = int(pre[k]), int(post[k])
        seg = s[a0:a1 + 1] - s[a0]
        if a1 <= a0 or seg[-1] <= 1e-9:          # no motion between the anchors: sample in steps
            idx[k] = np.round(np.linspace(a0, max(a0, a1), L)).astype(np.int64)
        else:
            u = np.linspace(0.0, seg[-1], L)
            idx[k] = a0 + np.minimum(np.searchsorted(seg, u - 1e-12, side='left'), len(seg) - 1)
    return pre, post, idx


def to_prompt_plan(ep: EffectPlan, actions: np.ndarray, chunk: int = 20) -> PromptPlan:
    """EffectPlan -> the KSP7 PromptPlan layout (frames = n PRE frames, then n POST frames; one 'chunk' of actions per
    key = the `chunk` steps starting at its pre frame, zero padded), so the KSP7 encoder/data path is reused."""
    a = np.asarray(actions, dtype=np.float32)
    T, n = len(a), ep.n
    acts = np.zeros((n, chunk, a.shape[1]), dtype=np.float32)
    for k, s in enumerate(ep.pre_steps):
        if ep.chunk_index is not None:                 # v8.1: arc-length resampled key chunk
            acts[k] = a[np.clip(ep.chunk_index[k], 0, T - 1)]
            continue
        seg = a[int(s):int(s) + chunk]
        acts[k, :len(seg)] = seg
    frame_steps = np.concatenate([ep.pre_steps, ep.post_steps]).astype(np.int64)
    post_index = np.arange(n, 2 * n, dtype=np.int64)
    return PromptPlan(n=n, first_steps=ep.pre_steps.astype(np.int64), event_steps=ep.event_steps.astype(np.int64),
                      post_steps=ep.post_steps.astype(np.int64), frame_steps=frame_steps, post_index=post_index,
                      event_index=post_index.copy(), changepoint=np.zeros(n, dtype=np.float32), chunk_actions=acts)


def effect_metadata(ep: EffectPlan) -> Dict[str, np.ndarray]:
    return dict(ksp8_kinds=ep.kinds.astype(np.int64), ksp8_event_steps=ep.event_steps.astype(np.int64),
                ksp8_partner=ep.partner.astype(np.int64),
                ksp8_inbound=(ep.inbound if ep.inbound is not None else np.zeros((ep.n, 4))).astype(np.float32))


def aggregate_progress(y: np.ndarray, partner: np.ndarray) -> np.ndarray:
    """(B, n) effect states -> progress j (B,): a release supersedes its grasp, then sum of the running product."""
    y = np.asarray(y, dtype=np.float64).copy()
    part = np.asarray(partner, dtype=np.int64)
    for k, r in enumerate(part):
        if r >= 0:
            y[:, k] = np.maximum(y[:, k], y[:, r])
    return np.cumprod(y, axis=1).sum(1)


def query_labels(ep: EffectPlan, t, max_keys: int = MAX_KEYS) -> Dict[str, np.ndarray]:
    """Padded per-sample labels of a QUERY demo at steps t: y (B, max_keys), kinds (B, max_keys) (-1 = pad), m (B,)."""
    t = np.asarray(t, dtype=np.int64).reshape(-1)
    B = len(t)
    y = np.zeros((B, max_keys), dtype=np.float32)
    kinds = np.full((B, max_keys), -1, dtype=np.int64)
    m = min(ep.n, max_keys)
    y[:, :m] = ep.labels(t)[:, :m]
    kinds[:, :m] = ep.kinds[:m]
    return dict(y=y, kinds=kinds, m=np.full(B, m, dtype=np.int64))


__all__ = ['DEFAULT_EFFECT', 'EffectPlan', 'KIND_FINAL', 'KIND_GRASP', 'KIND_NAMES', 'KIND_RELEASE', 'MAX_KEYS',
           'contact_pairs', 'effect_metadata', 'effect_plan', 'query_labels', 'to_prompt_plan']
