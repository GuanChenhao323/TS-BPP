"""Constrained-executor envelope: per-step feasibility labels and action clamping.

KSP v4 d (Tier 2): |dpos| <= 0.015 m/step, |drot| <= 0.05 rad/step, workspace
box z <= z_table + 0.35, |y| <= 0.30, x in a range containing all natural demos
(computed from data). Frames outside the envelope get m = 0; any violation makes
the demo infeasible. The execution wrapper clips + clamps with the same function
(``clamp_action``), so labels and executor share one definition.

Index convention (canonical / create_dataset layout, length T):
  states[k]  = simulator state BEFORE actions[k]
  obs[k]     = observation AFTER actions[k]   (ee_pos[k], ee_ori[k])
  actions[k] = raw 7-d OSC delta command [dpos(3), axis-angle drot(3), gripper]
Labels are indexed like ``actions`` (raw index k). The EE position from which
action k is issued is ee_pos[k-1]; for k = 0 that pre-action observation is not
stored and ee_pos[0] is used (flagged in ``first_step_position_approx``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .constants import ACTION_CLIP, OSC_POS_SCALE_M, OSC_ROT_SCALE_RAD

MOTION_SOURCES = ("commanded", "achieved", "both")


@dataclass(frozen=True)
class Envelope:
    max_dpos_m: float = 0.015
    max_drot_rad: float = 0.05
    z_table: Optional[float] = None       # table-top height (world z); required for the z bound
    z_above_table_m: float = 0.35
    y_abs_max_m: float = 0.30
    x_range: Optional[Tuple[float, float]] = None   # computed from natural demos
    pos_scale: float = OSC_POS_SCALE_M
    rot_scale: float = OSC_ROT_SCALE_RAD

    @property
    def z_max(self):
        return None if self.z_table is None else self.z_table + self.z_above_table_m

    def to_json(self):
        d = asdict(self)
        d["z_max"] = self.z_max
        return d


# ----------------------------------------------------------------------------
# motion measures
# ----------------------------------------------------------------------------


def commanded_motion(actions, pos_scale=OSC_POS_SCALE_M, rot_scale=OSC_ROT_SCALE_RAD):
    """Metric set-point offsets the OSC controller receives (after its [-1,1] clip)."""
    a = np.clip(np.asarray(actions, dtype=float), -ACTION_CLIP, ACTION_CLIP)
    if a.ndim != 2 or a.shape[1] < 6:
        raise ValueError("actions must be (T, >=6)")
    return (np.linalg.norm(a[:, :3], axis=1) * pos_scale,
            np.linalg.norm(a[:, 3:6], axis=1) * rot_scale)


def _axis_angle_to_matrix(v):
    v = np.asarray(v, dtype=float)
    theta = np.linalg.norm(v, axis=-1, keepdims=True)
    k = np.where(theta > 1e-12, v / np.maximum(theta, 1e-12), 0.0)
    K = np.zeros(v.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2] = -k[..., 2], k[..., 1]
    K[..., 1, 0], K[..., 1, 2] = k[..., 2], -k[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -k[..., 1], k[..., 0]
    t = theta[..., None]
    eye = np.broadcast_to(np.eye(3), K.shape)
    return eye + np.sin(t) * K + (1 - np.cos(t)) * (K @ K)


def rotation_angle_between(r1, r2):
    """Geodesic angle between rotation matrices (..., 3, 3)."""
    rel = np.swapaxes(r1, -1, -2) @ r2
    cos = (np.trace(rel, axis1=-2, axis2=-1) - 1.0) / 2.0
    return np.arccos(np.clip(cos, -1.0, 1.0))


def achieved_motion(ee_pos, ee_ori_axis_angle=None):
    """Achieved per-step EE motion for action k: obs[k] vs obs[k-1] (0 for k = 0)."""
    p = np.asarray(ee_pos, dtype=float)
    dpos = np.zeros(len(p))
    dpos[1:] = np.linalg.norm(np.diff(p, axis=0), axis=1)
    drot = np.zeros(len(p))
    if ee_ori_axis_angle is not None:
        R = _axis_angle_to_matrix(np.asarray(ee_ori_axis_angle, dtype=float))
        drot[1:] = rotation_angle_between(R[:-1], R[1:])
    return dpos, drot


def pre_action_positions(ee_pos):
    p = np.asarray(ee_pos, dtype=float)
    pre = np.empty_like(p)
    pre[0] = p[0]
    pre[1:] = p[:-1]
    return pre


# ----------------------------------------------------------------------------
# labels
# ----------------------------------------------------------------------------


def label_steps(actions, ee_pos, envelope: Envelope, *, ee_ori=None, source: str = "commanded") -> Dict[str, np.ndarray]:
    """Per-step boolean labels, all shaped like ``actions[:, 0]``.

    source: 'commanded' checks the set-point offsets the executor would have to
    produce (what the wrapper clamps); 'achieved' checks measured EE motion;
    'both' requires both. The workspace box is checked on the commanded target
    position pre_action_ee_pos + dpos_cmd (and, if the box is defined, the
    achieved post-action position too when source != 'commanded').
    """
    if source not in MOTION_SOURCES:
        raise ValueError(f"source must be one of {MOTION_SOURCES}")
    a = np.asarray(actions, dtype=float)
    p = np.asarray(ee_pos, dtype=float)
    if len(a) != len(p):
        raise ValueError("actions and ee_pos lengths differ")
    cmd_pos, cmd_rot = commanded_motion(a, envelope.pos_scale, envelope.rot_scale)
    ach_pos, ach_rot = achieved_motion(p, ee_ori)
    tol = 1e-9
    cmd_ok_pos = cmd_pos <= envelope.max_dpos_m + tol
    cmd_ok_rot = cmd_rot <= envelope.max_drot_rad + tol
    ach_ok_pos = ach_pos <= envelope.max_dpos_m + tol
    ach_ok_rot = ach_rot <= envelope.max_drot_rad + tol if ee_ori is not None else np.ones(len(a), bool)
    if source == "commanded":
        dpos_ok, drot_ok = cmd_ok_pos, cmd_ok_rot
    elif source == "achieved":
        dpos_ok, drot_ok = ach_ok_pos, ach_ok_rot
    else:
        dpos_ok, drot_ok = cmd_ok_pos & ach_ok_pos, cmd_ok_rot & ach_ok_rot
    target = pre_action_positions(p) + np.clip(a[:, :3], -ACTION_CLIP, ACTION_CLIP) * envelope.pos_scale
    points = [target] if source == "commanded" else [target, p]
    box_ok = np.ones(len(a), bool)
    for q in points:
        box_ok &= in_box(q, envelope)
    feasible = dpos_ok & drot_ok & box_ok
    return {"action_feasible": feasible, "dpos_ok": dpos_ok, "drot_ok": drot_ok, "box_ok": box_ok,
            "commanded_dpos_m": cmd_pos.astype(np.float32), "commanded_drot_rad": cmd_rot.astype(np.float32),
            "achieved_dpos_m": ach_pos.astype(np.float32), "achieved_drot_rad": ach_rot.astype(np.float32)}


def in_box(points, envelope: Envelope) -> np.ndarray:
    q = np.asarray(points, dtype=float).reshape(-1, 3)
    ok = np.abs(q[:, 1]) <= envelope.y_abs_max_m + 1e-9
    if envelope.z_max is not None:
        ok &= q[:, 2] <= envelope.z_max + 1e-9
    if envelope.x_range is not None:
        ok &= (q[:, 0] >= envelope.x_range[0] - 1e-9) & (q[:, 0] <= envelope.x_range[1] + 1e-9)
    return ok


def x_range_from_episodes(ee_positions: Iterable[np.ndarray], margin_m: float = 0.0) -> Tuple[float, float]:
    """Smallest x interval containing every natural-demo EE position (and commanded target)."""
    lo, hi = np.inf, -np.inf
    for p in ee_positions:
        p = np.asarray(p, dtype=float)
        if len(p):
            lo, hi = min(lo, float(p[:, 0].min())), max(hi, float(p[:, 0].max()))
    if not np.isfinite(lo):
        raise ValueError("No positions supplied")
    return (lo - margin_m, hi + margin_m)


def demo_summary(labels: Dict[str, np.ndarray]) -> dict:
    f = labels["action_feasible"]
    return {"n_steps": int(len(f)), "n_infeasible_steps": int((~f).sum()),
            "infeasible": bool((~f).any()),
            "n_dpos_violations": int((~labels["dpos_ok"]).sum()),
            "n_drot_violations": int((~labels["drot_ok"]).sum()),
            "n_box_violations": int((~labels["box_ok"]).sum()),
            "max_commanded_dpos_m": float(labels["commanded_dpos_m"].max(initial=0.0)),
            "max_commanded_drot_rad": float(labels["commanded_drot_rad"].max(initial=0.0)),
            "max_achieved_dpos_m": float(labels["achieved_dpos_m"].max(initial=0.0))}


# ----------------------------------------------------------------------------
# far-target score
# ----------------------------------------------------------------------------


def gripper_events(gripper_actions, threshold: float = 0.0):
    """(close_indices, open_indices) from the gripper command sign changes."""
    g = np.asarray(gripper_actions, dtype=float) > threshold
    change = np.flatnonzero(g[1:] != g[:-1]) + 1
    closes = [int(i) for i in change if g[i]]
    opens = [int(i) for i in change if not g[i]]
    return closes, opens


def far_target_score(ee_pos, gripper_actions) -> dict:
    """How far the demo's targets are from its start.

    transport_m: summed xy distance between each grasp (close) and the following
    release (open); reach_m: max xy distance of the EE from its initial position.
    score = max(transport_m, reach_m) is used for the infeasible-subset selection.
    """
    p = np.asarray(ee_pos, dtype=float)
    closes, opens = gripper_events(gripper_actions)
    transport = 0.0
    for c in closes:
        later = [o for o in opens if o > c]
        if later:
            transport += float(np.linalg.norm(p[later[0], :2] - p[c, :2]))
    reach = float(np.max(np.linalg.norm(p[:, :2] - p[0, :2], axis=1))) if len(p) else 0.0
    return {"transport_m": transport, "reach_m": reach, "score": max(transport, reach),
            "n_closes": len(closes)}


# ----------------------------------------------------------------------------
# executor clamp (shared with env_wrapper)
# ----------------------------------------------------------------------------


def clamp_action(action, ee_pos, envelope: Envelope):
    """Clip a 7-d OSC delta action into the envelope; returns (action, violations).

    1. per-axis clip to [-1, 1] (what the controller would do anyway);
    2. scale the position part so |dpos_cmd| <= max_dpos (direction kept);
    3. scale the rotation part so |drot_cmd| <= max_drot (axis kept);
    4. clamp the commanded target ee_pos + dpos into the workspace box.
    """
    a = np.asarray(action, dtype=float).copy()
    if a.shape != (7,):
        raise ValueError("Expected a single 7-d delta action")
    v = {"axis_clip": bool(np.any(np.abs(a) > ACTION_CLIP + 1e-12)), "dpos": False, "drot": False, "box": False}
    a = np.clip(a, -ACTION_CLIP, ACTION_CLIP)
    dpos = a[:3] * envelope.pos_scale
    n = np.linalg.norm(dpos)
    if n > envelope.max_dpos_m + 1e-12:
        dpos *= envelope.max_dpos_m / n
        v["dpos"] = True
    drot = a[3:6] * envelope.rot_scale
    n = np.linalg.norm(drot)
    if n > envelope.max_drot_rad + 1e-12:
        drot *= envelope.max_drot_rad / n
        v["drot"] = True
    if ee_pos is not None:
        p = np.asarray(ee_pos, dtype=float)
        target = p + dpos
        lo = np.array([-np.inf, -envelope.y_abs_max_m, -np.inf])
        hi = np.array([np.inf, envelope.y_abs_max_m, np.inf])
        if envelope.x_range is not None:
            lo[0], hi[0] = envelope.x_range
        if envelope.z_max is not None:
            hi[2] = envelope.z_max
        clamped = np.clip(target, lo, hi)
        if not np.allclose(clamped, target):
            v["box"] = True
            dpos = clamped - p
            # never let the box clamp exceed the speed bound (EE already outside the box)
            n = np.linalg.norm(dpos)
            if n > envelope.max_dpos_m:
                dpos *= envelope.max_dpos_m / n
    a[:3] = dpos / envelope.pos_scale
    a[3:6] = drot / envelope.rot_scale
    return a, v


# ----------------------------------------------------------------------------
# infeasible subset (Tier 2 data): ~30% infeasible, correlated with far targets
# ----------------------------------------------------------------------------


def rank_correlation(x, y) -> float:
    """Spearman correlation (average ranks for ties), numpy only."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2:
        return float("nan")

    def ranks(v):
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v))
        sv = v[order]
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and sv[j + 1] == sv[i]:
                j += 1
            r[order[i:j + 1]] = (i + j) / 2.0
            i = j + 1
        return r

    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def select_infeasible_subset(per_task: Dict[str, List[dict]], *, target_fraction: float = 0.3,
                             keep_per_task: Optional[int] = None, mode: str = "far") -> dict:
    """Choose per-task demo subsets with ~target_fraction infeasible demos.

    per_task: task_uid -> list of {episode_uid, infeasible: bool, score: float}.
    For each task, keep K = keep_per_task (default: as many as the pool allows
    while hitting the fraction) demos: k = round(target_fraction * K) infeasible
    ones with the LARGEST far-target scores and K - k feasible ones with the
    SMALLEST scores (mode='far'); mode='uid' instead takes the first by
    episode-uid order (score-agnostic control). Tasks that cannot meet the
    quota with the requested K use the largest feasible K and are reported.
    """
    if not 0 <= target_fraction <= 1:
        raise ValueError("target_fraction must be in [0, 1]")
    if mode not in ("far", "uid"):
        raise ValueError("mode must be 'far' or 'uid'")
    selection, shortfalls = {}, {}
    all_inf, all_score = [], []
    for task, demos in sorted(per_task.items()):
        inf = [d for d in demos if d["infeasible"]]
        fea = [d for d in demos if not d["infeasible"]]
        if mode == "far":
            inf.sort(key=lambda d: (-d["score"], d["episode_uid"]))
            fea.sort(key=lambda d: (d["score"], d["episode_uid"]))
        else:
            inf.sort(key=lambda d: d["episode_uid"])
            fea.sort(key=lambda d: d["episode_uid"])
        K = keep_per_task if keep_per_task is not None else len(demos)
        K = min(K, len(demos))
        while K > 0:
            k = int(round(target_fraction * K))
            if k <= len(inf) and K - k <= len(fea):
                break
            K -= 1
        k = int(round(target_fraction * K))
        if keep_per_task is not None and K < keep_per_task:
            shortfalls[task] = {"requested": keep_per_task, "kept": K,
                                "available_infeasible": len(inf), "available_feasible": len(fea)}
        kept = inf[:k] + fea[:K - k]
        selection[task] = {"kept": sorted(d["episode_uid"] for d in kept),
                           "kept_feasible": sorted(d["episode_uid"] for d in fea[:K - k]),
                           "n_infeasible": k, "n_kept": K}
        all_inf += [d["infeasible"] for d in kept]
        all_score += [d["score"] for d in kept]
    n = len(all_inf)
    return {"selection": selection, "shortfalls": shortfalls,
            "n_kept": n, "infeasible_fraction": (sum(all_inf) / n) if n else float("nan"),
            "spearman_infeasible_vs_score": rank_correlation(all_inf, all_score),
            "target_fraction": target_fraction, "mode": mode}
