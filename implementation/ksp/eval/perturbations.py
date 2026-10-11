"""Recovery perturbations P1-P4 with explicit triggers on simulator state (E0.3, final recovery tests).

The trigger/decision logic is pure and operates on per-step *snapshots* (the probe row produced by
``libero_state.ProbeSpec.probe`` after the previous control step). Simulator writes go through an
``ops`` object (:class:`SimOps` on the server; a fake in unit tests), so this module never imports LIBERO.

P1 grasp slip       : target object grasped for `grasp_hold_steps` consecutive control steps (0.3 s) ->
                      gripper command forced open for `open_steps` steps (policy actions otherwise
                      unchanged; the policy continues from the current state).
P2 target displaced : EEF within `radius_m` (8 cm) of the not-yet-grasped pick object -> object translated
                      horizontally by `distance_m` (4 cm; or U(distance_range_m), test-only 3-8 cm) in a
                      seeded random direction; first collision-free direction that stays inside the table
                      bounds wins (else not applied, recorded).
P3 transport drop   : target grasped and lifted >= `lift_m` (5 cm) above its rest height -> teleported to a
                      seeded random free table spot (>= `min_object_separation_m` from every other object,
                      inside the table bounds) at rest height/orientation, and gripper forced open.
P4 effect reversal  : first persistent execution stage (open / place) achieved stably for `stable_steps`
                      (1 s) and the EEF has moved > `away_m` from it (or a later stage has started) ->
                      Open -> joint set to the closed value; Turnon -> knob set to the off value;
                      Place -> object moved back to its initial pose.
Every perturbation fires at most once per trial. The record holds the trigger step (policy control step
index), details, and stage predicate values before/after the application.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ksp.eval.oracle_events import TRANSIENT_VERBS, parse_stage, stage_achievement, next_unsatisfied, transient_flags

PERTURBATIONS = ("P1", "P2", "P3", "P4")

DEFAULT_PARAMS: Dict[str, dict] = {
    "P1": dict(grasp_hold_steps=6, open_steps=10),
    "P2": dict(radius_m=0.08, distance_m=0.04, distance_range_m=None, n_directions=16, lift_m=0.002),
    "P3": dict(lift_m=0.05, open_steps=10, n_candidates=64, min_object_separation_m=0.08, table_margin_m=0.05,
               drop_height_m=0.005),
    "P4": dict(stable_steps=20, away_m=0.10),
}


@dataclass
class PerturbationPlan:
    kind: str
    seed: int
    params: dict = field(default_factory=dict)
    stage_index: Optional[int] = None

    def resolved_params(self) -> dict:
        p = dict(DEFAULT_PARAMS[self.kind])
        p.update(self.params or {})
        return p

    def to_json(self) -> dict:
        return dict(kind=self.kind, seed=int(self.seed), params=self.resolved_params(), stage_index=self.stage_index)


def select_target_stage(stages: Sequence[str], kind: str, stage_index: Optional[int] = None) -> Tuple[int, str, Tuple[str, ...]]:
    """P1-P3: first Grasp stage (its object is the target). P4: first persistent (non grasp/touch) stage."""
    parsed = [parse_stage(s) for s in stages]
    if stage_index is not None:
        v, a = parsed[stage_index]
        return stage_index, v, a
    for i, (v, a) in enumerate(parsed):
        if kind in ("P1", "P2", "P3") and v == "grasp":
            return i, v, a
        if kind == "P4" and v not in TRANSIENT_VERBS:
            return i, v, a
    raise ValueError(f"no stage suitable for {kind} in {list(stages)}")


# ----------------------------------------------------------------------------
# pure geometry helpers
# ----------------------------------------------------------------------------


def displacement_candidates(rng: np.random.Generator, distance: float, n_directions: int) -> np.ndarray:
    """(n, 2) horizontal displacements of length `distance`, evenly spaced from a random start angle."""
    theta0 = rng.uniform(0, 2 * np.pi)
    th = theta0 + 2 * np.pi * np.arange(n_directions) / n_directions
    return distance * np.stack([np.cos(th), np.sin(th)], axis=1)


def table_bounds(init_xy: np.ndarray, margin: float) -> Tuple[float, float, float, float]:
    """Axis-aligned bounds (xmin, xmax, ymin, ymax) = bounding box of the initial object positions expanded
    by `margin`. Used as a conservative 'reachable table area' (all objects start on the table)."""
    xy = np.asarray(init_xy, dtype=np.float64).reshape(-1, 2)
    return (float(xy[:, 0].min() - margin), float(xy[:, 0].max() + margin),
            float(xy[:, 1].min() - margin), float(xy[:, 1].max() + margin))


def in_bounds(xy: np.ndarray, bounds: Tuple[float, float, float, float]) -> bool:
    return bounds[0] <= xy[0] <= bounds[1] and bounds[2] <= xy[1] <= bounds[3]


def free_spot_candidates(rng: np.random.Generator, bounds, others_xy: np.ndarray, min_sep: float, n: int) -> np.ndarray:
    """Uniform samples inside bounds that keep >= min_sep from all other objects (order = sample order)."""
    pts = np.stack([rng.uniform(bounds[0], bounds[1], n), rng.uniform(bounds[2], bounds[3], n)], axis=1)
    others = np.asarray(others_xy, dtype=np.float64).reshape(-1, 2)
    if len(others):
        d = np.min(np.linalg.norm(pts[:, None, :] - others[None, :, :], axis=-1), axis=1)
        pts = pts[d >= min_sep]
    return pts


# ----------------------------------------------------------------------------
# perturber state machine
# ----------------------------------------------------------------------------


class Perturber:
    """One per trial, lives inside the env worker.

    Usage per control step (policy phase only):
        gripper_override = perturber.step(t, snapshot, ops)   # before executing the policy action
    `snapshot` is the probe row after the previous step; `ops` provides simulator writes:
        teleport(name, pos, quat_wxyz), collisions(name) -> list, set_articulation(site, q),
        close_value(site) -> float, turnoff_value(name) -> float, set_object_joints(name, q),
        entity_position(name) -> (3,), stage_values() -> (S,) bool.
    Returns None or the gripper command (-1.0 = open) that overrides the policy's gripper channel."""

    def __init__(self, plan: PerturbationPlan, stages: Sequence[str], object_names: Sequence[str]):
        if plan.kind not in PERTURBATIONS:
            raise ValueError(f"unknown perturbation {plan.kind}")
        self.plan = plan
        self.p = plan.resolved_params()
        self.stages = list(stages)
        self.transient = transient_flags(self.stages)
        self.objects = list(object_names)
        self.stage_index, self.verb, self.args = select_target_stage(self.stages, plan.kind, plan.stage_index)
        self.target = self.args[0] if self.args else None
        self.target_idx = self.objects.index(self.target) if self.target in self.objects else None
        self.rng = np.random.default_rng(np.random.SeedSequence([int(plan.seed) & ((1 << 63) - 1),
                                                                 PERTURBATIONS.index(plan.kind)]))
        self.done = False
        self.override_remaining = 0
        self.hold = 0
        self.stable = 0
        self.initial: Optional[dict] = None
        self.record: dict = dict(kind=plan.kind, plan=plan.to_json(), stage_index=self.stage_index,
                                 stage=self.stages[self.stage_index], target=self.target, applied=False,
                                 triggered=False, trigger_step=None, reason="not_triggered")
        if plan.kind in ("P1", "P2", "P3") and self.target_idx is None:
            self.record["reason"] = f"target {self.target} is not a movable object"
            self.done = True

    # -- initial state (first policy-phase snapshot) --------------------------------------------
    def observe_initial(self, snap: dict) -> None:
        self.initial = dict(obj_pos=np.asarray(snap["obj_pos"]).copy(), obj_quat=np.asarray(snap["obj_quat"]).copy())

    # -- triggers (pure) -------------------------------------------------------------------------
    def check_trigger(self, snap: dict) -> bool:
        k = self.plan.kind
        if k == "P1":
            self.hold = self.hold + 1 if bool(snap["grasped"][self.target_idx]) else 0
            return self.hold >= int(self.p["grasp_hold_steps"])
        if k == "P2":
            if bool(snap["grasped"][self.target_idx]):
                return False
            ach = stage_achievement(np.asarray(snap["stage_values"])[None], self.transient)[0]
            if ach[self.stage_index]:
                return False
            d = np.linalg.norm(np.asarray(snap["eef_pos"]) - np.asarray(snap["obj_pos"][self.target_idx]))
            return bool(d <= float(self.p["radius_m"]))
        if k == "P3":
            if not bool(snap["grasped"][self.target_idx]) or self.initial is None:
                return False
            lift = float(snap["obj_pos"][self.target_idx][2] - self.initial["obj_pos"][self.target_idx][2])
            return lift >= float(self.p["lift_m"])
        if k == "P4":
            sv = np.asarray(snap["stage_values"], bool)
            ach = stage_achievement(sv[None], self.transient)[0]
            self.stable = self.stable + 1 if ach[self.stage_index] else 0
            if self.stable < int(self.p["stable_steps"]):
                return False
            later_started = bool(ach[self.stage_index + 1:].any()) if self.stage_index + 1 < len(sv) else False
            anchor = snap.get("anchor_pos")
            away = True if anchor is None else bool(np.linalg.norm(np.asarray(snap["eef_pos"]) - np.asarray(anchor)) > float(self.p["away_m"]))
            return away or later_started
        return False

    # -- step ------------------------------------------------------------------------------------
    def step(self, t: int, snap: dict, ops) -> Optional[float]:
        if self.initial is None:
            self.observe_initial(snap)
        if not self.done and self.check_trigger(snap):
            self.done = True
            self.record.update(triggered=True, trigger_step=int(t), reason="applied")
            before = np.asarray(snap["stage_values"], bool)
            self.record["stage_values_before"] = before.astype(int).tolist()
            try:
                applied, details = self._apply(snap, ops)
            except Exception as exc:  # never crash a rollout because of a perturbation
                applied, details = False, dict(error=f"{type(exc).__name__}: {exc}")
            self.record["applied"] = bool(applied)
            self.record["details"] = details
            if not applied:
                self.record["reason"] = details.get("error") or details.get("reason", "not_applied")
            after = np.asarray(ops.stage_values(), bool)
            self.record["stage_values_after"] = after.astype(int).tolist()
            ach = stage_achievement(after[None], self.transient)
            self.record["next_unsatisfied_after"] = int(next_unsatisfied(ach)[0])
        if self.override_remaining > 0:
            self.override_remaining -= 1
            return -1.0
        return None

    def _apply(self, snap: dict, ops) -> Tuple[bool, dict]:
        k, p = self.plan.kind, self.p
        if k == "P1":
            self.override_remaining = int(p["open_steps"])
            return True, dict(open_steps=int(p["open_steps"]))
        obj_pos = np.asarray(snap["obj_pos"], dtype=np.float64)
        obj_quat = np.asarray(snap["obj_quat"], dtype=np.float64)
        bounds = table_bounds(self.initial["obj_pos"][:, :2], float(p.get("table_margin_m", 0.05)))
        if k == "P2":
            rng_d = p.get("distance_range_m")
            dist = float(self.rng.uniform(*rng_d)) if rng_d else float(p["distance_m"])
            pos0, quat0 = obj_pos[self.target_idx].copy(), obj_quat[self.target_idx].copy()
            tried = 0
            for dxy in displacement_candidates(self.rng, dist, int(p["n_directions"])):
                new = pos0 + np.array([dxy[0], dxy[1], float(p["lift_m"])])
                if not in_bounds(new[:2], bounds):
                    continue
                tried += 1
                ops.teleport(self.target, new, quat0)
                hits = ops.collisions(self.target)
                if not hits:
                    return True, dict(distance_m=dist, displacement=dxy.tolist(), from_pos=pos0.tolist(),
                                      to_pos=new.tolist(), directions_tried=tried)
            ops.teleport(self.target, pos0, quat0)
            return False, dict(reason="no_collision_free_direction", distance_m=dist, directions_tried=tried)
        if k == "P3":
            others = np.delete(obj_pos[:, :2], self.target_idx, axis=0)
            rest_z = float(self.initial["obj_pos"][self.target_idx][2]) + float(p["drop_height_m"])
            quat0 = self.initial["obj_quat"][self.target_idx]
            pos_before = obj_pos[self.target_idx].copy()
            cands = free_spot_candidates(self.rng, bounds, others, float(p["min_object_separation_m"]), int(p["n_candidates"]))
            for i, xy in enumerate(cands):
                new = np.array([xy[0], xy[1], rest_z])
                ops.teleport(self.target, new, quat0)
                if not ops.collisions(self.target):
                    self.override_remaining = int(p["open_steps"])
                    return True, dict(from_pos=pos_before.tolist(), to_pos=new.tolist(), candidates_tried=i + 1,
                                      open_steps=int(p["open_steps"]))
            ops.teleport(self.target, pos_before, obj_quat[self.target_idx])
            return False, dict(reason="no_free_table_spot", candidates=int(len(cands)))
        if k == "P4":
            if self.verb == "open":
                site = self.args[0]
                q = ops.close_value(site)
                ops.set_articulation(site, q)
                return True, dict(effect="articulation_closed", site=site, qpos=float(q))
            if self.verb == "turnon":
                name = self.args[0]
                q = ops.turnoff_value(name)
                ops.set_object_joints(name, q)
                return True, dict(effect="turned_off", object=name, qpos=float(q))
            if self.verb == "place" and self.args[0] in self.objects:
                i = self.objects.index(self.args[0])
                pos0, quat0 = self.initial["obj_pos"][i], self.initial["obj_quat"][i]
                cur_p, cur_q = obj_pos[i].copy(), obj_quat[i].copy()
                ops.teleport(self.args[0], pos0 + np.array([0, 0, 0.002]), quat0)
                hits = ops.collisions(self.args[0])
                if hits:
                    ops.teleport(self.args[0], cur_p, cur_q)
                    return False, dict(reason="initial_pose_occupied", collisions=list(hits))
                return True, dict(effect="object_returned_to_initial_pose", object=self.args[0],
                                  from_pos=cur_p.tolist(), to_pos=pos0.tolist())
            return False, dict(reason=f"unsupported P4 stage verb {self.verb}")
        return False, dict(reason="unknown")

    def anchor_name(self) -> Optional[str]:
        """Entity whose position defines 'EEF moved away' for P4."""
        if self.plan.kind != "P4" or not self.args:
            return None
        return self.args[0]


class SimOps:
    """Server implementation of the ops interface over a LIBERO problem env (`inner`)."""

    def __init__(self, inner, probe_spec):
        from ksp.eval import libero_state as ls
        self.inner, self.spec, self.ls = inner, probe_spec, ls

    def teleport(self, name, pos, quat_wxyz):
        self.ls.set_object_pose(self.inner, name, pos, quat_wxyz)

    def collisions(self, name):
        return self.ls.object_collisions(self.inner, name)

    def set_articulation(self, site, q):
        self.ls.set_articulation(self.inner, site, q)

    def close_value(self, site):
        return self.ls.articulation_close_value(self.inner, site)

    def entity_position(self, name):
        return self.ls.entity_position(self.inner, name)

    def turnoff_value(self, name):
        return self.ls.turnoff_value(self.inner, name)

    def set_object_joints(self, name, q):
        self.ls.set_object_joints(self.inner, name, q)

    def stage_values(self):
        return np.asarray([self.ls.eval_stage(self.inner, v, a, self.spec.errors) for v, a in self.spec.parsed], bool)


def next_unsatisfied_sequence(stage_values: np.ndarray, stages: Sequence[str], start: int = 0) -> List[List[int]]:
    """Run-length [[first_step, stage_index], ...] of the next unsatisfied stage from `start` on."""
    ach = stage_achievement(np.asarray(stage_values, bool), transient_flags(stages))
    nu = next_unsatisfied(ach)[start:]
    out: List[List[int]] = []
    for i, v in enumerate(nu):
        if not out or out[-1][1] != int(v):
            out.append([int(start + i), int(v)])
    return out
