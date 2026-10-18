"""Server-side scripted planner for KSP EC (P1/P3) and B2 detour demonstrations.

``build_generator_class(native)`` subclasses upstream
``generate_demonstrations.TaskDemonstrationGenerator`` (module passed in, so this
file imports nothing from LIBERO/robosuite at import time). The upstream
planner is reused unchanged -- move_to_pose (P controller), move_from_to
(intermediate pose(s) incl. intermediate_pose_overrides, pregrasp 5 cm
approach, target_pos_variation_range), grasp/place/set-down, BDDL predicate
checks and the success tail of generate_single_demo -- with four hooks:

* B2 detours: ``_add_variation_to_pose`` is called by move_from_to exactly once
  per intermediate pose. For the auto-computed (dynamic) intermediate pose we
  replace it by 1-3 sampled waypoints (lateral, lift, orientation offsets,
  per-segment max_pos_speed, optional dwell). Pregrasp/grasp/place poses and the
  target variation are untouched. Override poses (precise lifts etc.) are kept.
  Which call is the dynamic pose is read from upstream's own log messages
  ("Using intermediate pose override ... num_poses=N", "Appending auto-computed").
* EC P1/P3: recorder pre/post-step hooks force the gripper open / teleport the
  held object, then raise PerturbationReplan at the end of the window; the
  episode controller replans from the next unsatisfied stage (regrasp, place).
* Grasp references: 'canonical' derives object-relative grasp poses from this
  task's canonical TRAIN demos (no LIBERO base teleop files needed, generalising
  tools/collect_libero_recovery.CanonicalExpert); 'native' uses upstream's
  teleop-data search (needs get_libero_path('datasets')/<base split>).
* Recording: self.env is an EpisodeRecorder over the raw env (camera obs on).

UNTESTED in the development sandbox (no LIBERO/robosuite/mujoco); see README.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import random
import re
import time
from typing import Dict, List, Optional

import numpy as np

from .constants import (CAP_INDEX, CONTROL_HZ, KIND_B2, KIND_EC_P1, KIND_EC_P3, OSC_POS_SCALE_M,
                        OSC_ROT_SCALE_RAD)
from .envelope import Envelope, label_steps
from .predicates import (eligible_p1_grasps, eligible_p3_places, next_unsatisfied_stage, parse_stage,
                         stage_verb)
from .recorder import EpisodeAbort, EpisodeRecorder, PerturbationReplan
from .schedules import (DetourConfig, P1Params, P3Params, detour_waypoints, intersect_boxes, sample_detour_stage,
                        sample_free_table_location, sample_p1, sample_p3, speed_to_action_cap)


class DetourFailed(EpisodeAbort):
    pass


_OVERRIDE_RE = re.compile(r"Using intermediate pose override:.*num_poses=(\d+)")
_AUTO_AFTER_RE = re.compile(r"Appending auto-computed intermediate pose")


@dataclass
class EpisodeSpec:
    kind: str
    attempt: int
    seed: int                 # env.seed() before reset (novel w.r.t. canonical seeds)
    demo_idx: int             # selects grasp reference (demo_idx % len) like upstream
    legacy_seed: int          # np.random / random seed for upstream variations
    rng_seed: int             # our Generator (perturbation / detour sampling)
    prefix: Optional[dict] = None   # actions_from replay source (see runner.plan_prefix)


@dataclass
class EpisodeResult:
    success: bool
    reason: str
    spec: EpisodeSpec
    arrays: Optional[dict] = None
    attrs: dict = field(default_factory=dict)
    log: dict = field(default_factory=dict)


def close_render_environment(env):
    """robosuite's MjrContext.free needs its OWN GL context current (see collect_libero_recovery)."""
    sim = getattr(env, "sim", None)
    context = getattr(sim, "_render_context_offscreen", None)
    if context is not None:
        try:
            context.gl_ctx.make_current()
        except Exception:
            pass
    env.close()


def make_current_render_context(env):
    try:
        env.sim._render_context_offscreen.gl_ctx.make_current()
        return True
    except Exception:
        return False


def build_generator_class(native):
    Base = native.TaskDemonstrationGenerator
    Rotation = native.Rotation

    class KSPDemoGenerator(Base):
        def __init__(self, bddl_file_path, *, run_dir, config_path, bddl_path, resolution=128,
                     grasp_reference="canonical", canonical_refs=None, detour_cfg: DetourConfig = DetourConfig(),
                     max_steps=3000, suppress_print=True, reach_box_xy=None, waypoint_xy_box=None):
            self.ksp_grasp_reference = grasp_reference
            self.ksp_canonical_refs = list(canonical_refs or [])
            self.ksp_detour_cfg = detour_cfg.validate()
            self.ksp_reach_box_xy = reach_box_xy
            self.ksp_waypoint_xy_box = waypoint_xy_box
            self.ksp_missing_grasp_refs = {}
            self._ksp_ref_env = None
            self._ksp_mode = None
            self._ksp_stage_ctx = None
            self._ksp_pending_segment = None
            # vis_grasp_poses=True is upstream's only switch for camera observations in the
            # generation env; image dumping is disabled in _process_matching_stage below.
            super().__init__(bddl_file_path, vis_grasp_poses=True, keep_failures=False, max_grasp_poses=None,
                             resolution=resolution, suppress_print=suppress_print, run_dir=run_dir,
                             config_path=config_path, bddl_path=bddl_path, skip_variations=False)
            wrapper = self.env
            if getattr(wrapper, "has_interaction", False):
                raise RuntimeError("Upstream DataCollectionWrapper unexpectedly interacted")
            self.raw_env = wrapper.env
            self._dc_wrapper = wrapper
            # Grasp references for every grasp stage, incl. replayed-prefix grasps (P1 regrasp).
            for stage in self.execution_steps:
                if stage_verb(stage) == "grasp" and stage not in self.relative_grasp_locations:
                    try:
                        self.relative_grasp_locations[stage] = self.get_rel_robot_pose_from_teleop_data(stage)
                    except Exception as exc:  # e.g. native mode without grasps_from metadata
                        self.ksp_missing_grasp_refs[stage] = f"{type(exc).__name__}: {exc}"
            if self._ksp_ref_env is not None:
                close_render_environment(self._ksp_ref_env)
                self._ksp_ref_env = None
            make_current_render_context(self.raw_env)
            self.recorder = EpisodeRecorder(self.raw_env, max_steps=max_steps,
                                            robot_state_fn=lambda env, obs: env.get_robot_state_vector(obs),
                                            abs_action_fn=self._abs_action, monitor_fn=self._monitor)
            self.env = self.recorder
            self.n_prefix = len(self.actions_from_steps) if self.actions_from is not None else 0
            self.controller_info = self._controller_info()

        # ------------------------------------------------------------------
        # environment facts
        # ------------------------------------------------------------------
        def _controller_info(self):
            c = self.raw_env.robots[0].controller
            info = {"type": type(c).__name__, "control_freq": getattr(self.raw_env, "control_freq", None)}
            for name in ("input_max", "input_min", "output_max", "output_min", "kp", "use_delta"):
                value = getattr(c, name, None)
                info[name] = np.asarray(value).tolist() if value is not None else None
            out_max = np.asarray(info.get("output_max") or [], dtype=float)
            info["matches_ksp_constants"] = bool(
                out_max.shape == (6,) and np.allclose(out_max[:3], OSC_POS_SCALE_M)
                and np.allclose(out_max[3:], OSC_ROT_SCALE_RAD) and info["control_freq"] == CONTROL_HZ)
            return info

        def _abs_action(self, env, action):
            controller = env.robots[0].controller
            return np.concatenate([controller.goal_pos, Rotation.from_matrix(controller.goal_ori).as_rotvec(),
                                   np.asarray(action[-1:], dtype=float)])

        def _grasped(self, obj):
            return bool(self.check_object_grasped(self.raw_env, obj)[0])

        def _stage_sat(self):
            sat, grasped = [], {}
            for stage in self.execution_steps:
                verb, args = parse_stage(stage)
                if verb == "grasp":
                    if args and args[0] not in grasped:
                        grasped[args[0]] = self._grasped(args[0])
                    sat.append(None)
                elif verb == "touch":
                    sat.append(None)
                else:
                    try:
                        sat.append(bool(self.check_predicate_success(self.raw_env, stage)))
                    except Exception:
                        sat.append(None)
            return sat, grasped

        def _monitor(self, recorder, obs):
            sat, grasped = self._stage_sat()
            return {"next_unsatisfied_stage": next_unsatisfied_stage(self.execution_steps, sat, grasped)}

        def estimate_table_top_z(self):
            model, data = self.raw_env.sim.model, self.raw_env.sim.data
            tops = []
            for g in range(model.ngeom):
                name = (model.geom_id2name(g) or "") + " " + (model.body_id2name(int(model.geom_bodyid[g])) or "")
                if "table" in name and int(model.geom_type[g]) == 6:  # mjGEOM_BOX
                    tops.append(float(data.geom_xpos[g][2] + model.geom_size[g][2]))
            if tops:
                return max(tops), "table_box_geom_top"
            bottoms = []
            for name in getattr(self.raw_env, "objects_dict", {}):
                try:
                    pos = native.get_object_pose(self.raw_env, name)[:3]
                    bottoms.append(float(pos[2] + native.get_object_min_z(self.raw_env, name)))
                except Exception:
                    continue
            if bottoms:
                return min(bottoms), "min_object_bottom"
            return None, "unknown"

        # ------------------------------------------------------------------
        # grasp references
        # ------------------------------------------------------------------
        def _process_matching_stage_for_rel_robot_pose(self, *args, **kwargs):
            old = self.vis_grasp_poses
            self.vis_grasp_poses = False  # no image dumps / camera in reference envs
            try:
                return super()._process_matching_stage_for_rel_robot_pose(*args, **kwargs)
            finally:
                self.vis_grasp_poses = old

        def get_rel_robot_pose_from_teleop_data(self, stage):
            verb, args = parse_stage(stage)
            if self.ksp_grasp_reference != "canonical" or verb != "grasp":
                return super().get_rel_robot_pose_from_teleop_data(stage)
            object_name = args[0]
            if not self.ksp_canonical_refs:
                raise ValueError("Canonical grasp reference requested but no canonical TRAIN demos supplied")
            if self._ksp_ref_env is None:
                self._ksp_ref_env, _, _ = native.get_environment(self.bddl_file_path, use_camera_obs=False,
                                                                 suppress_print=True)
                self._ksp_ref_env.seed(7)
                self._ksp_ref_env.reset()
            ref = self._ksp_ref_env
            width = len(ref.sim.get_state().flatten())
            out = []
            for item in self.ksp_canonical_refs:
                states = item["states"]
                if states.shape[1] != width:
                    raise ValueError(f"Canonical state width {states.shape[1]} != env {width} ({item['demo_key']})")
                for index, state in enumerate(states):
                    native.set_sim_state_from_flattened_with_update(ref, state)
                    if self.check_object_grasped(ref, object_name)[0]:
                        robot = native.get_robot_poses_at_current_state(ref)
                        obj = native.get_object_pose(ref, object_name)
                        out.append({"relative_pose": native.compute_relative_pose(robot, obj),
                                    "object_name": object_name, "use_position_only": False,
                                    "ksp_reference": {"demo_key": item["demo_key"], "state_index": index}})
                        break
            if not out:
                raise ValueError(f"No grasp of {object_name} found in canonical TRAIN demos")
            return out

        # ------------------------------------------------------------------
        # upstream hooks: stage context, detours
        # ------------------------------------------------------------------
        def _print(self, *args, **kwargs):
            ctx = self._ksp_stage_ctx
            if ctx is not None and args and isinstance(args[0], str):
                m = _OVERRIDE_RE.search(args[0])
                if m:
                    ctx["override_n"] = int(m.group(1))
                elif _AUTO_AFTER_RE.search(args[0]):
                    ctx["auto_after"] = True
            return super()._print(*args, **kwargs)

        def complete_stage(self, from_stage, to_stage, demo_idx=0):
            index = self._ksp_current_index
            self.recorder.annotate(stage_index=index)
            self._ksp_phase = "stage"
            self._ksp_stage_steps = 0
            return super().complete_stage(from_stage, to_stage, demo_idx=demo_idx)

        def set_down_object(self, *args, **kwargs):
            self._ksp_phase = "set_down"
            return super().set_down_object(*args, **kwargs)

        def move_from_to(self, from_location_name, to_stage, *args, **kwargs):
            obs = self.raw_env._get_observations()
            start = np.asarray(native.get_robot_poses_at_current_state(self.raw_env, obs=obs)[:3], dtype=float)
            self._ksp_stage_ctx = {"start": start, "override_n": None, "auto_after": False, "calls": 0,
                                   "stage": to_stage, "stage_index": self._ksp_current_index}
            try:
                return super().move_from_to(from_location_name, to_stage, *args, **kwargs)
            finally:
                self._ksp_stage_ctx = None

        def _is_dynamic_pose_call(self, call_index):
            ctx = self._ksp_stage_ctx
            if ctx is None:
                return False
            if ctx["override_n"] is None:
                return call_index == 0
            return ctx["auto_after"] and call_index == ctx["override_n"]

        def _add_variation_to_pose(self, pose, enable_position_variation=True, enable_rotation_variation=True):
            ctx = self._ksp_stage_ctx
            call_index = -1
            if ctx is not None:
                call_index = ctx["calls"]
                ctx["calls"] += 1
            if (self._ksp_mode != KIND_B2 or not enable_position_variation
                    or not self._is_dynamic_pose_call(call_index)):
                return super()._add_variation_to_pose(pose, enable_position_variation, enable_rotation_variation)
            holding = not enable_rotation_variation
            cfg = self.ksp_detour_cfg
            plan = sample_detour_stage(self._ksp_rng, cfg)
            limits = [v for v in (self.max_height.get(self.base_split_name),
                                  self.max_intermediate_pose_height.get(self.base_split_name)) if v is not None]
            z_max = min(limits) if limits else None
            positions, info = detour_waypoints(ctx["start"], pose[:3], plan, z_max=z_max,
                                               xy_box=self.ksp_waypoint_xy_box)
            scale = cfg.holding_rot_scale if holding else 1.0
            base = Rotation.from_quat(pose[3:7], scalar_first=False)
            quats = [(Rotation.from_rotvec(np.asarray(rv) * scale) * base).as_quat(scalar_first=False)
                     for rv in plan.rotvecs]
            stage_log = {"stage_index": ctx["stage_index"], "stage": ctx["stage"], "holding": holding,
                         "plan": plan.to_json(), "positions": positions.tolist(), "geometry": info,
                         "upstream_intermediate_pose": np.asarray(pose).tolist(), "segments": []}
            self._ksp_detour_log.append(stage_log)
            for k in range(plan.n - 1):
                self._ksp_pending_segment = self._segment(stage_log, plan, k, positions, quats, holding)
                ok = self.move_to_pose(np.concatenate([positions[k], quats[k]]), close_gripper=holding,
                                       enable_early_termination=True)
                if not ok:
                    raise DetourFailed(f"waypoint {k} of stage {ctx['stage']} not reached")
            k = plan.n - 1
            self._ksp_pending_segment = self._segment(stage_log, plan, k, positions, quats, holding)
            return np.concatenate([positions[k], quats[k]])  # upstream moves here (early termination)

        def _segment(self, stage_log, plan, k, positions, quats, holding):
            seg = {"segment_id": self._ksp_segment_counter, "waypoint": k, "n_waypoints": plan.n,
                   "target_pos": positions[k].tolist(), "target_quat_xyzw": np.asarray(quats[k]).tolist(),
                   "nominal_speed_mps": plan.speeds[k], "action_norm_cap": speed_to_action_cap(plan.speeds[k]),
                   "dwell_steps": plan.dwell_steps[k], "holding": holding,
                   "z_clipped": stage_log["geometry"]["z_clipped"][k],
                   "xy_clipped": stage_log["geometry"]["xy_clipped"][k]}
            self._ksp_segment_counter += 1
            stage_log["segments"].append(seg)
            return seg

        def move_to_pose(self, pose, *args, **kwargs):
            seg = self._ksp_pending_segment
            self._ksp_pending_segment = None
            if seg is None:
                return super().move_to_pose(pose, *args, **kwargs)
            kwargs["max_pos_speed"] = seg["action_norm_cap"]
            kwargs["max_steps"] = max(int(kwargs.get("max_steps", 150)), self.ksp_detour_cfg.segment_max_steps)
            seg["start_rollout_step"] = self.recorder.steps
            self.recorder.annotate(segment_id=seg["segment_id"], waypoint_id=seg["waypoint"])
            try:
                ok = super().move_to_pose(pose, *args, **kwargs)
            finally:
                self.recorder.annotate(segment_id=-1, waypoint_id=-1)
            seg["end_rollout_step"] = self.recorder.steps
            seg["reached"] = bool(ok)
            if ok and seg["dwell_steps"] > 0:
                grip = 1.0 if kwargs.get("close_gripper", False) else -1.0
                self.recorder.annotate(segment_id=seg["segment_id"], waypoint_id=seg["waypoint"], dwell=True)
                try:
                    for _ in range(seg["dwell_steps"]):
                        self.env.step(np.array([0, 0, 0, 0, 0, 0, grip], dtype=float))
                finally:
                    self.recorder.annotate(segment_id=-1, waypoint_id=-1, dwell=False)
                seg["dwell_end_rollout_step"] = self.recorder.steps
            return ok

        # ------------------------------------------------------------------
        # EC perturbations (recorder hooks)
        # ------------------------------------------------------------------
        def _arm_p1(self, p: P1Params):
            st = {"params": p, "grasp_seen": None, "trigger": None, "window": 0, "released": 0,
                  "done": False, "effective": None}
            self._ksp_pert = st

            def pre(rec):
                if st["done"] or st["grasp_seen"] is None or st["trigger"] is not None:
                    return
                if rec.steps >= st["grasp_seen"] + p.delay_steps:
                    st["trigger"] = rec.steps
                    rec.gripper_override = -1.0
                    rec.annotate(perturbation_active=True)
                    rec.event("p1_force_open_start", object=p.object_name, delay_steps=p.delay_steps)

            def post(rec, obs):
                if st["done"]:
                    return
                if st["grasp_seen"] is None:
                    if self._ksp_current_index in (p.grasp_stage, p.grasp_stage + 1) and self._grasped(p.object_name):
                        st["grasp_seen"] = rec.steps - 1  # rollout step whose result first shows the grasp
                        rec.event("p1_grasp_detected", rollout_close_step=st["grasp_seen"])
                    return
                if st["trigger"] is None:
                    return
                st["window"] += 1
                held = self._grasped(p.object_name)
                st["released"] = 0 if held else st["released"] + 1
                end = (st["window"] >= p.min_open_steps and st["released"] >= p.released_margin_steps) \
                    or st["window"] >= p.max_open_steps
                if end:
                    st["done"], st["effective"] = True, not held
                    st["end"] = rec.steps
                    rec.gripper_override = None
                    rec.annotate(perturbation_active=False)
                    rec.event("p1_force_open_end", effective=not held, window_steps=st["window"])
                    raise PerturbationReplan("P1")

            self.recorder.pre_step_hooks.append(pre)
            self.recorder.post_step_hooks.append(post)

        def _arm_p3(self, p: P3Params):
            st = {"params": p, "trigger": None, "window": 0, "done": False, "effective": None, "stage_steps": 0}
            self._ksp_pert = st

            def pre(rec):
                if st["done"] or st["trigger"] is not None:
                    return
                if self._ksp_current_index != p.place_stage or not self._grasped(p.object_name):
                    return
                st["stage_steps"] += 1
                if st["stage_steps"] > p.delay_steps or self._ksp_phase == "set_down":
                    self._teleport_drop(p, st)
                    st["trigger"] = rec.steps
                    rec.gripper_override = -1.0
                    rec.annotate(perturbation_active=True)

            def post(rec, obs):
                if st["done"] or st["trigger"] is None:
                    return
                st["window"] += 1
                if st["window"] >= p.open_steps:
                    held = self._grasped(p.object_name)
                    obj = native.get_object_pose(self.raw_env, p.object_name)[:3]
                    st["done"], st["effective"] = True, (not held)
                    st["end"] = rec.steps
                    st["post_window_object_pos"] = np.asarray(obj).tolist()
                    rec.gripper_override = None
                    rec.annotate(perturbation_active=False)
                    rec.event("p3_open_end", effective=not held, window_steps=st["window"])
                    raise PerturbationReplan("P3")

            self.recorder.pre_step_hooks.append(pre)
            self.recorder.post_step_hooks.append(post)

        def _body_disc(self, body_id):
            model, data = self.raw_env.sim.model, self.raw_env.sim.data
            center = np.asarray(data.body_xpos[body_id][:2], dtype=float)
            radius = 0.03
            for g in np.flatnonzero(np.asarray(model.geom_bodyid) == body_id):
                radius = max(radius, float(np.linalg.norm(data.geom_xpos[g][:2] - center) + model.geom_rbound[g]))
            return center, radius

        def _object_bodies(self):
            ids = getattr(self.raw_env, "obj_body_id", {})
            return {name: int(b) for name, b in ids.items()}

        def _non_table_contact(self, geom_ids):
            model, data = self.raw_env.sim.model, self.raw_env.sim.data
            for c in data.contact[:data.ncon]:
                g1, g2 = int(c.geom1), int(c.geom2)
                if g1 in geom_ids or g2 in geom_ids:
                    other = g2 if g1 in geom_ids else g1
                    if other in geom_ids:
                        continue
                    name = (model.geom_id2name(other) or "") + " " + (model.body_id2name(int(model.geom_bodyid[other])) or "")
                    if "table" not in name:
                        return name.strip() or str(other)
            return None

        def _teleport_drop(self, p: P3Params, st):
            env = self.raw_env
            bodies = self._object_bodies()
            if p.object_name not in bodies:
                raise EpisodeAbort(f"P3 object {p.object_name} has no body id")
            obj = env.get_object(p.object_name)
            joint = obj.joints[-1]
            qpos0 = np.asarray(env.sim.data.get_joint_qpos(joint), dtype=float).copy()
            obstacles, radii = [], []
            for name, b in bodies.items():
                if name == p.object_name:
                    continue
                c, r = self._body_disc(b)
                obstacles.append(c)
                radii.append(r)
            _, own_r = self._body_disc(bodies[p.object_name])
            own_r = min(own_r, 0.12)
            ee = np.asarray(native.get_robot_poses_at_current_state(env)[:2], dtype=float)
            box = self.ksp_reach_box_xy
            init_xy = np.asarray([v[:2] for v in self._ksp_init_object_xy.values()]) if self._ksp_init_object_xy else None
            if init_xy is not None and len(init_xy):
                obj_box = ((float(init_xy[:, 0].min()) - 0.10, float(init_xy[:, 0].max()) + 0.10),
                           (float(init_xy[:, 1].min()) - 0.10, float(init_xy[:, 1].max()) + 0.10))
                box = obj_box if box is None else intersect_boxes(box, obj_box)
                if box[0][0] >= box[0][1] or box[1][0] >= box[1][1]:
                    box = obj_box
            if box is None:
                raise EpisodeAbort("P3 has no reachable table box")
            z_table = self._ksp_table_z
            min_z = native.get_object_min_z(env, p.object_name)
            z = (z_table - min_z + 0.005) if z_table is not None else qpos0[2]
            quat_wxyz = self._ksp_init_object_quat.get(p.object_name, qpos0[3:7])
            if p.yaw_jitter_deg:
                yaw = np.deg2rad(self._ksp_rng.uniform(-p.yaw_jitter_deg, p.yaw_jitter_deg))
                r = Rotation.from_euler("z", yaw) * Rotation.from_quat(np.roll(quat_wxyz, -1), scalar_first=False)
                quat_wxyz = np.roll(r.as_quat(scalar_first=False), 1)
            geom_ids = {int(model_id) for model_id in [env.sim.model.geom_name2id(g) for g in obj.contact_geoms]}
            tries_total, rejected = 0, []
            for attempt in range(p.max_location_tries):
                xy, tries = sample_free_table_location(self._ksp_rng, box, obstacles, radii, own_r,
                                                       clearance=p.clearance_m, exclude_xy=ee, min_move_m=0.08)
                tries_total += tries
                if xy is None:
                    break
                env.sim.data.set_joint_qpos(joint, np.concatenate([[xy[0], xy[1], z], quat_wxyz]))
                env.sim.data.set_joint_qvel(joint, np.zeros(6))
                env.sim.forward()
                hit = self._non_table_contact(geom_ids)
                if hit is None:
                    st.update(location_xyz=[float(xy[0]), float(xy[1]), float(z)], quat_wxyz=list(map(float, quat_wxyz)),
                              from_qpos=qpos0.tolist(), sample_tries=tries_total, contact_rejections=rejected,
                              box_xy=[list(box[0]), list(box[1])], z_table=z_table)
                    self.recorder.event("p3_teleport", **{k: st[k] for k in ("location_xyz", "sample_tries")})
                    return
                rejected.append(hit)
            env.sim.data.set_joint_qpos(joint, qpos0)
            env.sim.forward()
            raise EpisodeAbort(f"P3: no free reachable table location (tries={tries_total}, rejected={rejected[:5]})")

        # ------------------------------------------------------------------
        # prefix replay (actions_from)
        # ------------------------------------------------------------------
        def _replay_prefix(self, prefix):
            import h5py
            with h5py.File(prefix["path"], "r") as f:
                demo = f["data"][prefix["demo_key"]]
                actions = np.asarray(demo["actions"][()], dtype=float)
                init_state = np.asarray(demo["states"][0], dtype=float)
            if len(init_state) != len(self.raw_env.sim.get_state().flatten()):
                raise EpisodeAbort("Prefix source state width differs from the task environment")
            native.set_sim_state_from_flattened_with_update(self.raw_env, init_state)
            self.recorder.begin()
            self._ksp_episode_start()
            zero = np.array([0, 0, 0, 0, 0, 0, -1.0])
            for _ in range(5):  # same settle as upstream copy_actions_from_hdf5 (dropped by CAP_INDEX)
                self.env.step(zero)
            stages = self.actions_from_steps
            i, step = 0, 0
            self._ksp_current_index = 0
            self.recorder.annotate(stage_index=-2)  # -2 = replayed prefix
            while step < len(actions):
                self.env.step(actions[step])
                current = stages[i]
                if stage_verb(current) == "touch":
                    i += 1
                    self._ksp_current_index = i
                    step += 1
                    continue
                if self.check_predicate_success(self.env, current):
                    extra = None
                    for cfg in self.additional_replay_steps_after_stage:
                        if cfg["stage"] != current:
                            continue
                        if cfg.get("base_split_condition") not in (None, self.base_split_name):
                            continue
                        if cfg.get("task_name") not in (None, self.actions_from):
                            continue
                        extra = cfg["additional_steps"]
                        break
                    if extra is not None:
                        for _ in range(extra):
                            step += 1
                            if step >= len(actions):
                                break
                            self.env.step(actions[step])
                    i += 1
                    self._ksp_current_index = i
                    if i == len(stages):
                        return True
                step += 1
            return False

        # ------------------------------------------------------------------
        # episode
        # ------------------------------------------------------------------
        def _ksp_episode_start(self):
            env = self.raw_env
            self._ksp_table_z, self._ksp_table_z_method = self.estimate_table_top_z()
            self._ksp_init_object_xy, self._ksp_init_object_quat = {}, {}
            for name in getattr(env, "objects_dict", {}):
                try:
                    joint = env.get_object(name).joints[-1]
                    q = np.asarray(env.sim.data.get_joint_qpos(joint), dtype=float)
                    if q.shape == (7,):
                        self._ksp_init_object_xy[name] = q[:3].copy()
                        self._ksp_init_object_quat[name] = q[3:7].copy()
                except Exception:
                    continue

        def _reset(self, seed):
            try:
                self.raw_env.seed(seed)
                seeded = "env.seed"
            except AttributeError:
                np.random.seed(seed % (2 ** 32 - 1))
                seeded = "np.random.seed_fallback"
            for _ in range(10):
                try:
                    self.raw_env.reset()
                    return seeded
                except Exception:
                    continue
            raise EpisodeAbort("Environment reset failed 10 times")

        def _from_stage(self, i, after_replan):
            if after_replan and stage_verb(self.execution_steps[i]) == "grasp":
                return None
            return self.execution_steps[i - 1] if i > 0 else None

        def _fall_check(self):
            for step in self.execution_steps:
                pred = native.stage_to_predicate(step)
                if pred[0] != "place":
                    continue
                placed, location = pred[1], pred[2]
                pb, lb = native.get_base_object_name(placed), native.get_base_object_name(location)
                if lb in self.skip_fall_check_when_placed_on.get(pb, []):
                    continue
                check = location if lb in self.check_place_location_fall_instead_of_placed_object else placed
                try:
                    pose = native.get_object_pose(self.raw_env, check)
                except (KeyError, AttributeError):
                    continue
                z_axis = Rotation.from_quat(pose[3:7], scalar_first=False).as_matrix()[:, 2]
                theta = float(np.arccos(np.clip(z_axis[2], -1.0, 1.0)))
                if theta > self.object_fall_angle_threshold_rad:
                    return f"fallen:{check}:{np.rad2deg(theta):.1f}deg"
            return None

        def _goal_status(self):
            raw = self.raw_env
            out = []
            for predicate in raw.parsed_problem.get("goal_state", []):
                try:
                    out.append([" ".join(predicate), bool(raw._eval_predicate(predicate))])
                except Exception as exc:
                    out.append([" ".join(predicate), f"error:{type(exc).__name__}"])
            return out

        def run_episode(self, spec: EpisodeSpec, *, p1_delay_range=(0.2, 0.5), p3_delay_range=(0.3, 1.0),
                        p3_overrides=None) -> EpisodeResult:
            t0 = time.time()
            random.seed(spec.legacy_seed)
            np.random.seed(spec.legacy_seed)
            self._ksp_rng = np.random.default_rng(spec.rng_seed)
            self._ksp_mode = spec.kind
            self._ksp_detour_log, self._ksp_segment_counter = [], 0
            self._ksp_pending_segment, self._ksp_pert = None, None
            self._ksp_current_index, self._ksp_phase, self._ksp_stage_steps = -1, "init", 0
            self.recorder.pre_step_hooks.clear()
            self.recorder.post_step_hooks.clear()
            self.recorder.recording = False
            self.task_metadata["demo_idx"] = spec.demo_idx
            log = {"kind": spec.kind, "attempt": spec.attempt, "seed": spec.seed, "demo_idx": spec.demo_idx,
                   "prefix": {k: v for k, v in (spec.prefix or {}).items() if k != "path"} or None}
            stages = self.execution_steps
            result = EpisodeResult(False, "unknown", spec, log=log)
            try:
                log["seeding"] = self._reset(spec.seed)
                if self.check_predicate_success(self.raw_env, stages[-1]):
                    result.reason = "final_predicate_already_satisfied"
                    return result
                params = None
                if spec.kind == KIND_EC_P1:
                    eligible = [(i, o) for i, o in eligible_p1_grasps(stages, self.n_prefix)
                                if stages[i] not in self.ksp_missing_grasp_refs]
                    params = sample_p1(self._ksp_rng, eligible, p1_delay_range)
                    self._arm_p1(params)
                elif spec.kind == KIND_EC_P3:
                    eligible = [(i, o) for i, o in eligible_p3_places(stages, self.n_prefix)
                                if stages[i - 1] not in self.ksp_missing_grasp_refs]
                    params = sample_p3(self._ksp_rng, eligible, p3_delay_range, **(p3_overrides or {}))
                    self._arm_p3(params)
                elif spec.kind != KIND_B2:
                    raise ValueError(f"Unknown kind {spec.kind}")
                log["perturbation_params"] = None if params is None else params.to_json()
                prefix_done = self.n_prefix == 0
                if prefix_done:
                    self.recorder.begin()
                    self._ksp_episode_start()
                i = 0 if prefix_done else self.n_prefix
                after_replan, replans = False, 0
                while True:
                    try:
                        if not prefix_done:
                            if not self._replay_prefix(spec.prefix):
                                result.reason = "prefix_replay_incomplete"
                                return result
                            prefix_done = True
                        while i < len(stages):
                            self._ksp_current_index = i
                            ok = self.complete_stage(self._from_stage(i, after_replan), stages[i], demo_idx=spec.demo_idx)
                            if not ok:
                                result.reason = f"stage_failed:{i}:{stages[i]}"
                                return result
                            after_replan = False
                            i += 1
                        break
                    except PerturbationReplan as rp:
                        replans += 1
                        prefix_done = True
                        self.recorder.annotate(stage_index=-1)
                        sat, grasped = self._stage_sat()
                        i = next_unsatisfied_stage(stages, sat, grasped)
                        self.recorder.event("replan", trigger=str(rp), resume_stage=i, sat=sat, grasped=grasped)
                        if replans > 1:
                            result.reason = "multiple_replans"
                            return result
                        if not self._ksp_pert or not self._ksp_pert.get("effective"):
                            result.reason = "perturbation_ineffective"
                            return result
                        if i >= len(stages):
                            result.reason = "perturbation_left_task_complete"
                            return result
                        if i < self.n_prefix and stage_verb(stages[i]) != "grasp":
                            result.reason = f"perturbation_regressed_prefix:{i}"
                            return result
                        after_replan = True
                if spec.kind in (KIND_EC_P1, KIND_EC_P3) and (self._ksp_pert is None or not self._ksp_pert.get("done")):
                    result.reason = "perturbation_not_triggered"
                    return result
                if spec.kind == KIND_B2 and not self._ksp_detour_log:
                    result.reason = "no_detourable_stage"  # would duplicate a natural demo
                    return result
                self.recorder.annotate(stage_index=len(stages))
                zero = np.array([0, 0, 0, 0, 0, 0, -1.0])
                done = False
                for _ in range(10):
                    _, _, done, _ = self.env.step(zero)
                    if done:
                        break
                if not done:
                    result.reason = "settle_not_done"
                    log["goal_status"] = self._goal_status()
                    return result
                for _ in range(20):
                    _, _, done, _ = self.env.step(zero)
                if not done:
                    result.reason = "padding_not_done"
                    log["goal_status"] = self._goal_status()
                    return result
                fallen = self._fall_check()
                if fallen:
                    result.reason = fallen
                    return result
                goals = self._goal_status()
                log["goal_status"] = goals
                if not goals or not all(v is True for _, v in goals) or not self.raw_env._check_success():
                    result.reason = "goal_predicates_not_all_true"
                    return result
                result.arrays = self.recorder.to_arrays()
                result.success, result.reason = True, "success"
                return result
            except DetourFailed as exc:
                result.reason = f"detour_failed:{exc}"
                return result
            except EpisodeAbort as exc:
                result.reason = f"abort:{exc}"
                return result
            except PerturbationReplan:
                result.reason = "perturbation_after_task_stages"  # e.g. fired during the success tail
                return result
            except Exception as exc:  # upstream planner errors fail the attempt, never the worker
                import traceback
                result.reason = f"error:{type(exc).__name__}:{exc}"
                log["traceback"] = traceback.format_exc()
                return result
            finally:
                self.recorder.gripper_override = None
                self.recorder.pre_step_hooks.clear()
                self.recorder.post_step_hooks.clear()
                self.recorder.recording = False
                log["rollout_steps"] = self.recorder.steps
                log["axis_clip_steps"] = self.recorder.axis_clip_steps
                log["events"] = self.recorder.events
                log["seconds"] = time.time() - t0
                log["table_top_z_est"] = getattr(self, "_ksp_table_z", None)
                log["table_top_z_method"] = getattr(self, "_ksp_table_z_method", None)
                log["detours"] = self._ksp_detour_log
                if self._ksp_pert is not None:
                    pert = {k: v for k, v in self._ksp_pert.items() if k != "params"}
                    for key in ("grasp_seen", "trigger", "end"):
                        if pert.get(key) is not None:
                            pert[key + "_raw_index"] = int(pert[key]) - CAP_INDEX
                    log["perturbation"] = pert
                result.log = log
                result.attrs = self._episode_attrs(spec, result)

        def _episode_attrs(self, spec, result):
            log = result.log
            attrs = {"ksp_kind": spec.kind, "ksp_attempt": spec.attempt, "ksp_env_seed": spec.seed,
                     "ksp_demo_idx": spec.demo_idx,
                     "ksp_prefix": json.dumps(log.get("prefix")),
                     "ksp_perturbation_params": json.dumps(log.get("perturbation_params")),
                     "ksp_perturbation": json.dumps(log.get("perturbation"), default=float),
                     "ksp_detours": json.dumps(log.get("detours"), default=float),
                     "ksp_events": json.dumps(log.get("events"), default=float),
                     "ksp_table_top_z_est": json.dumps(log.get("table_top_z_est")),
                     "ksp_controller": json.dumps(self.controller_info),
                     "ksp_execution_steps": json.dumps(list(self.execution_steps)),
                     "ksp_n_prefix": int(self.n_prefix)}
            if self.recorder.model_xml is not None:
                attrs["model_file"] = self.recorder.model_xml
            return attrs

    return KSPDemoGenerator


def generation_envelope_flags(arrays: dict, z_table: Optional[float]) -> dict:
    """Envelope labels computed at generation time (x-range unknown here; see labeling tool)."""
    labels = label_steps(arrays["actions"], arrays["obs/ee_pos"], Envelope(z_table=z_table),
                         ee_ori=arrays["obs/ee_ori"], source="commanded")
    out = {"infeasible_steps": int((~labels["action_feasible"]).sum()), "steps": int(len(labels["action_feasible"])),
           "dpos_violations": int((~labels["dpos_ok"]).sum()), "drot_violations": int((~labels["drot_ok"]).sum()),
           "box_violations": int((~labels["box_ok"]).sum())}
    return out, labels


def segment_statistics(arrays: dict, detours: List[dict], labels: Optional[dict] = None) -> List[dict]:
    """Per detour segment: raw-index span, seconds, commanded vs achieved speed, envelope flags."""
    ee = arrays["obs/ee_pos"]
    act = np.clip(arrays["actions"], -1, 1)
    seg_ids = arrays["ksp/segment_id"]
    dwell = arrays["ksp/dwell"]
    out = []
    for stage in detours or []:
        for seg in stage["segments"]:
            idx = np.flatnonzero((seg_ids == seg["segment_id"]) & ~dwell)
            row = {k: seg.get(k) for k in ("segment_id", "waypoint", "n_waypoints", "nominal_speed_mps",
                                          "action_norm_cap", "dwell_steps", "holding", "z_clipped", "xy_clipped",
                                          "reached")}
            row["stage_index"] = stage["stage_index"]
            if len(idx):
                row.update(start_raw=int(idx[0]), end_raw=int(idx[-1]), steps=int(len(idx)),
                           start_s=float(idx[0] / CONTROL_HZ), end_s=float((idx[-1] + 1) / CONTROL_HZ))
                cmd = np.linalg.norm(act[idx, :3], axis=1) * OSC_POS_SCALE_M * CONTROL_HZ
                prev = np.maximum(idx - 1, 0)
                ach = np.linalg.norm(ee[idx] - ee[prev], axis=1) * CONTROL_HZ
                row.update(commanded_speed_mean=float(cmd.mean()), commanded_speed_max=float(cmd.max()),
                           achieved_speed_mean=float(ach.mean()), achieved_speed_max=float(ach.max()),
                           axis_saturated_steps=int((np.abs(act[idx, :3]) >= 1.0 - 1e-9).any(axis=1).sum()))
                if labels is not None:
                    row.update(envelope_infeasible_steps=int((~labels["action_feasible"][idx]).sum()),
                               envelope_dpos_violations=int((~labels["dpos_ok"][idx]).sum()),
                               envelope_box_violations=int((~labels["box_ok"][idx]).sum()))
            else:
                row.update(start_raw=None, steps=0, note="segment entirely inside dropped first 5 steps or absent")
            out.append(row)
    return out
