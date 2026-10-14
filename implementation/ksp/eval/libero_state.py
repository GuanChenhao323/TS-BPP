"""Duck-typed LIBERO simulator-state access (no LIBERO import at module import time).

`inner` is always the LIBERO problem env (``ControlEnvForRunner.env``, a BDDLBaseDomain subclass) exposing:
``sim``, ``robots``, ``objects_dict``, ``fixtures_dict``, ``object_sites_dict``, ``object_states_dict``,
``obj_body_id``, ``get_object``, ``check_contact``, ``_check_grasp``, ``_eval_predicate``,
``parsed_problem``. These names are taken from upstream LIBERO (Lifelong-Robot-Learning/LIBERO,
libero/libero/envs/bddl_base_domain.py, object_states/base_object_states.py) and BPP's
generate_demonstrations.py; the BPP fork in deps/LIBERO must be checked on the server (README).

Stage strings come from BPP task_metadata.yaml ``execution_steps`` (e.g. "Grasp cream_cheese_1",
"Place cream_cheese_1 flat_stove_1_cook_region", "Open wooden_cabinet_1_middle_region", "Touch plate_1").
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

MJ_JNT_FREE = 0


# ----------------------------------------------------------------------------
# task metadata (pure)
# ----------------------------------------------------------------------------


def parse_stage(stage: str) -> Tuple[str, Tuple[str, ...]]:
    parts = stage.split()
    return parts[0].lower(), tuple(p.lower() for p in parts[1:])


def load_execution_steps(bddl_path) -> Optional[List[str]]:
    """execution_steps from <bddl dir>/task_metadata.yaml (BPP LIBERO-Gen views); None if unavailable."""
    path = Path(bddl_path)
    meta = path.parent / "task_metadata.yaml"
    if not meta.is_file():
        return None
    import yaml
    data = yaml.safe_load(meta.read_text())
    task = (data or {}).get("tasks", {}).get(path.stem)
    if not task or "execution_steps" not in task:
        return None
    return [str(s) for s in task["execution_steps"]]


def stage_objects(stages: Sequence[str]) -> List[str]:
    """Manipulated objects (first argument of grasp/touch/place stages), in order, unique."""
    out: List[str] = []
    for s in stages:
        verb, args = parse_stage(s)
        if verb in ("grasp", "touch", "place") and args and args[0] not in out:
            out.append(args[0])
    return out


def place_targets(stages: Sequence[str]) -> List[str]:
    out: List[str] = []
    for s in stages:
        verb, args = parse_stage(s)
        if verb == "place" and len(args) >= 2 and args[1] not in out:
            out.append(args[1])
    return out


def flatten_goal(goal) -> List[Tuple[str, ...]]:
    """Positive conjunctive goal -> atoms. parsed_problem['goal_state'] is a list of atoms (lists of str),
    possibly nested under 'and'."""
    if isinstance(goal, (list, tuple)) and goal and isinstance(goal[0], str):
        if goal[0].lower() == "and":
            return [a for child in goal[1:] for a in flatten_goal(child)]
        return [tuple(str(x).lower() for x in goal)]
    out: List[Tuple[str, ...]] = []
    for child in goal or []:
        out.extend(flatten_goal(child))
    return out


def goal_atoms(inner) -> List[Tuple[str, ...]]:
    return flatten_goal(inner.parsed_problem["goal_state"])


def goal_atoms_from_bddl(bddl_path) -> List[Tuple[str, ...]]:
    """Server: parse a BDDL file's goal with LIBERO's parser (used for wrong-task prompt success)."""
    import libero.libero.envs.bddl_utils as BDDLUtils
    return flatten_goal(BDDLUtils.robosuite_parse_problem(str(bddl_path))["goal_state"])


# ----------------------------------------------------------------------------
# predicates
# ----------------------------------------------------------------------------


def _err(errors: Optional[Dict[str, str]], key: str, exc: Exception) -> None:
    if errors is not None and key not in errors:
        errors[key] = f"{type(exc).__name__}: {exc}"


def safe_eval_predicate(inner, atom: Sequence[str], errors: Optional[Dict[str, str]] = None) -> bool:
    try:
        return bool(inner._eval_predicate([str(a).lower() for a in atom]))
    except Exception as exc:  # unknown objects (wrong-task goals) or unsupported predicates
        _err(errors, " ".join(atom), exc)
        return False


def is_grasped(inner, obj_name: str, errors: Optional[Dict[str, str]] = None) -> bool:
    try:
        return bool(inner._check_grasp(inner.robots[0].gripper, inner.get_object(obj_name)))
    except Exception as exc:
        _err(errors, "grasp " + obj_name, exc)
        return False


def gripper_contact(inner, obj_name: str, errors: Optional[Dict[str, str]] = None) -> bool:
    try:
        return bool(inner.check_contact(inner.robots[0].gripper, inner.get_object(obj_name)))
    except Exception as exc:
        _err(errors, "contact " + obj_name, exc)
        return False


def eval_stage(inner, verb: str, args: Sequence[str], errors: Optional[Dict[str, str]] = None) -> bool:
    """Mirror of BPP TaskDemonstrationGenerator.check_predicate_success without the per-object
    single-contact grasp configuration: grasp -> _check_grasp; place -> On or In; touch -> gripper contact;
    others (open, close, turnon, turnoff, ...) -> _eval_predicate."""
    verb = verb.lower()
    if verb == "grasp":
        return is_grasped(inner, args[0], errors)
    if verb == "touch":
        return gripper_contact(inner, args[0], errors)
    if verb == "place":
        on = safe_eval_predicate(inner, ("on",) + tuple(args[:2]), None)
        if on:
            return True
        try:
            return bool(inner._eval_predicate(["in"] + [a.lower() for a in args[:2]]))
        except Exception:
            return False
    return safe_eval_predicate(inner, (verb,) + tuple(args), errors)


# ----------------------------------------------------------------------------
# poses
# ----------------------------------------------------------------------------


def entity_position(inner, name: str) -> np.ndarray:
    if name in getattr(inner, "object_sites_dict", {}):
        return np.asarray(inner.sim.data.get_site_xpos(name), dtype=np.float64).copy()
    return np.asarray(inner.sim.data.body_xpos[inner.obj_body_id[name]], dtype=np.float64).copy()


def object_pose(inner, name: str) -> Tuple[np.ndarray, np.ndarray]:
    """(pos (3,), quat wxyz (4,)) of an object/fixture root body."""
    bid = inner.obj_body_id[name]
    return (np.asarray(inner.sim.data.body_xpos[bid], dtype=np.float64).copy(),
            np.asarray(inner.sim.data.body_xquat[bid], dtype=np.float64).copy())


def movable_objects(inner) -> List[str]:
    return list(inner.objects_dict.keys())


def free_joint(inner, name: str) -> Optional[str]:
    obj = inner.get_object(name)
    model = inner.sim.model
    for joint in getattr(obj, "joints", []) or []:
        try:
            if int(model.jnt_type[model.joint_name2id(joint)]) == MJ_JNT_FREE:
                return joint
        except Exception:
            continue
    return None


def set_object_pose(inner, name: str, pos: np.ndarray, quat_wxyz: np.ndarray) -> None:
    joint = free_joint(inner, name)
    if joint is None:
        raise ValueError(f"{name} has no free joint")
    inner.sim.data.set_joint_qpos(joint, np.concatenate([np.asarray(pos, float), np.asarray(quat_wxyz, float)]))
    inner.sim.data.set_joint_qvel(joint, np.zeros(6))
    inner.sim.forward()


def articulated_sites(inner) -> List[Tuple[str, List[str]]]:
    """(site_name, joint names) for sites of articulated fixtures (drawers, doors, knobs)."""
    out = []
    for name, site in getattr(inner, "object_sites_dict", {}).items():
        joints = getattr(site, "joints", None)
        if joints:
            out.append((name, list(joints)))
    return out


def joint_values(inner, joints: Sequence[str]) -> np.ndarray:
    model, data = inner.sim.model, inner.sim.data
    return np.asarray([float(data.qpos[model.get_joint_qpos_addr(j)]) for j in joints], dtype=np.float64)


def articulation_close_value(inner, site_name: str) -> float:
    parent = inner.object_states_dict[site_name].parent_name
    ranges = inner.get_object(parent).object_properties["articulation"]["default_close_ranges"]
    return float(np.mean(ranges))


def set_articulation(inner, site_name: str, qpos: float) -> None:
    site = inner.object_sites_dict[site_name]
    for joint in site.joints:
        inner.sim.data.set_joint_qpos(joint, float(qpos))
        inner.sim.data.set_joint_qvel(joint, 0.0)
    inner.sim.forward()


def turnoff_value(inner, name: str) -> float:
    ranges = inner.get_object(name).object_properties["articulation"]["default_turnoff_ranges"]
    return float(np.mean(ranges))


def set_object_joints(inner, name: str, qpos: float) -> None:
    """Set every (hinge) joint of an articulated object/fixture, e.g. a stove knob (ObjectState.set_joint)."""
    inner.object_states_dict[name].set_joint(float(qpos))
    for joint in inner.get_object(name).joints:
        try:
            inner.sim.data.set_joint_qvel(joint, 0.0)
        except Exception:
            pass
    inner.sim.forward()
    inner._post_process()


def object_collisions(inner, name: str, ignore_substrings: Sequence[str] = ("table", "floor")) -> List[str]:
    """Bodies (other than the object itself, the table and the floor) in contact with the object."""
    obj = inner.get_object(name)
    model, data = inner.sim.model, inner.sim.data
    own = set()
    for g in getattr(obj, "contact_geoms", []) or []:
        try:
            own.add(model.geom_name2id(g))
        except Exception:
            pass
    root = getattr(obj, "root_body", None)
    hits = []
    for c in data.contact[: data.ncon]:
        g1, g2 = int(c.geom1), int(c.geom2)
        if (g1 in own) == (g2 in own):
            continue
        other = g2 if g1 in own else g1
        body = model.body_id2name(int(model.geom_bodyid[other])) or ""
        if body == root or body.startswith(name) or any(s in body for s in ignore_substrings):
            continue
        hits.append(body)
    return sorted(set(hits))


def robot_object_contact(inner, name: str) -> bool:
    try:
        return bool(inner.check_contact(inner.robots[0].robot_model, inner.get_object(name)))
    except Exception:
        return False


# ----------------------------------------------------------------------------
# per-step probe
# ----------------------------------------------------------------------------


class ProbeSpec:
    """Names resolved once per trial; probe() then returns fixed-shape arrays per step."""

    def __init__(self, inner, stages: Sequence[str], alt_goal_atoms: Optional[Sequence[Sequence[str]]] = None):
        self.stages = list(stages)
        self.parsed = [parse_stage(s) for s in self.stages]
        self.goal_atoms = goal_atoms(inner)
        self.alt_goal_atoms = [tuple(a) for a in (alt_goal_atoms or [])]
        self.objects = movable_objects(inner)
        self.place_targets = place_targets(self.stages)
        self.sites = articulated_sites(inner)
        self.joints = [j for _, js in self.sites for j in js]
        self.errors: Dict[str, str] = {}

    def _safe_position(self, inner, name: str) -> np.ndarray:
        try:
            return entity_position(inner, name)
        except Exception as exc:  # unknown region names must not abort a rollout
            _err(self.errors, "position " + name, exc)
            return np.full(3, np.nan)

    def describe(self) -> dict:
        return dict(stages=self.stages, goal_atoms=[list(a) for a in self.goal_atoms],
                    alt_goal_atoms=[list(a) for a in self.alt_goal_atoms], object_names=self.objects,
                    place_target_names=self.place_targets, articulated_sites=[s for s, _ in self.sites],
                    joint_names=self.joints)

    def probe(self, inner, obs: Optional[dict] = None) -> Dict[str, np.ndarray]:
        row: Dict[str, np.ndarray] = {}
        if obs is not None and "robot0_eef_pos" in obs:
            row["eef_pos"] = np.asarray(obs["robot0_eef_pos"], np.float64).copy()
            row["eef_quat"] = np.asarray(obs["robot0_eef_quat"], np.float64).copy()
            row["gripper_qpos"] = np.asarray(obs["robot0_gripper_qpos"], np.float64).copy()
        else:
            o = inner._get_observations()
            row["eef_pos"] = np.asarray(o["robot0_eef_pos"], np.float64).copy()
            row["eef_quat"] = np.asarray(o["robot0_eef_quat"], np.float64).copy()
            row["gripper_qpos"] = np.asarray(o["robot0_gripper_qpos"], np.float64).copy()
        poses = [object_pose(inner, n) for n in self.objects]
        row["obj_pos"] = np.asarray([p for p, _ in poses]).reshape(len(self.objects), 3)
        row["obj_quat"] = np.asarray([q for _, q in poses]).reshape(len(self.objects), 4)
        row["grasped"] = np.asarray([is_grasped(inner, n, self.errors) for n in self.objects], bool)
        row["contact"] = np.asarray([gripper_contact(inner, n, self.errors) for n in self.objects], bool)
        row["stage_values"] = np.asarray([eval_stage(inner, v, a, self.errors) for v, a in self.parsed], bool)
        row["goal_values"] = np.asarray([safe_eval_predicate(inner, a, self.errors) for a in self.goal_atoms], bool)
        row["alt_goal_values"] = np.asarray([safe_eval_predicate(inner, a, self.errors) for a in self.alt_goal_atoms], bool)
        row["target_pos"] = np.asarray([self._safe_position(inner, n) for n in self.place_targets]).reshape(-1, 3)
        row["joint_values"] = joint_values(inner, self.joints) if self.joints else np.zeros(0)
        row["sim_time"] = np.float64(inner.sim.data.time)
        return row
