"""Pure-numpy sampling of perturbation / detour parameters and seed schedules.

Nothing here touches the simulator; the server planner (planner.py) consumes
these plans. All randomness flows through explicit ``np.random.Generator``s
derived from (global seed, task uid, kind, attempt) so runs are reproducible
and workers never share RNG state.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .constants import CONTROL_HZ, OSC_POS_SCALE_M, ACTION_CLIP


# ----------------------------------------------------------------------------
# seeds
# ----------------------------------------------------------------------------


def derive_seed(*parts) -> int:
    """Stable 63-bit seed from arbitrary JSON-able parts (order matters)."""
    payload = json.dumps([str(p) for p in parts], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") >> 1


def make_rng(*parts) -> np.random.Generator:
    return np.random.default_rng(derive_seed(*parts))


def legacy_seed32(*parts) -> int:
    """Seed for upstream code that uses the global np.random / random modules."""
    return derive_seed("legacy32", *parts) % (2 ** 32 - 1)


def novel_env_seeds(used: Iterable[int], count: int, *, base: int, stride: int = 1) -> List[int]:
    """``count`` env seeds >= base, disjoint from every seed in ``used``.

    Upstream LIBERO-Gen demos use seed == demo_idx (small integers), and the
    canonical files keep that seed attribute; a large base keeps generated
    initial object placements disjoint from every published demo.
    """
    if count < 0 or stride < 1:
        raise ValueError("count must be >= 0 and stride >= 1")
    used = {int(u) for u in used}
    seeds, value = [], int(base)
    while len(seeds) < count:
        if value not in used:
            seeds.append(value)
        value += stride
    return seeds


def choose_prefix_demo_indices(n_base: int, used_base: Iterable[int], count: int,
                               rng: np.random.Generator) -> List[Tuple[int, bool]]:
    """Base teleop demo indices for an ``actions_from`` prefix replay.

    Returns (index, novel) pairs. Unused base indices (not the source of any
    canonical train/val demo of this task) are consumed first in random order;
    if exhausted, indices are reused and flagged ``novel=False``.
    """
    if n_base < 1:
        raise ValueError("n_base must be positive")
    used = {int(u) % n_base for u in used_base}
    fresh = [i for i in range(n_base) if i not in used]
    rng.shuffle(fresh)
    out = [(int(i), True) for i in fresh[:count]]
    while len(out) < count:
        out.append((int(rng.integers(n_base)), False))
    return out


# ----------------------------------------------------------------------------
# EC perturbations
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class P1Params:
    """Grasp slip: force the gripper open ``delay_s`` after it closes on the target."""
    grasp_stage: int            # index into execution_steps of the grasp stage
    object_name: str
    delay_s: float
    delay_steps: int
    min_open_steps: int = 4     # forced-open window lower bound
    max_open_steps: int = 15    # forced-open window upper bound (0.75 s)
    released_margin_steps: int = 2

    def to_json(self):
        return dict(asdict(self), type="P1")


@dataclass(frozen=True)
class P3Params:
    """Transport drop: teleport held object to a free reachable table spot, open."""
    place_stage: int
    object_name: str
    delay_s: float              # time after the place stage starts (while held)
    delay_steps: int
    open_steps: int = 8         # forced-open window after the teleport
    yaw_jitter_deg: float = 0.0
    clearance_m: float = 0.02
    max_location_tries: int = 60

    def to_json(self):
        return dict(asdict(self), type="P3")


def seconds_to_steps(seconds: float, hz: int = CONTROL_HZ) -> int:
    return int(max(1, round(float(seconds) * hz)))


def sample_p1(rng: np.random.Generator, eligible: Sequence[Tuple[int, str]],
              delay_range_s=(0.2, 0.5), hz: int = CONTROL_HZ) -> P1Params:
    if not eligible:
        raise ValueError("No eligible grasp stage for P1")
    lo, hi = delay_range_s
    if not 0 < lo <= hi:
        raise ValueError("Invalid delay range")
    stage, obj = eligible[int(rng.integers(len(eligible)))]
    delay = float(rng.uniform(lo, hi))
    return P1Params(int(stage), str(obj), delay, seconds_to_steps(delay, hz))


def sample_p3(rng: np.random.Generator, eligible: Sequence[Tuple[int, str]],
              delay_range_s=(0.3, 1.0), hz: int = CONTROL_HZ, **overrides) -> P3Params:
    if not eligible:
        raise ValueError("No eligible place stage for P3")
    lo, hi = delay_range_s
    if not 0 < lo <= hi:
        raise ValueError("Invalid delay range")
    stage, obj = eligible[int(rng.integers(len(eligible)))]
    delay = float(rng.uniform(lo, hi))
    return P3Params(int(stage), str(obj), delay, seconds_to_steps(delay, hz), **overrides)


def sample_free_table_location(rng: np.random.Generator, box_xy, obstacles_xy, obstacle_radii,
                               object_radius: float, clearance: float = 0.02,
                               max_tries: int = 200, exclude_xy=None, min_move_m: float = 0.0):
    """Rejection-sample an xy point in an axis-aligned box free of disc obstacles.

    box_xy = ((x_lo, x_hi), (y_lo, y_hi)). Returns (xy, tries) or (None, tries).
    ``exclude_xy``/``min_move_m`` force the new spot away from e.g. the current
    gripper position so a drop is a real displacement.
    """
    (x_lo, x_hi), (y_lo, y_hi) = box_xy
    if not (x_lo < x_hi and y_lo < y_hi):
        return None, 0
    obstacles = np.asarray(obstacles_xy, dtype=float).reshape(-1, 2)
    radii = np.asarray(obstacle_radii, dtype=float).reshape(-1)
    if len(obstacles) != len(radii):
        raise ValueError("obstacles and radii length differ")
    for tries in range(1, max_tries + 1):
        xy = np.array([rng.uniform(x_lo, x_hi), rng.uniform(y_lo, y_hi)])
        if len(obstacles):
            gaps = np.linalg.norm(obstacles - xy, axis=1) - radii - object_radius
            if np.any(gaps < clearance):
                continue
        if exclude_xy is not None and np.linalg.norm(xy - np.asarray(exclude_xy, float)[:2]) < min_move_m:
            continue
        return xy, tries
    return None, max_tries


def intersect_boxes(a, b):
    """Intersection of two ((x_lo,x_hi),(y_lo,y_hi)) boxes (may be empty)."""
    return tuple((max(a[i][0], b[i][0]), min(a[i][1], b[i][1])) for i in range(2))


# ----------------------------------------------------------------------------
# B2 detours
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class DetourConfig:
    n_waypoints: Tuple[int, int] = (1, 3)          # inclusive
    lateral_m: Tuple[float, float] = (-0.25, 0.25)
    lift_m: Tuple[float, float] = (0.0, 0.30)
    rot_deg: float = 30.0                         # |angle| <= rot_deg, uniform random axis
    holding_rot_scale: float = 1.0                # scale of rot_deg while an object is held
    speed_mps: Tuple[float, float] = (0.2, 1.2)   # nominal segment max_pos_speed (see speed_to_action_cap)
    dwell_p: float = 0.3
    dwell_s: Tuple[float, float] = (0.5, 2.0)
    fraction: Tuple[float, float] = (0.15, 0.85)   # waypoint positions along start->target
    segment_max_steps: int = 300

    def validate(self):
        lo, hi = self.n_waypoints
        if not 1 <= lo <= hi <= 5:
            raise ValueError("n_waypoints must satisfy 1 <= lo <= hi <= 5")
        if not 0 <= self.dwell_p <= 1 or not 0 < self.dwell_s[0] <= self.dwell_s[1]:
            raise ValueError("Invalid dwell parameters")
        if not 0 < self.speed_mps[0] <= self.speed_mps[1]:
            raise ValueError("Invalid speed range")
        if not 0 < self.fraction[0] < self.fraction[1] < 1:
            raise ValueError("Invalid fraction range")
        if self.lift_m[0] < 0 or self.lift_m[0] > self.lift_m[1] or self.rot_deg < 0:
            raise ValueError("Invalid lift/rotation")
        return self


@dataclass(frozen=True)
class DetourStagePlan:
    fractions: Tuple[float, ...]
    laterals: Tuple[float, ...]
    lifts: Tuple[float, ...]
    rotvecs: Tuple[Tuple[float, float, float], ...]   # axis * angle (rad), world frame
    speeds: Tuple[float, ...]                         # nominal m/s per segment INTO waypoint k
    dwell_steps: Tuple[int, ...]                      # dwell AT waypoint k (0 = none)

    @property
    def n(self):
        return len(self.fractions)

    def to_json(self):
        return asdict(self)


def random_unit_vector(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=3)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else np.array([1.0, 0.0, 0.0])


def stratified_fractions(rng: np.random.Generator, n: int, lo: float, hi: float) -> np.ndarray:
    """n sorted fractions, one uniform draw per equal-width stratum of [lo, hi]."""
    edges = np.linspace(lo, hi, n + 1)
    return np.array([rng.uniform(edges[k], edges[k + 1]) for k in range(n)])


def sample_detour_stage(rng: np.random.Generator, cfg: DetourConfig = DetourConfig(), *,
                        hz: int = CONTROL_HZ) -> DetourStagePlan:
    cfg.validate()
    n = int(rng.integers(cfg.n_waypoints[0], cfg.n_waypoints[1] + 1))
    fractions = stratified_fractions(rng, n, *cfg.fraction)
    laterals = rng.uniform(*cfg.lateral_m, size=n)
    lifts = rng.uniform(*cfg.lift_m, size=n)
    max_angle = np.deg2rad(cfg.rot_deg)
    rotvecs = [tuple(random_unit_vector(rng) * rng.uniform(-max_angle, max_angle)) for _ in range(n)]
    speeds = rng.uniform(*cfg.speed_mps, size=n)
    dwell = []
    for _ in range(n):
        dwell.append(seconds_to_steps(rng.uniform(*cfg.dwell_s), hz) if rng.random() < cfg.dwell_p else 0)
    return DetourStagePlan(tuple(map(float, fractions)), tuple(map(float, laterals)),
                           tuple(map(float, lifts)), tuple(tuple(map(float, r)) for r in rotvecs),
                           tuple(map(float, speeds)), tuple(map(int, dwell)))


def detour_waypoints(start_xyz, mid_xyz, plan: DetourStagePlan, *, z_max: Optional[float] = None,
                     xy_box=None):
    """Waypoint positions for one move stage.

    ``mid_xyz`` is the upstream auto-computed intermediate pose: its xy is the
    midpoint of stage start and target, its z the upstream transit height
    (max(start_z, target_z) + intermediate_pose_z_offset, + held-object
    adjustment). Hence target_xy = 2 * mid_xy - start_xy. Waypoint k sits at
    fraction u_k along start->target in xy, offset laterally by l_k along the
    horizontal normal, at height mid_z + lift_k.

    Returns (positions (n, 3), info dict with clip flags and the inferred target).
    """
    start = np.asarray(start_xyz, dtype=float)
    mid = np.asarray(mid_xyz, dtype=float)
    target_xy = 2.0 * mid[:2] - start[:2]
    direction = target_xy - start[:2]
    length = float(np.linalg.norm(direction))
    if length < 1e-3:
        normal = np.array([0.0, 1.0])
    else:
        normal = np.array([-direction[1], direction[0]]) / length
    pos = np.zeros((plan.n, 3))
    for k in range(plan.n):
        pos[k, :2] = start[:2] + plan.fractions[k] * direction + plan.laterals[k] * normal
        pos[k, 2] = mid[2] + plan.lifts[k]
    info = {"target_xy": target_xy.tolist(), "path_xy_length": length,
            "z_clipped": [False] * plan.n, "xy_clipped": [False] * plan.n}
    if z_max is not None:
        for k in range(plan.n):
            if pos[k, 2] > z_max:
                pos[k, 2] = z_max
                info["z_clipped"][k] = True
    if xy_box is not None:
        (x_lo, x_hi), (y_lo, y_hi) = xy_box
        for k in range(plan.n):
            clipped = np.array([np.clip(pos[k, 0], x_lo, x_hi), np.clip(pos[k, 1], y_lo, y_hi)])
            if not np.allclose(clipped, pos[k, :2]):
                pos[k, :2] = clipped
                info["xy_clipped"][k] = True
    return pos, info


def speed_to_action_cap(speed_mps: float, *, hz: int = CONTROL_HZ, pos_scale: float = OSC_POS_SCALE_M) -> float:
    """Nominal speed (m/s of set-point lead) -> upstream ``max_pos_speed`` action-norm cap.

    One action unit = pos_scale metres of set-point offset per step, so a cap of
    c units leads the set-point by c * pos_scale * hz m/s. With the robosuite
    defaults (0.05 m, 20 Hz) the conversion is the identity: upstream's
    ``max_pos_speed=0.5`` is 0.5 m/s nominal (2.5 cm per step).
    """
    return float(speed_mps) / (pos_scale * hz)


def axis_clipped_norm(direction, cap: float, clip: float = ACTION_CLIP) -> float:
    """Norm of cap * unit(direction) after the controller's per-axis [-clip, clip] clip."""
    d = np.asarray(direction, dtype=float)
    n = np.linalg.norm(d)
    if n < 1e-12:
        return 0.0
    return float(np.linalg.norm(np.clip(d / n * cap, -clip, clip)))


# ----------------------------------------------------------------------------
# task selection
# ----------------------------------------------------------------------------


def task_sort_key(task_uid: str, salt: str = "ksp-probe-v1") -> str:
    return hashlib.sha256((salt + "\0" + task_uid).encode()).hexdigest()


def select_probe_tasks(items: Sequence[dict], quotas: Sequence[Tuple[str, str, int]]) -> List[dict]:
    """Deterministic stratified probe selection.

    ``items`` have keys suite, view, task_uid; ``quotas`` lists
    (suite, view, count). Within each stratum tasks are ordered by
    SHA256(salt, task_uid) and the first ``count`` taken (no outcome-based choice).
    """
    chosen = []
    for suite, view, count in quotas:
        pool = sorted((it for it in items if it["suite"] == suite and it["view"] == view),
                      key=lambda it: task_sort_key(it["task_uid"]))
        if len(pool) < count:
            raise ValueError(f"Stratum {suite}/{view} has {len(pool)} tasks, need {count}")
        chosen.extend(pool[:count])
    return chosen


DEFAULT_PROBE_QUOTAS = (("combination", "libero_spatial_selected_combinations_inverse_view", 2),
                        ("chain", "libero_goal_chain_secondstep_view", 2),
                        ("chain", "libero_goal_chain_selected_inverse_view", 1))
