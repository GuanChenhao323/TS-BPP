"""data256: robot segmentation masks for LIBERO / robosuite scenes (shared by the offline renderer and the online env).

Two ways to decide which rendered pixels belong to the robot (all arm links + gripper + fingers; the mount / pedestal
is NOT included):
  * 'geom_body'   : MuJoCo segmentation render (objtype, objid); a pixel is robot iff objtype == mjOBJ_GEOM and the
                    geom's body is in the robot0_* / gripper0_* body trees of the LIVE sim (robust to whatever XML
                    the sim was rebuilt from).
  * 'rs_instance' : robosuite's own instance grouping (model.geom_ids_to_instances) of the same render, robot iff the
                    instance is the robot arm or its gripper (as robosuite camera_segmentations='instance' does; it
                    reads objid without checking objtype).
Masks are uint8 0/1, H x W, in the SAME image convention as robosuite camera observations (macros.IMAGE_CONVENTION),
i.e. pixel-aligned with obs['<camera>_image'] and with the stored LIBERO-Gen rgb arrays. No dilation.
"""
from __future__ import annotations

import numpy as np

ROBOT_BODY_PREFIXES = ("robot0_", "gripper0_")
MASK_METHODS = ("geom_body", "rs_instance")


def _convention() -> int:
    import robosuite.macros as macros
    from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING
    return IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]


def robot_geom_ids(sim) -> np.ndarray:
    """Geom ids whose body is in the robot arm / gripper trees (live sim)."""
    m = sim.model
    out = []
    for g in range(m.ngeom):
        name = m.body_id2name(int(m.geom_bodyid[g])) or ""
        if name.startswith(ROBOT_BODY_PREFIXES):
            out.append(g)
    return np.asarray(out, np.int64)


def robot_instance_geom_ids(inner_env) -> np.ndarray:
    """Geom ids robosuite groups into the robot arm or gripper instances (robosuite 'instance' segmentation)."""
    model = inner_env.model
    names = set()
    for r in inner_env.robots:
        names.add(r.robot_model.name)
        grip = getattr(r, "gripper", None)
        for g in (grip.values() if isinstance(grip, dict) else [grip]):
            if g is not None:
                names.add(g.name)
    return np.asarray(sorted(g for g, inst in model.geom_ids_to_instances.items() if inst in names), np.int64)


class RobotMasker:
    """Per-scene helper: call refresh() after the sim is (re)built, then masks(cam, size)."""

    def __init__(self, inner_env, method: str = "geom_body"):
        if method not in MASK_METHODS:
            raise ValueError(f"mask method {method!r} not in {MASK_METHODS}")
        self.inner, self.method = inner_env, method
        self.conv = _convention()
        self.refresh()

    def refresh(self):
        sim = self.inner.sim
        self.geom_ids = robot_geom_ids(sim)
        try:
            self.inst_ids = robot_instance_geom_ids(self.inner)
        except Exception:          # robosuite without instance maps: geom_body only
            self.inst_ids = None

    def segment(self, cam: str, size: int) -> np.ndarray:
        """Raw (objtype, objid) segmentation, (size, size, 2) int32, in the observation image convention."""
        seg = self.inner.sim.render(camera_name=cam, width=size, height=size, depth=False, segmentation=True)
        return np.asarray(seg)[::self.conv]

    def masks_from_seg(self, seg: np.ndarray) -> dict:
        import mujoco
        out = dict(geom_body=((seg[..., 0] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[..., 1], self.geom_ids)))
        if self.inst_ids is not None:
            out["rs_instance"] = np.isin(seg[..., 1], self.inst_ids)
        return {k: v.astype(np.uint8) for k, v in out.items()}

    def mask(self, cam: str, size: int) -> np.ndarray:
        return self.masks_from_seg(self.segment(cam, size))[self.method]
