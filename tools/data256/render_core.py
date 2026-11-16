"""data256: render one LIBERO-Gen demo from its stored MuJoCo states (no action replay) at any resolution, plus robot
masks (robot_mask.py).

Time mapping (as tools/ksp7/gen_k8_world_sidecar.py / oracle_events.replay_demo_oracle): BPP's create_dataset.py stores
states[t] = the state BEFORE action t and obs[t] = the observation AFTER action t, so observation frame t is rendered
from states[t + 1] ("post_action" mapping, detected per demo from joint_states). The post-action state of the LAST
frame is not stored: by default it is rendered from states[T-1] (pilot: PSNR 35.4 / 32.9 dB vs the stored frame,
against 32.3 / 20.4 dB for set_state(states[T-1]) + one env.step(actions[T-1]), last_frame='step').
"""
from __future__ import annotations

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import os

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (HERE, ROOT / "implementation", ROOT, ROOT / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from robot_mask import RobotMasker  # noqa: E402
from ksp9.eval import HIDE_BODY_PREFIXES, MJ_OBJ_GEOM, hidden_geoms, robot_geom_ids as _ids_by_body  # noqa: E402

CAMS = (("agentview", "agentview"), ("robot0_eye_in_hand", "eye_in_hand"))   # (robosuite camera, hdf5 key stem)


def libero_config(bpp_root: Path, dataset_root: Path) -> None:
    """Private LIBERO config (never the upstream auto-created one), as gen_k8_world_sidecar.py."""
    import tempfile
    import yaml
    tmp = Path(tempfile.mkdtemp(prefix="data256_libero_cfg_"))
    lib = Path(bpp_root) / "deps/LIBERO/libero/libero"
    native = Path(bpp_root) / "behavior_prompting/train_network/env/libero"
    (tmp / "config.yaml").write_text(yaml.safe_dump(dict(
        benchmark_root=str(lib), assets=str(lib / "assets"), bddl_files=str(native / "bddl_files"),
        init_states=str(native / "init_files"), datasets=str(dataset_root))))
    os.environ["LIBERO_CONFIG_PATH"] = str(tmp)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")


def bddl_for(bpp_root: Path, hdf5: Path) -> Path:
    return (Path(bpp_root) / "behavior_prompting/train_network/env/libero/bddl_files" / Path(hdf5).parent.name
            / Path(hdf5).name.replace("_demo.hdf5", ".bddl"))


def hide_geom_ids(sim) -> np.ndarray:
    """v9.2 robot-invisible: geoms of the robot arm, gripper, fingers and mount (live sim)."""
    m = sim.model
    return _ids_by_body([m.body_id2name(int(m.geom_bodyid[g])) or "" for g in range(m.ngeom)], HIDE_BODY_PREFIXES)


def post_action_mapping(states: np.ndarray, joints) -> bool:
    return bool(joints is not None and len(states) == len(joints) and len(states) > 2
                and np.max(np.abs(joints[:-1] - states[1:, 1:8])) < 1e-6)


class DemoRenderer:
    """One env per task file (bddl); load(xml) per demo; render(states, actions) -> per-frame images + masks."""

    def __init__(self, bpp_root, bddl, size: int, asset_markers=(), mask_method: str = "geom_body"):
        from tools.audits.libero_alignment_probe import load_environment_dependencies
        self.bpp_root, self.size, self.markers = Path(bpp_root), int(size), list(asset_markers)
        wrapper, self.process_xml = load_environment_dependencies(self.bpp_root)
        self.env = wrapper(bddl_file_name=str(bddl), use_camera_obs=True, has_renderer=False,
                           has_offscreen_renderer=True, camera_names=[c for c, _ in CAMS],
                           camera_heights=self.size, camera_widths=self.size, control_delta=True, control_freq=20,
                           ignore_done=True, initialization_noise=None)
        self.masker = None
        self.mask_method = mask_method

    def load(self, xml, seed: int = 0):
        from tools.audits.libero_alignment_probe import relocate_libero_assets, DEFAULT_LIBERO_ASSET_MARKER
        if isinstance(xml, bytes):
            xml = xml.decode("utf8")
        xml, _ = relocate_libero_assets(self.process_xml(xml, {}),
                                        self.bpp_root / "deps/LIBERO/libero/libero/assets",
                                        [DEFAULT_LIBERO_ASSET_MARKER] + self.markers)
        env = self.env
        env.seed(seed)
        env.env.reset()
        env.reset_from_xml_string(xml)
        env.sim.reset()
        if self.masker is None:
            self.masker = RobotMasker(env.env, self.mask_method)
        else:
            self.masker.refresh()

    def _capture(self, obs, all_masks: bool):
        out = {}
        for cam, stem in CAMS:
            out[f"{stem}_rgb"] = np.asarray(obs[f"{cam}_image"], np.uint8)
            m = self.masker.masks_from_seg(self.masker.segment(cam, self.size))
            if all_masks:
                for k, v in m.items():
                    out[f"{stem}_mask_{k}"] = v
            out[f"{stem}_robot_mask"] = m[self.mask_method]
        return out

    def render_demo(self, states, actions, joints, all_masks: bool = False, last_frame: str = "state"):
        """Returns (frames: dict key -> (T, ...) array, info)."""
        T = len(actions)
        post = post_action_mapping(states, joints)
        frames = []
        for t in range(T):
            s = t + 1 if post else t
            if s < len(states):
                obs = self.env.regenerate_obs_from_state(states[s])
            elif last_frame == "step":             # last frame, post-action state not stored: one physics step
                self.env.regenerate_obs_from_state(states[t])
                obs, _, _, _ = self.env.env.step(actions[t])
            else:                                  # nearest stored state (pilot: closer to the stored frame)
                obs = self.env.regenerate_obs_from_state(states[len(states) - 1])
            frames.append(self._capture(obs, all_masks))
        out = {k: np.stack([f[k] for f in frames]) for k in frames[0]}
        return out, dict(T=T, post_action_state_mapping=post, last_frame=last_frame if post else "stored")

    def render_world(self, states, actions, joints, camera: str = "agentview", check_every: int = 25):
        """v9.2 robot-invisible world view: every robot geom hidden (ksp9.eval.hidden_geoms), `camera` only, the same
        state mapping as render_demo (frame t <- states[t+1], last frame <- states[T-1]) and the same image convention
        as the stored rgb (robosuite IMAGE_CONVENTION). Returns ((T, size, size, 3) uint8, info) with a leak check:
        robot pixels in the segmentation render of the hidden scene every `check_every` frames (must be 0)."""
        sim = self.env.env.sim
        conv = self.masker.conv
        ids = hide_geom_ids(sim)
        T = len(actions)
        post = post_action_mapping(states, joints)
        out = np.zeros((T, self.size, self.size, 3), np.uint8)
        leak = []
        with hidden_geoms(sim.model, ids):
            for t in range(T):
                s = min(t + 1 if post else t, len(states) - 1)
                sim.set_state_from_flattened(states[s])
                sim.forward()
                out[t] = np.asarray(sim.render(camera_name=camera, width=self.size, height=self.size))[::conv]
                if t % check_every == 0 or t == T - 1:
                    seg = np.asarray(sim.render(camera_name=camera, width=self.size, height=self.size,
                                                segmentation=True))
                    gid = np.where(seg[..., 0] == MJ_OBJ_GEOM, seg[..., 1], -1)
                    leak.append(int(np.isin(gid, ids).sum()))
        return out, dict(T=T, post_action_state_mapping=post, hidden_geoms=int(len(ids)),
                         leak_px_max=int(max(leak) if leak else 0))

    def close(self):
        self.env.close()
