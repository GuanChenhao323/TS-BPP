"""data256: optional per-step robot masks for BPP's LIBERO env (behavior_prompting/train_network/env/libero/env_wrapper.py).

The upstream BPP file is not modified (it lives in $BPP_ROOT and is imported by running training / eval code); this
module wraps a ControlEnvForRunner instance instead. With the switch on, every reset()/step() observation also
carries
    obs['agentview_robot_mask'], obs['eye_in_hand_robot_mask']   uint8 0/1, end_size x end_size
computed with the same method as the offline data (robot_mask.py, 'geom_body') from the same render, in the SAME
orientation as the wrapper's returned images (the wrapper flips robosuite's raw images upright; the stored HDF5 rgb and
masks keep the raw robosuite convention, so offline_mask == online_mask[::-1]). If the wrapper renders larger than
it returns (render_size > camera_heights) the mask is resized with nearest neighbour, like the images' size.

Kinematics: after env.step (mj_step) MuJoCo's body poses are those of the last physics sub-step's start, i.e. the
returned images lag the stored qpos by one sub-step (2 ms). By default the masks are rendered from the same sim data
as the returned images (pixel-aligned with them). forward_before_mask=True runs mj_forward first: the masks are then
pixel-identical to the offline data path (set_state + forward) at the same state (verify_online_mask.py: 135/135
frames per camera) but may differ from the returned image by a few edge pixels (dilation at training covers it).

usage:
    from robot_mask_env import RobotMaskEnv
    env = RobotMaskEnv(ControlEnvForRunner(bddl_file_name=..., camera_heights=256, camera_widths=256, ...),
                       robot_masks=True)
"""
from __future__ import annotations

import numpy as np

from robot_mask import RobotMasker

CAMS = (("agentview", "agentview"), ("robot0_eye_in_hand", "eye_in_hand"))


class RobotMaskEnv:
    def __init__(self, env, robot_masks: bool = True, method: str = "geom_body", forward_before_mask: bool = False):
        self.env = env
        self.robot_masks = bool(robot_masks)
        self.method = method
        self.forward_before_mask = bool(forward_before_mask)
        self._masker = RobotMasker(env.env, method) if self.robot_masks else None

    def __getattr__(self, name):          # everything else behaves exactly like the wrapped env
        return getattr(self.env, name)

    @property
    def render_size(self) -> int:
        h = self.env.env.camera_heights
        return int(h[0] if isinstance(h, (list, tuple)) else h)

    def robot_mask_obs(self) -> dict:
        """Masks of the CURRENT sim state, oriented like the wrapper's returned images."""
        import cv2
        out = {}
        for cam, stem in CAMS:
            m = self._masker.mask(cam, self.render_size)[::-1]
            if m.shape[0] != self.env.end_size:
                m = cv2.resize(m, (self.env.end_size, self.env.end_size), interpolation=cv2.INTER_NEAREST)
            out[f"{stem}_robot_mask"] = np.ascontiguousarray(m, np.uint8)
        return out

    def _add(self, obs):
        if self.robot_masks:
            if self.forward_before_mask:
                self.env.sim.forward()
            obs.update(self.robot_mask_obs())
        return obs

    def reset(self):
        obs = self.env.reset()
        if self.robot_masks:
            self._masker.refresh()
        return self._add(obs)

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return self._add(obs), reward, done, info

    def reset_from_xml_string(self, xml_string):
        self.env.reset_from_xml_string(xml_string)
        if self.robot_masks:
            self._masker.refresh()
