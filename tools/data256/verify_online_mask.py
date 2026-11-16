#!/usr/bin/env python3
"""data256: online (per env.step) robot masks == offline (set_state) masks, pixel by pixel, on one demo.

Online: BPP ControlEnvForRunner at 256 wrapped by RobotMaskEnv(robot_masks=True); the demo's model XML and states[0]
are loaded and its stored actions are replayed step by step (obs after action t = frame t). Offline: the demo's
obs/*_robot_mask in the canonical_256 file (or rendered on the fly with render_core if that file does not exist yet).
Two checks per camera:
  same_state: after every online step, the offline path (render_core set_state + robot_mask) is run at EXACTLY the
              online sim state -> masks (and rgb) must be pixel-identical (this is the method-equivalence test);
  vs_stored : online masks against the stored offline masks of the demo; these differ wherever action replay does
              not reproduce the stored states (replay_state_err_*), which is why the offline data is rendered from
              the stored states and never from replayed actions.
usage: verify_online_mask.py --bpp-root BPP --hdf5 CANONICAL_FILE --demo demo_0 [--offline FILE_256] --out OUT.json
"""
from __future__ import annotations

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import argparse
import json

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bpp-root", type=Path, required=True)
    ap.add_argument("--hdf5", type=Path, required=True)
    ap.add_argument("--demo", default="demo_0")
    ap.add_argument("--offline", type=Path, default=None)
    ap.add_argument("--asset-marker", action="append", default=[])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    import h5py
    import render_core as rc
    from robot_mask_env import RobotMaskEnv, CAMS
    from tools.audits.libero_alignment_probe import load_environment_dependencies, relocate_libero_assets, DEFAULT_LIBERO_ASSET_MARKER
    from pilot import psnr

    rc.libero_config(args.bpp_root, args.hdf5.parent.parent)
    with h5py.File(args.hdf5, "r") as f:
        g = f[f"data/{args.demo}"]
        states, actions = np.asarray(g["states"]), np.asarray(g["actions"])
        joints = np.asarray(g["obs/joint_states"])
        xml, seed = g.attrs["model_file"], int(g.attrs["seed"]) if "seed" in g.attrs else 0
    offline, source = {}, None
    if args.offline is not None and args.offline.exists():
        with h5py.File(args.offline, "r") as f:
            go = f[f"data/{args.demo}/obs"]
            for _, s in CAMS:
                offline[f"{s}_robot_mask"] = np.asarray(go[f"{s}_robot_mask"])
                offline[f"{s}_rgb"] = np.asarray(go[f"{s}_rgb_256"])
        source = str(args.offline)
    else:
        r = rc.DemoRenderer(args.bpp_root, rc.bddl_for(args.bpp_root, args.hdf5), 256, args.asset_marker)
        r.load(xml, seed)
        fr, _ = r.render_demo(states, actions, joints)
        r.close()
        for _, s in CAMS:
            offline[f"{s}_robot_mask"], offline[f"{s}_rgb"] = fr[f"{s}_robot_mask"], fr[f"{s}_rgb"]
        source = "render_core (on the fly)"

    wrapper, process_xml = load_environment_dependencies(args.bpp_root)
    base = wrapper(bddl_file_name=str(rc.bddl_for(args.bpp_root, args.hdf5)), use_camera_obs=True, has_renderer=False,
                   has_offscreen_renderer=True, camera_names=[c for c, _ in CAMS], camera_heights=256,
                   camera_widths=256, control_delta=True, control_freq=20, ignore_done=True, initialization_noise=None)
    env = RobotMaskEnv(base, robot_masks=True)
    if isinstance(xml, bytes):
        xml = xml.decode("utf8")
    xml, _ = relocate_libero_assets(process_xml(xml, {}), args.bpp_root / "deps/LIBERO/libero/libero/assets",
                                    [DEFAULT_LIBERO_ASSET_MARKER] + args.asset_marker)
    env.seed(seed)
    env.env.env.reset()
    env.reset_from_xml_string(xml)
    env.sim.reset()
    env.set_state(states[0])
    env.sim.forward()
    # same-state check: the offline renderer (render_core, set_state) at EXACTLY the online sim state of every step
    same = rc.DemoRenderer(args.bpp_root, rc.bddl_for(args.bpp_root, args.hdf5), 256, args.asset_marker)
    same.load(xml, seed)
    T = len(actions)
    res = dict(hdf5=str(args.hdf5), demo=args.demo, T=T, offline_source=source, cams={})
    eq = {s: 0 for _, s in CAMS}
    bad = {s: [] for _, s in CAMS}
    eq_same = {s: 0 for _, s in CAMS}
    bad_same = {s: [] for _, s in CAMS}
    rgb_same = {s: 0 for _, s in CAMS}
    eq_fwd = {s: 0 for _, s in CAMS}
    ps = {s: [] for _, s in CAMS}
    serr = []
    for t in range(T):
        obs, _, _, _ = env.step(actions[t])
        s_on = env.get_sim_state()
        if t + 1 < len(states):
            serr.append(float(np.max(np.abs(s_on - states[t + 1]))))
        obs_same = same.env.regenerate_obs_from_state(s_on)
        m_same_all = {cam: same.masker.mask(cam, 256) for cam, _ in CAMS}
        # after mj_step the sim's kinematics (xpos/xquat) are those of the last physics sub-step's START, so the
        # online render lags the stored qpos by one sub-step; mj_forward makes them consistent (what set_state does)
        env.sim.forward()
        fwd = env.robot_mask_obs()
        for cam, s in CAMS:
            m_fwd = fwd[f"{s}_robot_mask"][::-1]
            eq_fwd[s] += int(np.array_equal(m_fwd, m_same_all[cam]))
        for cam, s in CAMS:
            on = obs[f"{s}_robot_mask"][::-1]                    # back to the stored (raw robosuite) orientation
            m_same = m_same_all[cam]
            if np.array_equal(on, m_same):
                eq_same[s] += 1
            else:
                bad_same[s].append((t, int(np.sum(on != m_same))))
            img_key = "agentview_image" if s == "agentview" else "robot0_eye_in_hand_image"
            rgb_same[s] += int(np.array_equal(obs[img_key][::-1], np.asarray(obs_same[f"{cam}_image"])))
            off = offline[f"{s}_robot_mask"][t]
            if np.array_equal(on, off):
                eq[s] += 1
            else:
                bad[s].append((t, int(np.sum(on != off))))
            ps[s].append(psnr(obs[img_key][::-1], offline[f"{s}_rgb"][t]))
    env.close()
    same.close()
    for _, s in CAMS:
        p = np.asarray(ps[s])
        res["cams"][s] = dict(
            same_state=dict(identical_mask_frames=eq_same[s], frames=T, mismatch_examples=bad_same[s][:10],
                            identical_rgb_frames=rgb_same[s],
                            identical_mask_frames_after_online_mj_forward=eq_fwd[s]),
            vs_stored_offline_after_action_replay=dict(
                identical_mask_frames=eq[s], mismatched_frames=len(bad[s]), mismatch_examples=bad[s][:5],
                mean_mismatched_pixels=float(np.mean([b for _, b in bad[s]])) if bad[s] else 0.0,
                rgb_psnr_min=float(p[np.isfinite(p)].min()) if np.isfinite(p).any() else None,
                rgb_psnr_median=float(np.median(p[np.isfinite(p)])) if np.isfinite(p).any() else None))
    res["replay_state_err_max"] = max(serr) if serr else None
    res["replay_state_err_first5"] = serr[:5]
    res["replay_state_err_frames_nonzero"] = int(np.sum(np.asarray(serr) > 0))
    args.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
