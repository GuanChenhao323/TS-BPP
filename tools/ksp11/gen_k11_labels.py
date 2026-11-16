#!/usr/bin/env python3
"""KSP v11.1 correspondence labels (runbook Phase 1e, Fable 2026-10-19 10:05 PDT item 2). TRAINING LABELS ONLY (never a
policy input). Replays the stored MuJoCo states of every demo (as tools/ksp7/gen_k8_world_sidecar.py, same time mapping) and
records per stored observation frame t: the 3D position of every movable object, the end-effector position, and their
projections into the agentview camera (and the wrist camera) in the canonical 256 x 256 frame IN THE UPRIGHT ORIENTATION THE
MODEL SEES (the dataset flips the stored, upside-down agentview_rgb rows on load; u = column, v = row, float, origin top-left).

Output directory:
    index.json          {schema, image_size, convention, episodes: {episode_uid: {file, task_uid, demo_key, role, T,
                         object_names, post_action_state_mapping}}, failures}
    ep/<sha1(uid)[:20]>.npz
        obj_names (O,) str          the env's movable objects (ksp.eval.libero_state.movable_objects)
        obj_pos (T, O, 3) f32       world positions
        obj_px (T, O, 2) f32        agentview pixel (u col, v row), upright 256 frame
        obj_vis (T, O) bool         0 <= u, v < 256 and in front of the camera
        obj_px_wrist (T, O, 2) f32, obj_vis_wrist (T, O) bool   robot0_eye_in_hand (per-step camera pose)
        ee_pos (T, 3) f32, ee_px (T, 2) f32, ee_vis (T,) bool
        cam_agentview (4, 4) f64    world -> homogeneous pixel (robosuite get_camera_transform_matrix, 256 x 256):
                                    (u, v) = (x / z, y / z) directly in the upright frame (see convention)
        cam_agentview_K (3, 3), cam_agentview_ext (4, 4)   intrinsics / camera-to-world extrinsics (robosuite)
Time index t = stored observation frame t (obs/agentview_rgb_256[t]); observation frame t <- states[t+1] when the demo stores
states before the action (validated per demo, as the world sidecar), else states[t].

usage:
  gen_k11_labels.py --bpp-root BPP --from-run RUN_DIR --train-episodes-only --out DIR [--workers 32]   # a run's training demos
  gen_k11_labels.py --bpp-root BPP --manifest M1.json ... --roles test --out DIR      # held-out prompt demos
  (--resume adds missing episodes; --limit N for a smoke)
"""

from __future__ import annotations

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import argparse
import hashlib
import json
import multiprocessing as mp
import time

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "implementation", ROOT, ROOT / "tools", ROOT / "tools" / "ksp7"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

SIZE = 256
SCHEMA = "k11-labels-1"   # v = y (upright) - validated on sanity figures 2026-10-19
CONVENTION = ("obj_px / ee_px / obj_px_wrist = (u, v) = (column, row) in the upright 256 x 256 frame the model sees "
              "(= the stored agentview_rgb_256 with its rows flipped, as the dataset loads it); (u, v) = (x / z, y / z) of "
              "robosuite get_camera_transform_matrix(sim, cam, 256, 256) @ [p, 1] (its rows already match the upright frame)")


def project(M, pts):
    """M (4, 4) world -> homogeneous pixel (raw render); pts (..., 3) -> (uv (..., 2) upright, visible (...,))."""
    p = np.concatenate([pts, np.ones(pts.shape[:-1] + (1,))], -1) @ np.asarray(M).T
    z = p[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        x, y = p[..., 0] / z, p[..., 1] / z
    u, v = x, y                  # robosuite's world->pixel rows are already those of the upright frame (sanity-checked)
    vis = (z > 0) & (u >= 0) & (u < SIZE) & (v >= 0) & (v < SIZE)
    return np.stack([u, v], -1).astype(np.float32), vis


def _ee_pos(inner):
    sim = inner.sim
    for name in ("gripper0_grip_site", "robot0_grip_site"):
        try:
            return np.asarray(sim.data.get_site_xpos(name), np.float64)
        except Exception:
            continue
    r = inner.robots[0]
    sid = r.eef_site_id if not isinstance(r.eef_site_id, dict) else r.eef_site_id["right"]
    return np.asarray(sim.data.site_xpos[sid], np.float64)


def replay_labels(hdf5_path, demo_key: str, *, bpp_root, bddl_path, asset_markers=(), reconstruction_seed: int = 0):
    import h5py
    from gen_k8_world_sidecar import _libero_config  # noqa: F401  (LIBERO config set by the caller)
    from tools.audits.libero_alignment_probe import load_environment_dependencies, relocate_libero_assets, DEFAULT_LIBERO_ASSET_MARKER
    from robosuite.utils import camera_utils as CU
    from ksp.eval import libero_state as ls

    bpp_root = Path(bpp_root)
    wrapper, process_xml = load_environment_dependencies(bpp_root)
    with h5py.File(hdf5_path, "r") as handle:
        demo = handle[f"data/{demo_key}"]
        states = np.asarray(demo["states"])
        joints = np.asarray(demo["obs/joint_states"]) if "obs/joint_states" in demo else None
        actions = np.asarray(demo["actions"])
        xml = demo.attrs["model_file"]
    if isinstance(xml, bytes):
        xml = xml.decode("utf8")
    T = len(actions)
    post_action = bool(joints is not None and len(states) == len(joints) and len(states) > 2
                       and np.max(np.abs(joints[:-1] - states[1:, 1:8])) < 1e-6)
    state_index = np.minimum(np.arange(T) + (1 if post_action else 0), len(states) - 1)
    markers = [DEFAULT_LIBERO_ASSET_MARKER] + list(asset_markers)
    xml, _ = relocate_libero_assets(process_xml(xml, {}), bpp_root / "deps/LIBERO/libero/libero/assets", markers)
    env = wrapper(bddl_file_name=str(bddl_path), use_camera_obs=False, has_renderer=False,
                  has_offscreen_renderer=False, control_delta=True, control_freq=20, ignore_done=True,
                  initialization_noise=None)
    try:
        env.seed(reconstruction_seed)
        env.env.reset()
        env.reset_from_xml_string(xml)
        env.sim.reset()
        inner = env.env
        sim = inner.sim
        names = ls.movable_objects(inner)
        O = len(names)
        pos = np.zeros((T, O, 3), np.float32)
        ee = np.zeros((T, 3), np.float32)
        px = np.zeros((T, O, 2), np.float32)
        vis = np.zeros((T, O), bool)
        pxw = np.zeros((T, O, 2), np.float32)
        visw = np.zeros((T, O), bool)
        eepx = np.zeros((T, 2), np.float32)
        eevis = np.zeros(T, bool)
        cam = K = ext = None
        wrist_ok = True
        for t, s in enumerate(state_index):
            env.regenerate_obs_from_state(states[s])
            for i, n in enumerate(names):
                pos[t, i] = ls.object_pose(inner, n)[0]
            ee[t] = _ee_pos(inner)
            if cam is None:              # agentview is static per task
                cam = CU.get_camera_transform_matrix(sim, "agentview", SIZE, SIZE)
                K = CU.get_camera_intrinsic_matrix(sim, "agentview", SIZE, SIZE)
                ext = CU.get_camera_extrinsic_matrix(sim, "agentview")
            px[t], vis[t] = project(cam, pos[t].astype(np.float64))
            eepx[t], eevis[t] = project(cam, ee[t][None].astype(np.float64))
            eepx[t], eevis[t] = eepx[t], eevis[t]
            if wrist_ok:
                try:
                    Mw = CU.get_camera_transform_matrix(sim, "robot0_eye_in_hand", SIZE, SIZE)
                    pxw[t], visw[t] = project(Mw, pos[t].astype(np.float64))
                except Exception:
                    wrist_ok = False
    finally:
        env.close()
    arrays = dict(obj_names=np.asarray(names), obj_pos=pos, obj_px=px, obj_vis=vis, ee_pos=ee, ee_px=eepx, ee_vis=eevis,
                  cam_agentview=np.asarray(cam, np.float64), cam_agentview_K=np.asarray(K, np.float64),
                  cam_agentview_ext=np.asarray(ext, np.float64))
    if wrist_ok:
        arrays.update(obj_px_wrist=pxw, obj_vis_wrist=visw)
    return arrays, dict(T=int(T), object_names=list(names), post_action_state_mapping=post_action, wrist=wrist_ok)


def _job(spec):
    t0 = time.time()
    try:
        arrays, info = replay_labels(spec["hdf5"], spec["demo_key"], bpp_root=spec["bpp_root"], bddl_path=spec["bddl"],
                                     asset_markers=spec["markers"], reconstruction_seed=spec["seed"])
    except Exception as exc:
        return spec, None, f"{type(exc).__name__}: {exc}"
    if info["T"] != int(spec["length"]):
        return spec, None, f"{info['T']} frames != manifest length {spec['length']}"
    np.savez_compressed(Path(spec["out"]) / "ep" / spec["file"], **arrays)
    info.update(seconds=round(time.time() - t0, 1))
    return spec, info, None


def main(argv=None):
    from gen_k8_world_sidecar import _libero_config
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bpp-root", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, nargs="+")
    ap.add_argument("--from-run", type=Path, help="run dir: its resolved_config.yaml task.dataset.manifest_paths")
    ap.add_argument("--roles", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--asset-marker", action="append", default=[])
    ap.add_argument("--reconstruction-seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--train-episodes-only", action="store_true",
                    help="with --from-run: keep only the run's task.dataset.train_episode_uids (the low-data plan's demos)")
    args = ap.parse_args(argv)
    if not args.manifest and not args.from_run:
        ap.error("--manifest or --from-run")
    paths = list(args.manifest or [])
    if args.from_run:
        from omegaconf import OmegaConf
        cfg = OmegaConf.load(args.from_run / "resolved_config.yaml")
        paths += [Path(p) for p in OmegaConf.to_container(cfg.task.dataset.manifest_paths, resolve=True)]
    keep = None
    if args.train_episodes_only:
        if not args.from_run:
            ap.error("--train-episodes-only needs --from-run")
        keep = set(OmegaConf.to_container(cfg.task.dataset.train_episode_uids, resolve=True))
    if args.out.exists() and not args.resume:
        ap.error("--out exists (use --resume)")
    (args.out / "ep").mkdir(parents=True, exist_ok=True)
    index_path = args.out / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else dict(
        schema=SCHEMA, image_size=SIZE, convention=CONVENTION,
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), episodes={}, failures={})
    records = [json.loads(Path(p).read_text()) for p in paths]
    dataset_root = {Path(r.get("canonical_path") or r["canonical"]["path"]).parent.parent for r in records}
    _libero_config(args.bpp_root, next(iter(dataset_root)))
    specs, queued = [], set()
    for rec in records:
        hdf5 = Path(rec.get("canonical_path") or rec["canonical"]["path"])
        bddl = (args.bpp_root / "behavior_prompting/train_network/env/libero/bddl_files" / hdf5.parent.name
                / hdf5.name.replace("_demo.hdf5", ".bddl"))
        for e in rec["episodes"]:
            if (e["role"] not in args.roles or e["episode_uid"] in index["episodes"] or e["episode_uid"] in queued
                    or (keep is not None and e["episode_uid"] not in keep)):
                continue
            queued.add(e["episode_uid"])
            specs.append(dict(hdf5=str(hdf5), demo_key=e["demo_key"], bddl=str(bddl), bpp_root=str(args.bpp_root),
                              markers=list(args.asset_marker), seed=args.reconstruction_seed, length=e["length"],
                              out=str(args.out), task_uid=rec["task_uid"], role=e["role"], uid=e["episode_uid"],
                              file=hashlib.sha1(e["episode_uid"].encode()).hexdigest()[:20] + ".npz"))
    if args.limit:
        specs = specs[:args.limit]
    print(json.dumps(dict(episodes_todo=len(specs), tasks=len(records), workers=args.workers)), flush=True)
    done = 0
    with mp.get_context("spawn").Pool(max(1, args.workers)) as pool:
        for spec, info, err in pool.imap_unordered(_job, specs):
            done += 1
            if err is not None:
                index["failures"][spec["uid"]] = err
                print(json.dumps(dict(failed=spec["uid"], error=err)), flush=True)
            else:
                info.update(file=spec["file"], task_uid=spec["task_uid"], demo_key=spec["demo_key"], role=spec["role"],
                            hdf5=spec["hdf5"])
                index["episodes"][spec["uid"]] = info
                index["failures"].pop(spec["uid"], None)
            if done % 100 == 0 or done == len(specs):
                index_path.write_text(json.dumps(index, indent=1))
                print(json.dumps(dict(done=done, of=len(specs), failures=len(index["failures"]))), flush=True)
    index_path.write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()
