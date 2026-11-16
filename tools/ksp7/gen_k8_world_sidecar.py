#!/usr/bin/env python3
"""v8.2 world-state sidecar (design/v8_insight_fable.md §M.3): replay the stored MuJoCo states of every demo and record,
per observation frame, the pose of every movable object, the simulator's grasp flag per object and the articulation
joint values (drawers, doors, knobs). TRAINING LABELS ONLY (never a policy input); also used by the key
precision/recall check on held-out prompt demos.

Output directory:
    index.json              {schema, episodes: {episode_uid: {file, task_uid, demo_key, role, T, object_names,
                             joint_names, post_action_state_mapping}}}
    ep/<sha1(uid)>.npz       obj_pos (T, O, 3) f32, obj_quat (T, O, 4) f32 wxyz, grasped (T, O) bool,
                             joint_values (T, J) f32
Time mapping as tools/ksp/eval_oracle_prompts.py (oracle_events.replay_demo_oracle): observation frame t <- states[t+1]
when the demo stores states BEFORE the action (validated per demo), else states[t].

usage:
  gen_k8_world_sidecar.py --bpp-root BPP --from-run RUN_DIR --out DIR [--workers 16]       # a run's training tasks
  gen_k8_world_sidecar.py --bpp-root BPP --manifest M1.json ... --roles test --out DIR      # held-out prompt demos
  (--resume adds missing episodes to an existing DIR)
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
import os
import time

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "implementation", ROOT, ROOT / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402


def _libero_config(bpp_root: Path, dataset_root: Path) -> None:
    import tempfile
    import yaml
    tmp = Path(tempfile.mkdtemp(prefix="k8_world_libero_cfg_"))
    lib = bpp_root / "deps/LIBERO/libero/libero"
    native = bpp_root / "behavior_prompting/train_network/env/libero"
    (tmp / "config.yaml").write_text(yaml.safe_dump(dict(
        benchmark_root=str(lib), assets=str(lib / "assets"), bddl_files=str(native / "bddl_files"),
        init_states=str(native / "init_files"), datasets=str(dataset_root))))
    os.environ["LIBERO_CONFIG_PATH"] = str(tmp)
    os.environ.setdefault("MUJOCO_GL", "egl")


def replay_world(hdf5_path, demo_key: str, *, bpp_root, bddl_path, asset_markers=(), reconstruction_seed: int = 0):
    import h5py
    from tools.audits.libero_alignment_probe import load_environment_dependencies, relocate_libero_assets, DEFAULT_LIBERO_ASSET_MARKER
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
        names = ls.movable_objects(inner)
        sites = ls.articulated_sites(inner)
        jnames = [j for _, js in sites for j in js]
        O, J = len(names), len(jnames)
        pos = np.zeros((T, O, 3), np.float32)
        quat = np.zeros((T, O, 4), np.float32)
        held = np.zeros((T, O), bool)
        jv = np.zeros((T, J), np.float32)
        errors = {}
        for t, s in enumerate(state_index):
            env.regenerate_obs_from_state(states[s])
            for i, n in enumerate(names):
                p, q = ls.object_pose(inner, n)
                pos[t, i], quat[t, i] = p, q
                held[t, i] = ls.is_grasped(inner, n, errors)
            if J:
                jv[t] = ls.joint_values(inner, jnames)
    finally:
        env.close()
    return dict(obj_pos=pos, obj_quat=quat, grasped=held, joint_values=jv), dict(
        T=int(T), object_names=list(names), joint_names=list(jnames), post_action_state_mapping=post_action,
        grasp_check_errors=sorted(errors)[:5])


def _job(spec):
    t0 = time.time()
    try:
        arrays, info = replay_world(spec["hdf5"], spec["demo_key"], bpp_root=spec["bpp_root"], bddl_path=spec["bddl"],
                                    asset_markers=spec["markers"], reconstruction_seed=spec["seed"])
    except Exception as exc:   # report and continue; the index records the failure
        return spec, None, f"{type(exc).__name__}: {exc}"
    if info["T"] != int(spec["length"]):
        return spec, None, f"{info['T']} frames != manifest length {spec['length']}"
    out = Path(spec["out"]) / "ep" / spec["file"]
    np.savez_compressed(out, **arrays)
    info.update(seconds=round(time.time() - t0, 1))
    return spec, info, None


def main(argv=None):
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
    ap.add_argument("--limit", type=int, default=None, help="smoke: first N episodes only")
    args = ap.parse_args(argv)
    if not args.manifest and not args.from_run:
        ap.error("--manifest or --from-run")
    paths = list(args.manifest or [])
    if args.from_run:
        from omegaconf import OmegaConf
        cfg = OmegaConf.load(args.from_run / "resolved_config.yaml")
        paths += [Path(p) for p in OmegaConf.to_container(cfg.task.dataset.manifest_paths, resolve=True)]
    if args.out.exists() and not args.resume:
        ap.error("--out exists (use --resume to add missing episodes)")
    (args.out / "ep").mkdir(parents=True, exist_ok=True)
    index_path = args.out / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else dict(
        schema="k8-world-sidecar-1", created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), episodes={},
        failures={})
    from ksp.eval import libero_state as ls  # noqa: F401  (import check before forking)
    records = [json.loads(Path(p).read_text()) for p in paths]
    dataset_root = {Path(r.get("canonical_path") or r["canonical"]["path"]).parent.parent for r in records}
    _libero_config(args.bpp_root, next(iter(dataset_root)))
    specs, queued = [], set()
    for rec in records:
        hdf5 = Path(rec.get("canonical_path") or rec["canonical"]["path"])
        bddl = (args.bpp_root / "behavior_prompting/train_network/env/libero/bddl_files" / hdf5.parent.name
                / hdf5.name.replace("_demo.hdf5", ".bddl"))
        for e in rec["episodes"]:
            if (e["role"] not in args.roles or e["episode_uid"] in index["episodes"]
                    or e["episode_uid"] in queued):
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
    ctx = mp.get_context("spawn")
    with ctx.Pool(max(1, args.workers)) as pool:
        for spec, info, err in pool.imap_unordered(_job, specs):
            done += 1
            if err is not None:
                index["failures"][spec["uid"]] = err
                print(json.dumps(dict(failed=spec["uid"], error=err)), flush=True)
            else:
                info.update(file=spec["file"], task_uid=spec["task_uid"], demo_key=spec["demo_key"], role=spec["role"])
                index["episodes"][spec["uid"]] = info
                index["failures"].pop(spec["uid"], None)
            if done % 50 == 0 or done == len(specs):
                index_path.write_text(json.dumps(index, indent=1))
                print(json.dumps(dict(done=done, of=len(specs), failures=len(index["failures"]))), flush=True)
    index_path.write_text(json.dumps(index, indent=1))
    if index["failures"]:
        print(f"WARNING: {len(index['failures'])} episodes failed (see index.json failures)", flush=True)


if __name__ == "__main__":
    main()
