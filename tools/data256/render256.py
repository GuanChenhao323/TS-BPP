#!/usr/bin/env python3
"""data256: re-render LIBERO-Gen demos at 256x256 from their stored MuJoCo states + robot masks (no action replay).

For every selected demo of every task file, a parallel file under canonical_256/ (same relative path) gets the demo
copied with ALL original keys and attributes, plus
    obs/agentview_rgb_256, obs/eye_in_hand_rgb_256            uint8 (T, 256, 256, 3), same flip convention as the
                                                              stored 128 rgb (robosuite IMAGE_CONVENTION, 'opengl')
    obs/agentview_robot_mask, obs/eye_in_hand_robot_mask      uint8 0/1 (T, 256, 256), robot arm links + gripper +
                                                              fingers (robot_mask.py 'geom_body'), no dilation
    demo attrs render_resolution=256, mask_source='geom_body', render_state_mapping, last_frame_state
Images and masks: HDF5 chunks of one frame, gzip level 4 (lossless; pilot: tools/data256/pilot.py).
Each output file is built on local scratch ($DATA256_LOCAL_TMP, default /dev/shm/data256) and copied to the NAS in
one sequential write (direct chunked writes to the NAS stalled most workers in IO wait).
The original 128 files are never modified. Frame t is rendered from states[t + 1] (post-action mapping, per demo), the
last frame from states[T - 1] (its post-action state is not stored; pilot: closer than one extra physics step).

Selection (stage 1, --stage r1): every demo of the 20 held-out task files + the R1 low-data demos (train + val uids
of runs/bpp_r1_*_seed0_20261001/selection.json, 20 + 5 per task). Stage 2 (--stage full_combination|full_chain):
all 50 demos of every R1 training task, read from the full-source files (FULL_SOURCES; canonical/ keeps only the
25 R1 demos) and appended to the same output files; the 25 stage-1 demos are kept, not re-rendered.

Work distribution: `plan` writes a job list (one job = one task file, priority: Chain test, Combination test, then
training files); `worker` processes claim jobs with O_EXCL lock files, so any number of workers on any number of
machines (shared NAS) can run; failures are recorded per demo and never stop a worker. Re-running skips finished jobs
(a job is finished when its result JSON exists); demos already in an output file are kept (stage 2 appends).

Robot-invisible world view (KSP v9.2, --robot-invisible): appends obs/agentview_world_256 uint8 (T, 256, 256, 3) to
demos that already have obs/agentview_rgb_256 in the output file (same state mapping and flip convention; every
robot0_* / gripper0_* / mount0_* geom hidden for rendering only, physics untouched; agentview only). Jobs are the
same job list; claims / results go to _claims_world / _results_world; a job whose RGB render is claimed but not
finished is skipped (re-run later). Per demo: leak_px_max (robot pixels in the hidden scene's segmentation, must be
0), first_frames_maxdiff (max |frame_j - frame_0| over the first 10 frames; the world is usually still there) and
outside_mask_absdiff (mean |world - rgb| outside the robot mask: shadows / occlusion only).

Explicit files (--files, LIBERO-Gen redundancy prompts, tools/liberogen): `plan --files F [F ...] --files-root R`
plans one job per given HDF5 file (all its demos) into _jobs/jobs_files.json (stage `files`); the output of file
R/<rel> is OUT/<rel>. `worker` / `status` / `--robot-invisible` then run with `--stage files`, unchanged otherwise.
Without --files, plan / worker / status behave exactly as before.

usage:
  render256.py plan   --out-root OUT [--stage r1|full_combination|full_chain]
  render256.py plan   --out-root OUT --files F [F ...] --files-root R      (globs allowed; stage = files)
  render256.py worker --out-root OUT --bpp-root BPP [--asset-marker M] [--max-jobs N] [--robot-invisible]
                                                                                       (MUJOCO_EGL_DEVICE_ID set)
  render256.py status --out-root OUT [--robot-invisible]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shutil
import socket
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

CANON = "/data/guanchenhao/ts_bpp/data/canonical"
RUNS = "/data/guanchenhao/ts_bpp/runs"
SUITES = (  # (suite, R1 run, held-out view dir relative to canonical)
    ("chain", "bpp_r1_chain311_7epochs_seed0_20261001",
     "libero_gen_goal_chain_hdf5/demonstration_data/libero_goal_chain_selected_view"),
    ("combination", "bpp_r1_combination164_13epochs_seed0_20261001",
     "libero_gen_spatial_combination_hdf5/demonstration_data/libero_spatial_selected_combinations_view"),
)
FULL_SOURCES = {  # stage 2: full 50-demo source files, same relative layout as canonical/<repo>/
    "combination": "/data/guanchenhao/ts_bpp/data/canonical_fulldata50/libero_gen_spatial_combination_hdf5",
    "chain": "/data/guanchenhao/ts_bpp/data/source_fulldata50/libero_gen_goal_chain_hdf5",   # fetch_full_sources.py
}
IMG_KEYS = {"agentview": "agentview_rgb", "eye_in_hand": "eye_in_hand_rgb"}
MASK_METHOD = "geom_body"
WORLD_KEY = "agentview_world_256"        # v9.2 robot-invisible agentview


def out_path(out_root: Path, hdf5: str) -> Path:
    return Path(out_root) / Path(hdf5).relative_to(CANON)


def job_out_path(out_root: Path, job: dict) -> Path:
    """Output file of a job: --files jobs carry their path relative to --files-root ('out_rel'); every other job keeps
    the canonical-relative layout (out_path)."""
    if "out_rel" in job:
        return Path(out_root) / job["out_rel"]
    return out_path(out_root, job["hdf5"])


def _demo_list(path) -> tuple:
    """(demo keys in numeric order, their action lengths) of one LIBERO HDF5 file."""
    import h5py
    with h5py.File(path, "r") as f:
        demos = sorted((k for k in f["data"].keys() if k.startswith("demo_")), key=lambda k: int(k.split("_")[1]))
        return demos, [int(f[f"data/{k}/actions"].shape[0]) for k in demos]


def plan_files(files, files_root) -> list:
    """--files: one job per explicit HDF5 file (globs expanded, duplicates dropped), all demos, output under the same
    path relative to files_root."""
    root = Path(files_root).resolve()
    paths = []
    for pat in files:
        hits = sorted(glob.glob(str(pat))) if any(c in str(pat) for c in "*?[") else [str(pat)]
        if not hits:
            raise FileNotFoundError(f"--files: no match for {pat}")
        paths += hits
    jobs, seen = [], set()
    for p in paths:
        p = Path(p).resolve()
        if p in seen:
            continue
        seen.add(p)
        if not p.is_file():
            raise FileNotFoundError(p)
        rel = p.relative_to(root)                      # ValueError when a file is not under --files-root
        demos, lengths = _demo_list(p)
        jobs.append(dict(suite="files", split="files", hdf5=str(p), out_rel=str(rel), demos=demos, lengths=lengths,
                         id=job_id(str(p))))
    return jobs


def job_id(hdf5: str) -> str:
    return hashlib.sha1(hdf5.encode()).hexdigest()[:16]


def plan_full(suite: str):
    """Stage 2: every demo (50) of every R1 training task of one suite, read from the full-source file and appended to
    the stage-1 output file of the same canonical path (demos already rendered are skipped by the worker). Only
    tasks whose full source exists are planned (re-plan after more sources arrive)."""
    import h5py
    run = dict((s, r) for s, r, _ in SUITES)[suite]
    sel = json.loads(Path(f"{RUNS}/{run}/selection.json").read_text())
    jobs, missing = [], 0
    for m in sel["manifest_paths"]:
        rec = json.loads(Path(m).read_text())
        h = rec.get("canonical_path") or rec["canonical"]["path"]
        src = Path(FULL_SOURCES[suite]) / Path(h).relative_to(Path(CANON) / Path(h).relative_to(CANON).parts[0])
        if not src.exists():
            missing += 1
            continue
        with h5py.File(src, "r") as f:
            demos = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[1]))
            lengths = [int(f[f"data/{k}/actions"].shape[0]) for k in demos]
        expected = rec["selection"]["source_demo_names"]
        if sorted(demos) != sorted(expected):
            raise ValueError(f"{src}: demo keys differ from the manifest's source_demo_names")
        jobs.append(dict(suite=suite, split="train", hdf5=h, src=str(src), demos=demos, lengths=lengths,
                         id=job_id(h) + "_full"))
    print(json.dumps(dict(full_source_missing=missing)))
    return jobs


# ----------------------------------------------------------------------------------------------------------- plan
def cmd_plan(args):
    if getattr(args, "files", None):
        if not args.files_root:
            raise SystemExit("--files needs --files-root (outputs keep the path relative to it)")
        if args.stage != "files":
            raise SystemExit("--files plans stage 'files' (omit --stage or pass --stage files)")
        jobs = plan_files(args.files, args.files_root)
        root = Path(args.out_root)
        (root / "_jobs").mkdir(parents=True, exist_ok=True)
        (root / "_jobs" / "jobs_files.json").write_text(json.dumps(jobs, indent=0))
        print(json.dumps(dict(stage="files", jobs=len(jobs), demos=sum(len(j["demos"]) for j in jobs),
                              frames=sum(sum(j["lengths"]) for j in jobs))))
        return
    if args.stage == "files":
        raise SystemExit("--stage files is planned with --files")
    jobs_test, jobs_train = [], []
    for suite, run, test_dir in SUITES:
        for m in sorted(glob.glob(f"{CANON}/{test_dir}/*.manifest.json")):
            rec = json.loads(Path(m).read_text())
            h = rec.get("canonical_path") or rec["canonical"]["path"]
            jobs_test.append(dict(suite=suite, split="test", hdf5=h, demos=[e["demo_key"] for e in rec["episodes"]],
                                  lengths=[e["length"] for e in rec["episodes"]]))
    for suite, run, _ in SUITES:
        sel = json.loads(Path(f"{RUNS}/{run}/selection.json").read_text())
        want = set(sel["train_episode_uids"]) | set(sel["validation_episode_uids"])
        for m in sel["manifest_paths"]:
            rec = json.loads(Path(m).read_text())
            h = rec.get("canonical_path") or rec["canonical"]["path"]
            eps = [e for e in rec["episodes"] if args.stage == "full" or e["episode_uid"] in want]
            jobs_train.append(dict(suite=suite, split="train", hdf5=h, demos=[e["demo_key"] for e in eps],
                                   lengths=[e["length"] for e in eps]))
    jobs = jobs_test + jobs_train
    for j in jobs:
        j["id"] = job_id(j["hdf5"])
    if args.stage != "r1":
        jobs = plan_full(args.stage.split("_", 1)[1])
    root = Path(args.out_root)
    (root / "_jobs").mkdir(parents=True, exist_ok=True)
    (root / "_jobs" / f"jobs_{args.stage}.json").write_text(json.dumps(jobs, indent=0))
    n = sum(len(j["demos"]) for j in jobs); f = sum(sum(j["lengths"]) for j in jobs)
    print(json.dumps(dict(stage=args.stage, jobs=len(jobs), demos=n, frames=f,
                          test_jobs=len(jobs_test), train_jobs=len(jobs_train))))


# --------------------------------------------------------------------------------------------------------- worker
def psnr_frames(a, b):
    d = (a.astype(np.float32) - b.astype(np.float32)) ** 2
    mse = d.reshape(len(a), -1).mean(1)
    with np.errstate(divide="ignore"):
        return np.where(mse == 0, np.inf, 10 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-12)))


def down128(imgs):
    import cv2
    return np.stack([cv2.resize(im, (128, 128), interpolation=cv2.INTER_AREA) for im in imgs])


def render_job(job, out_root: Path, bpp_root: Path, markers):
    import h5py
    import render_core as rc
    src = Path(job.get("src", job["hdf5"]))           # stage 2 reads the full 50-demo source file
    dst = job_out_path(out_root, job)                  # ... and appends to the stage-1 output of the canonical path
    dst.parent.mkdir(parents=True, exist_ok=True)
    rc.libero_config(bpp_root, src.parent.parent)
    r = rc.DemoRenderer(bpp_root, rc.bddl_for(bpp_root, src), 256, markers, mask_method=MASK_METHOD)
    res = dict(id=job["id"], hdf5=str(src), out=str(dst), suite=job["suite"], split=job["split"], demos={}, failures={},
               host=socket.gethostname(), egl_device=os.environ.get("MUJOCO_EGL_DEVICE_ID"))
    t0 = time.time()
    # Build the file on a LOCAL scratch dir (RAM disk by default) and ship it to the NAS with one sequential copy:
    # many concurrent small gzip-chunk writes straight to the NAS left most workers in uninterruptible IO wait.
    local_dir = Path(os.environ.get("DATA256_LOCAL_TMP", "/dev/shm/data256"))
    local_dir.mkdir(parents=True, exist_ok=True)
    tmp = local_dir / f"{job['id']}.hdf5"
    nas_tmp = dst.with_name(dst.name + f".tmp_{job['id']}")
    try:
        if tmp.exists():
            tmp.unlink()
        with h5py.File(src, "r") as fs:
            if dst.exists():                      # stage 2 appends to the stage-1 file
                shutil.copyfile(dst, tmp)
            with h5py.File(tmp, "a") as fo:
                gdata = fo.require_group("data")
                for k, v in fs["data"].attrs.items():
                    gdata.attrs[k] = v
                gdata.attrs["render_resolution"] = 256
                gdata.attrs["mask_source"] = MASK_METHOD
                for dk in job["demos"]:
                    if dk in gdata and "obs/agentview_rgb_256" in gdata[dk]:
                        res["demos"][dk] = dict(skipped_existing=True)
                        continue
                    td = time.time()
                    try:
                        g = fs[f"data/{dk}"]
                        states, actions = np.asarray(g["states"]), np.asarray(g["actions"])
                        joints = np.asarray(g["obs/joint_states"]) if "obs/joint_states" in g else None
                        r.load(g.attrs["model_file"], int(g.attrs["seed"]) if "seed" in g.attrs else 0)
                        fr, info = r.render_demo(states, actions, joints)
                        T = len(actions)
                        if dk in gdata:
                            del gdata[dk]
                        fs.copy(fs[f"data/{dk}"], gdata, name=dk)          # all original keys + attributes
                        go = gdata[dk]
                        st = dict(T=T, post_action_state_mapping=info["post_action_state_mapping"])
                        for stem, key in IMG_KEYS.items():
                            img, msk = fr[f"{stem}_rgb"], fr[f"{stem}_robot_mask"]
                            go["obs"].create_dataset(f"{key}_256", data=img, chunks=(1, 256, 256, 3),
                                                     compression="gzip", compression_opts=4)
                            go["obs"].create_dataset(f"{stem}_robot_mask", data=msk, chunks=(1, 256, 256),
                                                     compression="gzip", compression_opts=4)
                            p = psnr_frames(down128(img), np.asarray(g[f"obs/{key}"]))
                            cov = msk.reshape(T, -1).mean(1)
                            st[stem] = dict(psnr_median=float(np.median(p)), psnr_min=float(np.min(p)),
                                            psnr_p5=float(np.percentile(p, 5)), psnr_lt30=int(np.sum(p < 30)),
                                            mask_cov_mean=float(cov.mean()), mask_cov_max=float(cov.max()),
                                            mask_cov_min=float(cov.min()), mask_zero_frames=int(np.sum(cov == 0)))
                        go.attrs["render_resolution"] = 256
                        go.attrs["mask_source"] = MASK_METHOD
                        go.attrs["render_state_mapping"] = ("frame t <- states[t+1], last frame <- states[T-1]"
                                                            if info["post_action_state_mapping"] else "frame t <- states[t]")
                        st["seconds"] = round(time.time() - td, 1)
                        res["demos"][dk] = st
                    except Exception as exc:
                        res["failures"][dk] = f"{type(exc).__name__}: {exc}"
                        if dk in gdata and "obs/agentview_rgb_256" not in gdata[dk]:
                            del gdata[dk]
                gdata.attrs["num_demos"] = len([k for k in gdata.keys() if k.startswith("demo_")])
                gdata.attrs["total"] = int(sum(gdata[k]["actions"].shape[0] for k in gdata.keys() if k.startswith("demo_")))
            tc = time.time()
            shutil.copyfile(tmp, nas_tmp)             # one sequential write to the NAS, then an atomic rename
            os.replace(nas_tmp, dst)
            res["copy_to_nas_s"] = round(time.time() - tc, 1)
    finally:
        r.close()
        if tmp.exists():
            tmp.unlink()
    res["seconds"] = round(time.time() - t0, 1)
    res["bytes"] = dst.stat().st_size if dst.exists() else None
    return res


def world_stats(world: np.ndarray, rgb: np.ndarray, mask: np.ndarray) -> dict:
    """Sanity statistics of a robot-invisible render against the stored rgb / robot mask of the same frames."""
    w = world.astype(np.int16)
    head = w[: min(10, len(w))]
    out = dict(first_frames_maxdiff=int(np.abs(head - head[:1]).max()) if len(head) > 1 else 0)
    keep = (mask == 0)[..., None]
    n = keep.sum() * 3
    out["outside_mask_absdiff"] = float((np.abs(w - rgb.astype(np.int16)) * keep).sum() / max(n, 1))
    d = np.abs(np.diff(w, axis=0)).reshape(len(w) - 1, -1).max(1) if len(w) > 1 else np.zeros(0)
    out["still_pair_frac"] = float((d == 0).mean()) if len(d) else 1.0
    return out


def render_world_job(job, out_root: Path, bpp_root: Path, markers):
    """--robot-invisible: append obs/agentview_world_256 to the demos of an existing output file."""
    import h5py
    import render_core as rc
    dst = job_out_path(out_root, job)
    res = dict(id=job["id"], out=str(dst), suite=job["suite"], split=job["split"], demos={}, failures={},
               host=socket.gethostname(), egl_device=os.environ.get("MUJOCO_EGL_DEVICE_ID"), mode="robot_invisible")
    if not dst.exists():
        res["job_error"] = "output file missing: run the RGB render (worker without --robot-invisible) first"
        res["failures"] = {d: "no output file" for d in job["demos"]}
        return res
    rc.libero_config(bpp_root, Path(job.get("src", job["hdf5"])).parent.parent)
    r = rc.DemoRenderer(bpp_root, rc.bddl_for(bpp_root, Path(job.get("src", job["hdf5"]))), 256, markers,
                        mask_method=MASK_METHOD)
    t0 = time.time()
    local_dir = Path(os.environ.get("DATA256_LOCAL_TMP", "/dev/shm/data256"))
    local_dir.mkdir(parents=True, exist_ok=True)
    tmp = local_dir / f"{job['id']}_world.hdf5"
    nas_tmp = dst.with_name(dst.name + f".tmp_world_{job['id']}")
    try:
        shutil.copyfile(dst, tmp)
        with h5py.File(tmp, "a") as fo:
            for dk in job["demos"]:
                td = time.time()
                try:
                    if f"data/{dk}/obs/agentview_rgb_256" not in fo:
                        res["failures"][dk] = "no agentview_rgb_256 (RGB render missing / failed)"
                        continue
                    go = fo[f"data/{dk}"]
                    if f"obs/{WORLD_KEY}" in go:
                        res["demos"][dk] = dict(skipped_existing=True)
                        continue
                    states, actions = np.asarray(go["states"]), np.asarray(go["actions"])
                    joints = np.asarray(go["obs/joint_states"]) if "obs/joint_states" in go else None
                    r.load(go.attrs["model_file"], int(go.attrs["seed"]) if "seed" in go.attrs else 0)
                    world, info = r.render_world(states, actions, joints, camera="agentview")
                    go["obs"].create_dataset(WORLD_KEY, data=world, chunks=(1, 256, 256, 3), compression="gzip",
                                             compression_opts=4)
                    go.attrs["world_render"] = "robot_invisible (robot0_/gripper0_/mount0_ geoms hidden), agentview"
                    st = dict(info, **world_stats(world, np.asarray(go["obs/agentview_rgb_256"]),
                                                  np.asarray(go["obs/agentview_robot_mask"])))
                    if st["leak_px_max"] > 0:
                        res["failures"][dk] = f"robot leak: {st['leak_px_max']} robot pixels in the hidden render"
                    st["seconds"] = round(time.time() - td, 1)
                    res["demos"][dk] = st
                except Exception as exc:
                    res["failures"][dk] = f"{type(exc).__name__}: {exc}"
                    if f"data/{dk}/obs/{WORLD_KEY}" in fo:
                        del fo[f"data/{dk}/obs/{WORLD_KEY}"]
        tc = time.time()
        shutil.copyfile(tmp, nas_tmp)
        os.replace(nas_tmp, dst)
        res["copy_to_nas_s"] = round(time.time() - tc, 1)
    finally:
        r.close()
        if tmp.exists():
            tmp.unlink()
    res["seconds"] = round(time.time() - t0, 1)
    return res


def _dirs(args):
    sfx = "_world" if getattr(args, "robot_invisible", False) else ""
    return f"_claims{sfx}", f"_results{sfx}"


def cmd_worker(args):
    root = Path(args.out_root)
    jobs = json.loads((root / "_jobs" / f"jobs_{args.stage}.json").read_text())
    cdir, rdir = _dirs(args)
    (root / cdir).mkdir(exist_ok=True)
    (root / rdir).mkdir(exist_ok=True)
    done = 0
    for job in jobs:
        if args.max_jobs and done >= args.max_jobs:
            break
        if (root / rdir / f"{job['id']}.json").exists():
            continue
        if args.robot_invisible and not (root / "_results" / f"{job['id']}.json").exists():
            continue                                  # RGB render of this file not finished (or not started): later
        claim = root / cdir / f"{job['id']}.claim"
        try:
            fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{socket.gethostname()} pid {os.getpid()} egl {os.environ.get('MUJOCO_EGL_DEVICE_ID')} "
                         f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}".encode())
            os.close(fd)
        except FileExistsError:
            continue
        try:
            fn = render_world_job if args.robot_invisible else render_job
            res = fn(job, root, Path(args.bpp_root), args.asset_marker)
        except Exception as exc:
            res = dict(id=job["id"], hdf5=job["hdf5"], job_error=f"{type(exc).__name__}: {exc}",
                       trace=traceback.format_exc()[-2000:], demos={}, failures={d: "job failed" for d in job["demos"]})
        (root / rdir / f"{job['id']}.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(dict(job=job["id"], file=Path(job["hdf5"]).name[:60], demos=len(res["demos"]),
                              failures=len(res["failures"]), seconds=res.get("seconds"),
                              err=res.get("job_error"))), flush=True)
        done += 1


def cmd_status(args):
    root = Path(args.out_root)
    jobs = json.loads((root / "_jobs" / f"jobs_{args.stage}.json").read_text())
    cdir, rdir = _dirs(args)
    res = [json.loads(p.read_text()) for p in (root / rdir).glob("*.json")] if (root / rdir).exists() else []
    ids = {j["id"] for j in jobs}
    res = [r for r in res if r["id"] in ids]
    claims = len([p for p in (root / cdir).glob("*.claim") if p.stem in ids]) if (root / cdir).exists() else 0
    fr = sum(sum(j["lengths"]) for j in jobs)
    frd = sum(d.get("T", 0) for r in res for d in r["demos"].values())
    print(json.dumps(dict(jobs=len(jobs), claimed=claims, finished=len(res), frames_total=fr, frames_done=frd,
                          failures=sum(len(r["failures"]) for r in res),
                          job_errors=sum(1 for r in res if r.get("job_error")),
                          **({} if not args.robot_invisible else dict(
                              leak_demos=sum(1 for r in res for d in r["demos"].values() if d.get("leak_px_max", 0) > 0)))
                          )))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("plan", "worker", "status"))
    ap.add_argument("--out-root", type=Path, default=Path("/data/guanchenhao/ts_bpp/data/canonical_256"))
    ap.add_argument("--stage", choices=("r1", "full_combination", "full_chain", "files"), default=None,
                    help="default r1 (files with plan --files)")
    ap.add_argument("--bpp-root", type=Path, default=Path("/home/guanchenhao/BPP"))
    ap.add_argument("--asset-marker", action="append", default=[])
    ap.add_argument("--max-jobs", type=int, default=0)
    ap.add_argument("--robot-invisible", action="store_true",
                    help="v9.2: append obs/agentview_world_256 (robot hidden, agentview only) to rendered demos")
    ap.add_argument("--files", nargs="+", help="plan: explicit HDF5 files / globs (stage files; needs --files-root)")
    ap.add_argument("--files-root", type=Path, help="plan --files: outputs keep the path relative to this root")
    args = ap.parse_args(argv)
    if args.files and args.cmd != "plan":
        ap.error("--files is a plan option (worker / status use --stage files)")
    if args.stage is None:
        args.stage = "files" if args.files else "r1"
    dict(plan=cmd_plan, worker=cmd_worker, status=cmd_status)[args.cmd](args)


if __name__ == "__main__":
    main()
