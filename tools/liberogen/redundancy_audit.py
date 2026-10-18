#!/usr/bin/env python3
"""Audit of the LIBERO-Gen redundant demos (brief §2 item 4). Per type and task, redundant vs the task's clean
held-out demos:
  steps / chunks       median length (steps; chunks = ceil(steps / 20)) of the WHOLE demo (the actions_from prefix
                       included, warped or not) of each side, median ratio redundant / clean;
                       paired ratio when demos share the actions_from prefix source (same initial configuration:
                       clean seed % n_base == redundant seed % n_base)
  static_frac          robot-static chunk fraction (ksp10.layout.robot_static_chunks on the stored, un-normalised
                       7-d LIBERO actions: pos_slice 0:3, gripper index 6; the trailing partial chunk dropped)
  path_ratio           EE path length / straight start-end distance (obs/ee_pos)
  speed factors        per tag, from plan.json (the ground truth of what was injected)
  injections           counts and injected steps per kind, from plan.json
  success / attempts   from plan.json
  stage0 (optional)    with --stage0-checkpoint (GPU, as tools/ksp10/k10_eta_check.py): K of every redundant demo vs
                       the modal K of the task's clean demos (Stage 0 HSMM, enc.events on the robot-invisible world
                       renders) -> agreement rate.
Writes OUT/audit.json + OUT/audit.md.

usage: redundancy_audit.py --gen-root OUT --clean-manifests '<held-out glob>' [--types ...]
         [--stage0-checkpoint $S0_CHAIN --bpp-root $BPP_ROOT --image-root-redundant OUT=OUT_256
          --image-root-clean $DATA=$DATA256 [--config ksp10_E_full] [--device cuda:0]]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (HERE, REPO / "implementation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from redundant_demos import TYPES  # noqa: E402

CHUNK = 20


# ------------------------------------------------------------------------------------------------ pure helpers
def static_fraction(actions, chunk: int = CHUNK) -> float:
    """Robot-static chunk fraction of one demo's stored 7-d actions (dpos 3, drot 3, gripper 1).   # FABLE-REVIEW"""
    from ksp10.layout import robot_static_chunks
    a = np.asarray(actions, np.float64)
    n = (len(a) // chunk) * chunk
    if n == 0:
        return float("nan")
    return float(robot_static_chunks(a[:n], chunk=chunk, pos_slice=slice(0, 3), grip_index=6).mean())


def path_ratio(ee_pos) -> float:
    """EE path length / straight start-end distance (NaN for a degenerate straight distance < 1 cm)."""
    p = np.asarray(ee_pos, np.float64)
    if len(p) < 2:
        return float("nan")
    length = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    straight = float(np.linalg.norm(p[-1] - p[0]))
    return length / straight if straight >= 0.01 else float("nan")


def demo_stats(actions, ee_pos) -> dict:
    T = int(len(actions))
    return dict(steps=T, chunks=int(math.ceil(T / CHUNK)), static_frac=static_fraction(actions),
                path_len=float(np.linalg.norm(np.diff(np.asarray(ee_pos, np.float64), axis=0), axis=1).sum())
                if len(ee_pos) > 1 else 0.0, path_ratio=path_ratio(ee_pos))


def _med(xs):
    a = np.asarray([x for x in xs if x is not None and np.isfinite(x)], np.float64)
    return float(np.median(a)) if len(a) else None


def compare(red: list, clean: list, n_base: int = None) -> dict:
    """red / clean: [dict(demo_stats, seed)]. Median of each side and redundant / clean ratios (of medians), plus the
    median per-pair step ratio for demos sharing a prefix source (seed % n_base)."""
    out = dict(n_redundant=len(red), n_clean=len(clean))
    for k in ("steps", "chunks", "static_frac", "path_len", "path_ratio"):
        r, c = _med([d[k] for d in red]), _med([d[k] for d in clean])
        out[f"{k}_redundant"], out[f"{k}_clean"] = r, c
        if k in ("steps", "chunks", "path_len", "path_ratio"):
            out[f"{k}_ratio"] = (r / c) if (r is not None and c) else None
    if n_base:
        cl = {}
        for d in clean:
            if d.get("seed") is not None:
                cl.setdefault(int(d["seed"]) % n_base, []).append(d["steps"])
        pr = [d["steps"] / np.median(cl[int(d["seed"]) % n_base]) for d in red
              if d.get("seed") is not None and int(d["seed"]) % n_base in cl]
        out["paired_steps_ratio"] = _med(pr)
        out["n_pairs"] = len(pr)
    return out


def plan_summary(plan_task: dict) -> dict:
    """Injections / speed factors / outcome from one OUT/<type>/plans/<task>.json."""
    ok = [d for d in plan_task.get("demos", []) if d.get("success")]
    inj_n, inj_steps, speed = Counter(), Counter(), {}
    ambiguous = 0
    for d in ok:
        for i in d.get("injections", []):
            inj_n[i["kind"]] += 1
            inj_steps[i["kind"]] += int(i["t1"]) - int(i["t0"])
        for c in d.get("calls", []):
            speed.setdefault(c["tag"], []).append(float(c.get("f", 1.0)))
        ambiguous += int(d.get("ambiguous", 0))
    fails = Counter((d.get("failure") or "upstream check").split(":")[0] for d in plan_task.get("demos", [])
                    if not d.get("success"))
    return dict(n_success=plan_task.get("n_success"), attempts=plan_task.get("attempts"),
                complete=plan_task.get("complete"), failures=dict(fails),
                injections={k: dict(n=inj_n[k], steps=inj_steps[k],
                                    per_demo=inj_n[k] / max(len(ok), 1)) for k in sorted(inj_n)},
                speed_factors={t: dict(n=len(v), mean=float(np.mean(v)), counts=dict(Counter(v)))
                               for t, v in sorted(speed.items())},
                ambiguous_calls=ambiguous,
                prefix_steps_median=_med([d.get("prefix_steps") for d in ok]),
                prefix_redundancy=plan_task.get("prefix_redundancy"),
                prefix_failures=plan_task.get("prefix_failures"),
                prefix_steps_warped_median=_med([d.get("prefix_steps_warped") for d in ok]),
                prefix_speed_factors=dict(Counter(float((d.get("prefix") or {}).get("f", 1.0)) for d in ok
                                                  if d.get("prefix"))),
                n_base_demos=plan_task.get("n_base_demos"))


# ------------------------------------------------------------------------------------------------ HDF5 (server)
def read_file(hdf5) -> list:
    import h5py
    out = []
    with h5py.File(hdf5, "r") as f:
        for k in sorted((k for k in f["data"].keys() if k.startswith("demo_")), key=lambda k: int(k[5:])):
            g = f[f"data/{k}"]
            d = demo_stats(np.asarray(g["actions"]), np.asarray(g["obs/ee_pos"]))
            d.update(demo_key=k, seed=int(g.attrs["seed"]) if "seed" in g.attrs else None)
            out.append(d)
    return out


# ------------------------------------------------------------------------------------------------ Stage 0 (GPU)
def stage0_k(args, records_by_kind):
    """{(kind, task stem): [K per demo]} with the frozen Stage 0 HSMM (k10_eta_check.build_policy / k9_gate_a)."""
    import importlib.util
    import torch
    from ksp.eval import libero_rollout as lr
    from ksp.eval import prompt_transforms as pt
    from ksp9.imagesrc import map_path, swap_rgb_source
    spec = importlib.util.spec_from_file_location("k10_eta_check_for_lg", REPO / "tools/ksp10/k10_eta_check.py")
    eta = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eta)
    ga = eta._load_gate_a()
    device = torch.device(args.device)
    policy, cfg, _, _ = eta.build_policy(Path(args.stage0_checkpoint), args.config, device)
    enc = policy.obs_encoder
    out = {}
    with torch.no_grad():
        for (kind, stem), (rec, roles, root) in records_by_kind.items():
            rec = dict(rec, episodes=sorted(rec["episodes"], key=lambda e: int(e["demo_key"][5:])))
            ps = lr.PromptSource(rec, cfg.shape_meta, roles=roles, cache_dir=Path(args.out) / "cache_stage0",
                                 time_protocol="r1_post_action")
            if root:
                frm, to = root.split("=", 1)
                rm = dict({"from": frm, "to": to})
                swap_rgb_source(ps.view, [ps.sampler], rm, "_256")
                ps.mask_path = map_path(ps.hdf5_path, rm)
            ks = []
            for i in range(ps.n_prompts):
                cp = pt.chunk_identity(ps.raw_actions(i))
                W, Wp = ga.demo_world(policy, ps, i, cp.frames, args.mask_key, device, args.world_key)
                ks.append(int(enc.events(W, Wp, stochastic=False)["K_hard"]))
            ps.close()
            out[(kind, stem)] = ks
    return out


def k_agreement(k_red, k_clean) -> dict:
    if not k_red or not k_clean:
        return dict(agreement=None)
    mode = Counter(k_clean).most_common(1)[0][0]
    return dict(clean_K_mode=int(mode), clean_K=dict(Counter(k_clean)), redundant_K=dict(Counter(k_red)),
                agreement=float(np.mean([k == mode for k in k_red])))


# ------------------------------------------------------------------------------------------------ report
def _f(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def report_md(audit: dict) -> str:
    L = ["# LIBERO-Gen redundancy audit", "", f"gen_root: `{audit['gen_root']}`", ""]
    for rtype, tasks in audit["types"].items():
        L += [f"## {rtype}", "",
              "| task | ok/att (prefix fail) | steps red/clean (ratio, paired) | static red/clean | path ratio red/clean | "
              "injections (n, steps) | speed f by tag | K agree |", "|---|---|---|---|---|---|---|---|"]
        for stem, t in tasks.items():
            c, p = t.get("compare", {}), t.get("plan", {})
            inj = "; ".join(f"{k} {v['n']}/{v['steps']}" for k, v in (p.get("injections") or {}).items()) or "-"
            spd = "; ".join(f"{k} {v['mean']:.2f}" for k, v in (p.get("speed_factors") or {}).items()
                            if rtype in ("speed", "mixed")) or "-"
            L.append(f"| {stem[:48]} | {p.get('n_success')}/{p.get('attempts')} ({p.get('prefix_failures')}) | {_f(c.get('steps_redundant'), 0)}/"
                     f"{_f(c.get('steps_clean'), 0)} ({_f(c.get('steps_ratio'))}, {_f(c.get('paired_steps_ratio'))}) | "
                     f"{_f(c.get('static_frac_redundant'))}/{_f(c.get('static_frac_clean'))} | "
                     f"{_f(c.get('path_ratio_redundant'))}/{_f(c.get('path_ratio_clean'))} | {inj} | {spd} | "
                     f"{_f((t.get('stage0') or {}).get('agreement'))} |")
        L.append("")
    L.append("Notes: steps / chunks include the actions_from prefix (Chain first sub-task, replayed teleop). With "
             "--prefix-redundancy on, pause / speed / mixed also warp that prefix (prefix_pause / prefix_speed "
             "injections; plan `prefix`, `prefix_steps_warped`); hesitate / detour / regrasp act on the scripted "
             "stages only.")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen-root", type=Path, required=True)
    ap.add_argument("--clean-manifests", required=True)
    ap.add_argument("--types", default=",".join(TYPES))
    ap.add_argument("--out", type=Path, help="default: --gen-root")
    ap.add_argument("--stage0-checkpoint", type=Path)
    ap.add_argument("--bpp-root", type=Path)
    ap.add_argument("--config", default="ksp10_E_full")
    ap.add_argument("--image-root-redundant", help="OUT=OUT_256 (render256 --files output)")
    ap.add_argument("--image-root-clean", help="$DATA=$DATA256")
    ap.add_argument("--mask-key", default="agentview_robot_mask")
    ap.add_argument("--world-key", default="agentview_world_256")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)
    args.out = args.out or args.gen_root
    clean = {}
    for p in sorted(glob.glob(args.clean_manifests)):
        rec = json.loads(Path(p).read_text())
        clean[Path(rec.get("canonical_path") or rec["canonical"]["path"]).name] = rec
    clean_stats = {}
    audit = dict(gen_root=str(args.gen_root), types={})
    s0_jobs = {}
    for rtype in [t for t in args.types.split(",") if t]:
        tdir = args.gen_root / rtype
        audit["types"][rtype] = {}
        for h in sorted((tdir / "datasets").glob("*/*_demo.hdf5")):
            stem = h.name[:-len("_demo.hdf5")]
            plan_p = tdir / "plans" / f"{stem}.json"
            plan_task = json.loads(plan_p.read_text()) if plan_p.exists() else {}
            t = dict(plan=plan_summary(plan_task) if plan_task else {})
            red = read_file(h)
            if h.name in clean:
                cpath = clean[h.name].get("canonical_path") or clean[h.name]["canonical"]["path"]
                if h.name not in clean_stats:
                    clean_stats[h.name] = read_file(cpath)
                t["compare"] = compare(red, clean_stats[h.name], plan_task.get("n_base_demos"))
                s0_jobs[("clean", h.name)] = (clean[h.name], ["test"], args.image_root_clean)
                man = tdir / "manifests" / h.name.replace(".hdf5", ".manifest.json")
                if man.exists():
                    s0_jobs[(rtype, h.name)] = (json.loads(man.read_text()), ["train"], args.image_root_redundant)
            else:
                t["compare"] = compare(red, [])
            audit["types"][rtype][stem] = t
    if args.stage0_checkpoint:
        if not args.bpp_root:
            raise SystemExit("--stage0-checkpoint needs --bpp-root")
        for p in (args.bpp_root, args.bpp_root / "deps/LIBERO"):
            if str(p) not in sys.path:
                sys.path.append(str(p))
        from omegaconf import OmegaConf
        OmegaConf.register_new_resolver("eval", eval, replace=True)
        ks = stage0_k(args, s0_jobs)
        for rtype, tasks in audit["types"].items():
            for stem, t in tasks.items():
                name = f"{stem}_demo.hdf5"
                t["stage0"] = k_agreement(ks.get((rtype, name)), ks.get(("clean", name)))
        audit["stage0_checkpoint"] = str(args.stage0_checkpoint)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "audit.json").write_text(json.dumps(audit, indent=1, default=float))
    (args.out / "audit.md").write_text(report_md(audit))
    print(f"-> {args.out / 'audit.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
