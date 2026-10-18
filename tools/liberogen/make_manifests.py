#!/usr/bin/env python3
"""Converter-style manifests for the LIBERO-Gen redundant demos (brief §2 item 3).

For every type and every generated task file OUT/<type>/datasets/<split>/<task>_demo.hdf5 (128 px, written by the
upstream finalize()), one manifest OUT/<type>/manifests/<task>_demo.manifest.json mirroring the held-out task's
record: status success, verified true, canonical_published true, the held-out task_uid and language,
canonical_path / canonical.{path, bytes, sha256} -> the 128 redundant file, episodes [{demo_key, episode_uid,
role: 'train', length, liberogen_demo_idx, liberogen_type}], selection.{source_demo_count, source_demo_names}, plus a
`liberogen` provenance block (type, plan, per-demo injected segments).

Layout for --image-root (ksp9.imagesrc.map_path: FROM/<rel> -> TO/<rel>): the 128 root is the generator's --run-dir
(e.g. $DATA/data/canonical_redundant) and render256 `plan --files ... --files-root <run-dir> --out-root
<run-dir>_256` (e.g. $DATA/data/canonical_256_redundant) keeps <rel> = <type>/datasets/<split>/<task>_demo.hdf5, so
eval_run.py --image-root $DATA/data/canonical_redundant=$DATA/data/canonical_256_redundant reads the 256 RGB, the
robot masks and the world renders of the same demo. One eval_run call per type (its records must share one
demonstration_data root = OUT/<type>/datasets); use --split train (default prompt roles: train).

usage: make_manifests.py --gen-root OUT --clean-manifests '<held-out manifests glob>' [--types ...] [--no-sha]
"""
from __future__ import annotations

import argparse
import datetime as _dt
import glob
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from redundant_demos import TYPES  # noqa: E402

UID_PREFIX = "liberogen_redundant"


def sha256(path, block=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def read_demos(hdf5) -> list:
    """[(demo_key, length, seed attr or None)] in numeric demo order (h5py; server)."""
    import h5py
    out = []
    with h5py.File(hdf5, "r") as f:
        keys = sorted((k for k in f["data"].keys() if k.startswith("demo_")), key=lambda k: int(k[5:]))
        for k in keys:
            g = f[f"data/{k}"]
            seed = int(g.attrs["seed"]) if "seed" in g.attrs else None
            out.append((k, int(g["actions"].shape[0]), seed))
    return out


def episode_uid(rtype: str, task_uid: str, demo_key: str) -> str:
    """Distinct from every held-out episode uid (the paired eval key is (task_uid, init_index, prompt_episode_uid)).
                                                                                                   # FABLE-REVIEW"""
    return f"{UID_PREFIX}/{rtype}::{task_uid}::{demo_key}"


def build_record(clean: dict, hdf5: str, demos, rtype: str, plan_task: dict = None, sha: str = None,
                 nbytes: int = None, created_utc: str = None) -> dict:
    """Pure: the manifest of one redundant task file. clean = the held-out record of the same task; demos =
    [(demo_key, length, seed)]; plan_task = OUT/<type>/plans/<task>.json (optional; maps seeds to injections)."""
    if not demos:
        raise ValueError(f"{hdf5}: no demos")
    task_uid = clean["task_uid"]
    by_seed = {}
    for d in (plan_task or {}).get("demos", []):
        if d.get("success"):
            by_seed[int(d["env_seed"])] = d
    episodes = []
    for key, length, seed in demos:
        e = dict(demo_key=key, episode_uid=episode_uid(rtype, task_uid, key), role="train", length=int(length),
                 liberogen_type=rtype, liberogen_demo_idx=seed)
        p = by_seed.get(seed) if seed is not None else None
        if p is not None:
            e["liberogen_injections"] = [dict(kind=i["kind"], t0=i["t0"], t1=i["t1"]) for i in p.get("injections", [])]
            e["liberogen_prefix_source_demo"] = p.get("prefix_source_demo")
        episodes.append(e)
    rec = dict(status="success", verified=True, canonical_published=True,
               created_utc=created_utc or _dt.datetime.now(_dt.timezone.utc).isoformat(),
               task_uid=task_uid, split="train",
               scope=f"LIBERO-Gen redundant evaluation prompts ({rtype}); physically executed by the subclassed BPP "
                     f"generator, upstream finalize() HDF5; prompt pool only (not a training source)",
               language=clean.get("language"), language_source=clean.get("language_source"),
               canonical_path=str(hdf5),
               canonical=dict(path=str(hdf5), bytes=nbytes, sha256=sha),
               selection=dict(algorithm="all generated successes (liberogen)", source_demo_count=len(demos),
                              source_demo_names=[d[0] for d in demos], retained_demo_count=len(demos)),
               episodes=episodes,
               liberogen=dict(type=rtype, clean_task_uid=task_uid,
                              clean_canonical_path=clean.get("canonical_path") or clean.get("canonical", {}).get("path"),
                              task_key=(plan_task or {}).get("task_key"),
                              start_demo_idx=(plan_task or {}).get("start_demo_idx"),
                              n_success=(plan_task or {}).get("n_success"),
                              attempts=(plan_task or {}).get("attempts"),
                              complete=(plan_task or {}).get("complete")))
    return rec


def clean_by_stem(paths) -> dict:
    out = {}
    for p in paths:
        rec = json.loads(Path(p).read_text())
        c = Path(rec.get("canonical_path") or rec["canonical"]["path"])
        out[c.name] = rec
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen-root", type=Path, required=True, help="redundant_demos.py --run-dir")
    ap.add_argument("--clean-manifests", required=True, help="held-out converter manifests (glob)")
    ap.add_argument("--types", default=",".join(TYPES))
    ap.add_argument("--out-name", default="manifests", help="OUT/<type>/<out-name>/")
    ap.add_argument("--no-sha", action="store_true", help="skip the canonical SHA-256 (bytes still recorded)")
    args = ap.parse_args(argv)
    clean = clean_by_stem(sorted(glob.glob(args.clean_manifests)))
    if not clean:
        raise SystemExit(f"no clean manifests match {args.clean_manifests}")
    summary = {}
    for rtype in [t for t in args.types.split(",") if t]:
        tdir = args.gen_root / rtype
        files = sorted((tdir / "datasets").glob("*/*_demo.hdf5"))
        made = []
        for h in files:
            if h.name not in clean:
                print(f"[make_manifests] {rtype}: no held-out manifest for {h.name}; skipped", flush=True)
                continue
            plan_p = tdir / "plans" / f"{h.name[:-len('_demo.hdf5')]}.json"
            plan_task = json.loads(plan_p.read_text()) if plan_p.exists() else None
            rec = build_record(clean[h.name], str(h.resolve()), read_demos(h), rtype, plan_task,
                               sha=None if args.no_sha else sha256(h), nbytes=h.stat().st_size)
            out = tdir / args.out_name / h.name.replace(".hdf5", ".manifest.json")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(rec, indent=1))
            made.append(dict(manifest=str(out), demos=len(rec["episodes"])))
        summary[rtype] = made
        print(json.dumps(dict(type=rtype, manifests=len(made), demos=sum(m["demos"] for m in made))), flush=True)
    root256 = str(args.gen_root).rstrip("/") + "_256"
    print(f"eval: --split train --image-root {args.gen_root}={root256} --manifest {args.gen_root}/<type>/"
          f"{args.out_name}/*.manifest.json")
    (args.gen_root / "manifests_summary.json").write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
