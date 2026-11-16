#!/usr/bin/env python3
"""Oracle events of prompt demonstrations (diagnostics only; never a policy input).

For every episode of the given converter manifests: gripper close/open events (from obs/gripper_states
width with hysteresis; command-channel events recorded too), and -- unless --no-sim -- BDDL goal-atom and
execution-stage predicate changes, stage completion steps / stage segments and gripper-object contact onsets
obtained by restoring each saved MuJoCo state (no actions are executed). Output JSON:
    {"schema": "ksp-prompt-oracle-1", "episodes": {episode_uid: record}, "tasks": {task_uid: {...}}}
consumed by tools/ksp/eval_run.py --prompt-oracle and tools/ksp/eval_analyze.py.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "implementation", ROOT, ROOT / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

from ksp.eval import oracle_events as oe  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bpp-root", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, nargs="+", required=True)
    ap.add_argument("--roles", nargs="+", default=["test"], help="episode roles to process")
    ap.add_argument("--out", type=Path, required=True, help="output JSON (must not exist)")
    ap.add_argument("--no-sim", action="store_true", help="gripper events only (h5py, no LIBERO)")
    ap.add_argument("--asset-marker", action="append", default=[])
    ap.add_argument("--reconstruction-seed", type=int, default=0)
    ap.add_argument("--min-stable", type=int, default=5)
    args = ap.parse_args(argv)
    if args.out.exists():
        ap.error("--out exists")
    import h5py
    from ksp.eval import libero_state as ls

    records = [json.loads(p.read_text()) for p in args.manifest]
    dataset_root = {Path(r.get("canonical_path") or r["canonical"]["path"]).parent.parent for r in records}
    if not args.no_sim:
        import tempfile
        import yaml
        tmp = Path(tempfile.mkdtemp(prefix="ksp_oracle_libero_cfg_"))
        lib = args.bpp_root / "deps/LIBERO/libero/libero"
        native = args.bpp_root / "behavior_prompting/train_network/env/libero"
        (tmp / "config.yaml").write_text(yaml.safe_dump(dict(
            benchmark_root=str(lib), assets=str(lib / "assets"), bddl_files=str(native / "bddl_files"),
            init_states=str(native / "init_files"), datasets=str(next(iter(dataset_root))))))
        os.environ["LIBERO_CONFIG_PATH"] = str(tmp)
        os.environ.setdefault("MUJOCO_GL", "egl")
    out = dict(schema="ksp-prompt-oracle-1", created_utc=datetime.now(timezone.utc).isoformat(),
               command=sys.argv, no_sim=args.no_sim, roles=args.roles, episodes={}, tasks={})
    for rec in records:
        hdf5 = Path(rec.get("canonical_path") or rec["canonical"]["path"])
        bddl = args.bpp_root / "behavior_prompting/train_network/env/libero/bddl_files" / hdf5.parent.name / hdf5.name.replace("_demo.hdf5", ".bddl")
        stages = ls.load_execution_steps(bddl) or []
        out["tasks"][rec["task_uid"]] = dict(canonical=str(hdf5), bddl=str(bddl), stages=stages)
        episodes = sorted([e for e in rec["episodes"] if e["role"] in args.roles], key=lambda e: int(e["demo_key"][5:]))
        for e in episodes:
            if args.no_sim:
                with h5py.File(hdf5, "r") as f:
                    d = f[f"data/{e['demo_key']}"]
                    actions = np.asarray(d["actions"])
                    grip = np.asarray(d["obs/gripper_states"]) if "obs/gripper_states" in d else None
                r = oe.build_prompt_oracle(n_frames=len(actions), gripper_qpos=grip, gripper_command=actions[:, -1],
                                           min_stable=args.min_stable)
            else:
                r = oe.replay_demo_oracle(hdf5, e["demo_key"], bpp_root=args.bpp_root, bddl_path=bddl, stages=stages,
                                          asset_markers=args.asset_marker, reconstruction_seed=args.reconstruction_seed)
            if r["n_frames"] != int(e["length"]):
                raise ValueError(f"{e['episode_uid']}: {r['n_frames']} frames != manifest length {e['length']}")
            r.update(task_uid=rec["task_uid"], demo_key=e["demo_key"], episode_uid=e["episode_uid"], role=e["role"])
            out["episodes"][e["episode_uid"]] = r
            print(json.dumps(dict(episode=e["episode_uid"], n_chunks=r["n_chunks"], events=len(r["event_steps"]),
                                  stage_completion=r.get("stage_completion_steps"))), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
