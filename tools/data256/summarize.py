#!/usr/bin/env python3
"""data256: aggregate the per-job results of render256.py into one JSON + markdown tables (for data256_report.md).
usage: summarize.py --out-root OUT [--stage r1] --json SUMMARY.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def q(v, qs=(0, 1, 5, 25, 50, 75, 95, 100)):
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    return {f"p{p}": round(float(np.percentile(v, p)), 4) for p in qs} if len(v) else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=Path("/data/guanchenhao/ts_bpp/data/canonical_256"))
    ap.add_argument("--stage", default="r1")
    ap.add_argument("--json", type=Path, required=True)
    args = ap.parse_args()
    jobs = json.loads((args.out_root / "_jobs" / f"jobs_{args.stage}.json").read_text())
    ids = {j["id"] for j in jobs}
    res = [json.loads(p.read_text()) for p in (args.out_root / "_results").glob("*.json")]
    res = [r for r in res if r["id"] in ids]
    out = dict(stage=args.stage, jobs_planned=len(jobs), jobs_finished=len(res),
               demos_planned=sum(len(j["demos"]) for j in jobs), frames_planned=sum(sum(j["lengths"]) for j in jobs),
               groups={}, failures=[], job_errors=[])
    for r in res:
        for dk, e in r["failures"].items():
            out["failures"].append(dict(file=r["hdf5"], demo=dk, error=e))
        if r.get("job_error"):
            out["job_errors"].append(dict(file=r["hdf5"], error=r["job_error"]))
    for key in ("chain/test", "combination/test", "chain/train", "combination/train", "all"):
        sel = [r for r in res if key == "all" or f"{r.get('suite')}/{r.get('split')}" == key]
        demos = [d for r in sel for d in r["demos"].values() if "T" in d]
        g = dict(files=len(sel), demos=len(demos), frames=int(sum(d["T"] for d in demos)),
                 bytes=int(sum(r.get("bytes") or 0 for r in sel)),
                 worker_seconds=round(sum(r.get("seconds") or 0 for r in sel), 1),
                 failures=sum(len(r["failures"]) for r in sel),
                 non_post_action_demos=sum(1 for d in demos if not d["post_action_state_mapping"]))
        for cam in ("agentview", "eye_in_hand"):
            g[cam] = dict(
                psnr_median_per_demo=q([d[cam]["psnr_median"] for d in demos]),
                psnr_min_per_demo=q([d[cam]["psnr_min"] for d in demos]),
                frames_psnr_lt30=int(sum(d[cam]["psnr_lt30"] for d in demos)),
                demos_with_psnr_lt30_frames=int(sum(1 for d in demos if d[cam]["psnr_lt30"] > 0)),
                mask_cov_mean_per_demo=q([d[cam]["mask_cov_mean"] for d in demos]),
                mask_cov_max_per_demo=q([d[cam]["mask_cov_max"] for d in demos]),
                mask_cov_min_per_demo=q([d[cam]["mask_cov_min"] for d in demos]),
                mask_zero_frames=int(sum(d[cam]["mask_zero_frames"] for d in demos)))
        out["groups"][key] = g
    worst = sorted(((d["eye_in_hand"]["psnr_min"], d["agentview"]["psnr_min"], r["hdf5"].split("/")[-1], dk)
                    for r in res for dk, d in r["demos"].items() if "T" in d))[:10]
    out["worst_demos_by_eye_in_hand_min_psnr"] = worst
    args.json.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "failures"}, indent=1))


if __name__ == "__main__":
    main()
