#!/usr/bin/env python3
"""Publish generated KSP raw files as canonical HDF5 + manifests + R1 time sidecar.

For every task summary under <gen-dir>/logs/<ec|b2_detour>/ with a raw file:
  <canonical-root>/ksp_generated/<ec|b2_detour>/<natural relative_path>(.manifest.json)
then one generated post-action time sidecar bundle (new --sidecar-out directory) and
<gen-dir>/publication_<mode>.json listing every manifest (path + SHA256), episode counts,
the sidecar manifest SHA and bytes. Re-running skips already published tasks whose
manifest records the same raw SHA256.

EC episodes default to the recovery span (first supervised action = first planner action
after the perturbation); --ec-span full keeps the whole episode.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "implementation"))

from ksp.datagen.publish import publish_task  # noqa: E402
from ksp.datagen.runner import KIND_DIRS, utc, write_json_atomic  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gen-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("ec", "b2"), required=True)
    parser.add_argument("--canonical-root", type=Path, required=True)
    parser.add_argument("--sidecar-out", type=Path, required=True, help="NEW directory for the time sidecar")
    parser.add_argument("--ec-span", choices=("recovery", "full"), default="recovery")
    parser.add_argument("--allow-partial", action="store_true", help="Also publish tasks with fewer demos than requested")
    parser.add_argument("--delete-raw-after-publish", action="store_true")
    args = parser.parse_args(argv)
    from ksp.datagen.generated_time_contract import GeneratedPostActionContract, write_generated_time_bundle
    logs = args.gen_dir / "logs" / KIND_DIRS[args.mode]
    summaries = sorted(logs.rglob("*.summary.json"))
    if not summaries:
        raise SystemExit(f"No task summaries under {logs}")
    published, skipped, items = [], [], []
    for path in summaries:
        summary = json.loads(path.read_text())
        if not summary.get("raw_path") or summary.get("status") not in ("complete", "partial"):
            skipped.append({"summary": str(path), "status": summary.get("status")})
            continue
        if summary["status"] == "partial" and not args.allow_partial:
            skipped.append({"summary": str(path), "status": "partial"})
            continue
        out = args.canonical_root / "ksp_generated" / KIND_DIRS[args.mode] / summary["relative_path"]
        manifest_path = Path(str(out) + ".manifest.json")
        if manifest_path.exists():
            record = json.loads(manifest_path.read_text())
            if record.get("ksp_source_raw", {}).get("sha256") != summary.get("raw_sha256"):
                raise SystemExit(f"Existing canonical differs from this raw file: {manifest_path}")
            result = {"manifest_path": str(manifest_path.resolve()), "record": record}
        else:
            result = publish_task(summary, canonical_root=args.canonical_root, ec_span_mode=args.ec_span)
        record = result["record"]
        published.append({"task_uid": record["task_uid"], "manifest_path": result["manifest_path"],
                          "manifest_sha256": hashlib.sha256(Path(result["manifest_path"]).read_bytes()).hexdigest(),
                          "canonical_path": record["canonical_path"], "bytes": record["output_bytes"],
                          "episodes": len(record["episodes"])})
        for e in record["episodes"]:
            items.append({"episode_uid": e["episode_uid"], "task_uid": record["task_uid"], "demo_key": e["demo_key"],
                          "role": e["role"], "length": e["length"], "canonical_path": record["canonical_path"],
                          "manifest_path": result["manifest_path"], "ksp_data_kind": e["ksp_data_kind"]})
        if args.delete_raw_after_publish and Path(summary["raw_path"]).exists():
            Path(summary["raw_path"]).unlink()
    sidecar = write_generated_time_bundle(items, args.sidecar_out)
    sidecar_path = args.sidecar_out / "manifest.json"
    sidecar_sha = hashlib.sha256(sidecar_path.read_bytes()).hexdigest()
    GeneratedPostActionContract(sidecar_path, expected_sha256=sidecar_sha)  # self-check
    kinds = {}
    for item in items:
        kinds[item["ksp_data_kind"]] = kinds.get(item["ksp_data_kind"], 0) + 1
    index = {"created_utc": utc(), "mode": args.mode, "ec_span": args.ec_span if args.mode == "ec" else None,
             "tasks": len(published), "episodes": len(items), "episodes_by_kind": kinds,
             "canonical_bytes": sum(p["bytes"] for p in published), "manifests": published, "skipped": skipped,
             "time_sidecar": {"manifest": str(sidecar_path.resolve()), "sha256": sidecar_sha,
                              "query_count": sidecar["query_count"]}}
    write_json_atomic(args.gen_dir / f"publication_{args.mode}.json", index)
    print(json.dumps({k: index[k] for k in ("tasks", "episodes", "episodes_by_kind", "canonical_bytes")}
                     | {"time_sidecar_sha256": sidecar_sha}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
