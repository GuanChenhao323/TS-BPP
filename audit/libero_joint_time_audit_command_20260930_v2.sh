/data/guanchenhao/envs/bpp-cu128/bin/python -B - /data/guanchenhao/ts_bpp/data/libero_gen_spatial_combination_hdf5/demonstration_data/libero_spatial_selected_combinations_inverse_view/pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_in_the_black_bowl_next_to_the_ramekin_demo.hdf5 /data/guanchenhao/ts_bpp/data/libero_gen_goal_chain_hdf5/demonstration_data/libero_goal_chain_firststep_view/open_the_top_drawer_demo.hdf5 /data/guanchenhao/ts_bpp/data/libero_gen_goal_chain_hdf5/demonstration_data/libero_goal_chain_selected_inverse_view/open_the_top_drawer_and_put_the_bowl_inside_demo.hdf5 --out - <<'AUDITPY'
"""Read only Panda joint/state timing diagnostics; imports no simulator or renderer.

Offset convention: obs/joint_states[t] is compared with states[t + offset, 1:8].
The XML and state width are checked for every demo before using that slice.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import h5py
import numpy as np


OFFSETS = (-2, -1, 0, 1, 2)
THRESHOLDS = (1e-6, 1e-4, 1e-3)


def verify_state_layout(xml: str, state_width: int) -> dict:
    """Check the actual XML, not an assumed robot name or state dimension."""
    root = ET.fromstring(xml)
    if root.find(".//include") is not None:
        raise ValueError("Unresolved XML include; qpos layout cannot be verified")
    world = root.find("worldbody")
    if world is None:
        raise ValueError("XML has no worldbody")
    joints = [e for e in world.iter() if e.tag in ("joint", "freejoint")]
    expected = [f"robot0_joint{i}" for i in range(1, 8)]
    if [e.get("name") for e in joints[:7]] != expected:
        raise ValueError("First seven XML joints are not ordered Panda arm joints")
    # MuJoCo's built-in joint type is hinge. Missing types are safe only when
    # no defaults class can override that type; refuse other inheritance.
    if any(e.get("type", "hinge") != "hinge" for e in root.findall(".//default/joint")):
        raise ValueError("Non-hinge defaults require an explicit class resolver")
    types = ["free" if e.tag == "freejoint" else e.get("type", "hinge") for e in joints]
    if types[:7] != ["hinge"] * 7:
        raise ValueError("Arm joints are not hinges")
    widths = {"hinge": (1, 1), "slide": (1, 1), "ball": (4, 3), "free": (7, 6)}
    nq = sum(widths[t][0] for t in types)
    nv = sum(widths[t][1] for t in types)
    if state_width != 1 + nq + nv:
        raise ValueError(f"State width {state_width} differs from 1+nq+nv={1+nq+nv}")
    return {"arm_joint_names": expected, "qpos_indices": list(range(7)),
            "flattened_indices": list(range(1, 8)), "nq": nq, "nv": nv,
            "joint_type_defaults_checked": True,
            "xml_sha256": hashlib.sha256(xml.encode()).hexdigest()}


def offset_errors(obs: np.ndarray, qpos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if obs.shape != qpos.shape or obs.ndim != 2 or obs.shape[1] != 7:
        raise ValueError("Expected matching (T, 7) joint arrays")
    if len(obs) < 5 or not np.isfinite(obs).all() or not np.isfinite(qpos).all():
        raise ValueError("Need at least five finite frames")
    indices = np.arange(2, len(obs) - 2)
    errors = np.stack([np.sqrt(np.mean((obs[indices] - qpos[indices + k]) ** 2, axis=1))
                       for k in OFFSETS], axis=1)
    # Same motion mask for all offsets: every adjacent state pair inside the
    # five-candidate window must move by more than the chosen RMS threshold.
    delta = np.sqrt(np.mean(np.diff(qpos, axis=0) ** 2, axis=1))
    motion = np.min(np.stack([delta[indices + k] for k in (-2, -1, 0, 1)]), axis=0)
    return indices, motion, errors


def summarize(errors: np.ndarray) -> dict:
    if not len(errors):
        return {"frames": 0, "best_offset": None, "offsets": {}}
    rmse = np.sqrt(np.mean(errors ** 2, axis=0))
    order = np.argsort(rmse)
    margin = float(rmse[order[1]] - rmse[order[0]])
    # A numerical tie is explicitly unresolved; no arbitrary argmin label.
    best = int(OFFSETS[order[0]]) if margin > 1e-12 else None
    return {"frames": len(errors), "best_offset": best,
            "best_second_rmse_margin_rad": margin,
            "offsets": {str(k): {"rmse_rad": float(rmse[i]),
                                  "median_frame_rms_rad": float(np.median(errors[:, i])),
                                  "p95_frame_rms_rad": float(np.quantile(errors[:, i], 0.95))}
                        for i, k in enumerate(OFFSETS)}}


def audit_file(path: Path) -> tuple[dict, dict[float, list[np.ndarray]]]:
    path = path.resolve(strict=True)
    before = path.stat()
    result = {"path": str(path), "bytes": before.st_size,
              "mtime_ns": before.st_mtime_ns, "demos": [], "thresholds": {}}
    pooled = {v: [] for v in THRESHOLDS}
    with h5py.File(path, "r") as handle:
        demos = sorted((k for k in handle["data"] if k.startswith("demo_")),
                       key=lambda k: int(k.removeprefix("demo_")))
        for name in demos:
            group = handle["data"][name]
            xml = group.attrs["model_file"]
            if isinstance(xml, bytes):
                xml = xml.decode()
            layout = verify_state_layout(xml, group["states"].shape[1])
            # HDF5 reads only these low-dimensional columns; no RGB/depth read.
            qpos = np.asarray(group["states"][:, 1:8], dtype=np.float64)
            obs = np.asarray(group["obs/joint_states"][:], dtype=np.float64)
            clock = np.asarray(group["states"][:, 0], dtype=np.float64)
            indices, motion, errors = offset_errors(obs, qpos)
            demo = {"demo": name, "frames": len(obs), "layout": layout,
                    "joint_dtype": str(group["obs/joint_states"].dtype),
                    "state_dtype": str(group["states"].dtype),
                    "common_candidate_frames": len(indices), "thresholds": {},
                    "state_dt_min_median_max": [float(np.min(np.diff(clock))),
                                                float(np.median(np.diff(clock))),
                                                float(np.max(np.diff(clock)))],
                    "first_frame_same_index_rms_rad": float(np.sqrt(np.mean((obs[0] - qpos[0]) ** 2)))}
            for threshold in THRESHOLDS:
                selected = errors[motion > threshold]
                demo["thresholds"][str(threshold)] = summarize(selected)
                pooled[threshold].append(selected)
            result["demos"].append(demo)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError("Input size/mtime changed during audit")
    result["source_size_mtime_unchanged"] = True
    result["demo_count"] = len(result["demos"])
    result["total_frames"] = sum(d["frames"] for d in result["demos"])
    result["common_candidate_frames"] = sum(d["common_candidate_frames"] for d in result["demos"])
    for threshold in THRESHOLDS:
        summary = summarize(np.concatenate(pooled[threshold]))
        summary["per_demo_best_offset_counts"] = dict(Counter(
            str(d["thresholds"][str(threshold)]["best_offset"]) for d in result["demos"]))
        result["thresholds"][str(threshold)] = summary
    return result, pooled


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hdf5", nargs="+", type=Path)
    parser.add_argument("--out", default="-", help="Exclusive new JSON, or '-' for stdout")
    args = parser.parse_args()
    if args.out != "-" and Path(args.out).exists():
        parser.error("Output already exists")
    result = {"started_utc": datetime.now(timezone.utc).isoformat(),
              "argv": sys.argv, "python": sys.executable,
              "versions": {n: importlib.metadata.version(n) for n in ("numpy", "h5py", "robosuite", "mujoco")},
              "method": {"offset_convention": "obs_joint[t] versus states_qpos[t+offset]",
                         "offsets": list(OFFSETS), "thresholds_rad": list(THRESHOLDS),
                         "motion_filter": "minimum RMS joint displacement of all four adjacent pairs in q[t-2:t+3] > threshold",
                         "units": "radians; RMS over seven Panda arm joints",
                         "common_t": "2 through T-3 inclusive; first and last two observations excluded",
                         "rmse": "sqrt(mean squared joint error over all selected frames and joints)",
                         "median": "median per-frame RMS over seven joints",
                         "no_simulator_import_no_rgb_read": True},
              "limitations": ["Only listed files and joint_states field; no action/image timing correction established",
                              "No simulator replay; source-side producer versions not independently known",
                              "Controller sensor lag and serialization offset are not distinguished",
                              "Frame statistics are descriptive; trajectories and frames are not independent trials"],
              "files": [], "pooled": {}}
    global_pool = {v: [] for v in THRESHOLDS}
    for path in args.hdf5:
        file_result, arrays = audit_file(path)
        result["files"].append(file_result)
        for threshold in THRESHOLDS:
            global_pool[threshold].extend(arrays[threshold])
    for threshold in THRESHOLDS:
        summary = summarize(np.concatenate(global_pool[threshold]))
        summary["per_demo_best_offset_counts"] = dict(Counter(
            str(d["thresholds"][str(threshold)]["best_offset"])
            for f in result["files"] for d in f["demos"]))
        result["pooled"][str(threshold)] = summary
    result["completed_utc"] = datetime.now(timezone.utc).isoformat()
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.out == "-":
        print(text, end="")
    else:
        with Path(args.out).open("x") as output:
            output.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

AUDITPY
