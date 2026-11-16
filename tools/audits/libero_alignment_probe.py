#!/usr/bin/env python3
"""Bounded LIBERO state/action replay diagnostics; never writes source datasets.

Use explicit HDF5 and BDDL paths and an existing LIBERO_CONFIG_PATH. Results are
local observations, not proof of a dataset-wide temporal convention or success.
"""

from __future__ import annotations

import sys
from pathlib import Path


import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import xml.etree.ElementTree as ET

sys.dont_write_bytecode = True
import numpy as np


PROPRIO_KEYS = {"ee_pos": "robot0_eef_pos", "joint_states": "robot0_joint_pos",
               "gripper_states": "robot0_gripper_qpos"}
RGB_KEYS = {"agentview_rgb": "agentview_image", "eye_in_hand_rgb": "robot0_eye_in_hand_image"}
DEFAULT_LIBERO_ASSET_MARKER = "/libero/libero/assets/"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def numeric_error(actual, expected):
    actual, expected = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    if actual.shape != expected.shape:
        return {"comparable": False, "actual_shape": list(actual.shape), "expected_shape": list(expected.shape)}
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        return {"comparable": False, "reason": "nonfinite values"}
    delta = actual - expected
    return {"comparable": True, "l2": float(np.linalg.norm(delta)),
            "max_abs": float(np.max(np.abs(delta))) if delta.size else 0.0,
            "mae": float(np.mean(np.abs(delta))) if delta.size else 0.0}


def orientation_error(quaternion_xyzw, axis_angle):
    quat = np.asarray(quaternion_xyzw, dtype=float)
    axis = np.asarray(axis_angle, dtype=float)
    if quat.shape != (4,) or axis.shape != (3,) or not np.isfinite(quat).all() or not np.isfinite(axis).all():
        return {"comparable": False, "reason": "Expected finite quaternion xyzw and raw axis-angle3"}
    norm = np.linalg.norm(quat)
    if norm < 1e-12:
        return {"comparable": False, "reason": "Zero quaternion"}
    angle = np.linalg.norm(axis)
    expected = np.r_[axis * (np.sin(angle / 2) / angle) if angle > 1e-12 else axis / 2, np.cos(angle / 2)]
    dot = np.clip(abs(np.dot(quat / norm, expected)), 0, 1)
    return {"comparable": True, "geodesic_radians": float(2 * np.arccos(dot))}


def compare_observation(raw_obs, saved_obs, rgb=False):
    result = {}
    for saved_key, raw_key in PROPRIO_KEYS.items():
        if saved_key in saved_obs and raw_key in raw_obs:
            result[saved_key] = numeric_error(raw_obs[raw_key], saved_obs[saved_key])
    if "ee_ori" in saved_obs and "robot0_eef_quat" in raw_obs:
        result["ee_ori"] = orientation_error(raw_obs["robot0_eef_quat"], saved_obs["ee_ori"])
    if rgb:
        for saved_key, raw_key in RGB_KEYS.items():
            if saved_key in saved_obs and raw_key in raw_obs:
                result[saved_key] = {
                    "raw": numeric_error(raw_obs[raw_key], saved_obs[saved_key]),
                    "vertical_flip_diagnostic": numeric_error(np.asarray(raw_obs[raw_key])[::-1], saved_obs[saved_key]),
                }
    return result


def snapshot(obs, rgb=False):
    keys = list(PROPRIO_KEYS.values()) + ["robot0_eef_quat"]
    if rgb:
        keys += list(RGB_KEYS.values())
    return {key: np.array(obs[key], copy=True) for key in keys if key in obs}


def parse_indices(text, length):
    indices = []
    for token in text.split(","):
        token = token.strip()
        value = {"mid": length // 2, "last": length - 1}.get(token)
        if value is None:
            value = int(token)
        if not 0 <= value < length:
            raise ValueError(f"Index {token} outside demo length {length}")
        indices.append(value)
    indices = sorted(set(indices))
    if not 1 <= len(indices) <= 8:
        raise ValueError("Choose 1..8 unique anchor indices")
    return indices


def probe_window(wrapper, demo, anchor, steps, settle_steps, rgb=False, action_key="actions"):
    """Caller resets XML/environment before each independently restored window."""
    count = int(demo[action_key].shape[0])
    source_state = np.asarray(demo["states"][anchor], dtype=float)
    if source_state.shape != np.asarray(wrapper.sim.get_state().flatten()).shape:
        raise ValueError("Stored state dimension differs from environment; verify BDDL/XML provenance")
    raw_obs = snapshot(wrapper.regenerate_obs_from_state(source_state), rgb)
    for robot in wrapper.robots:
        robot.controller.update(force=True)
        robot.controller.reset_goal()
    before_settle = wrapper.sim.get_state().flatten().copy()
    saved_cache = {}

    def saved(index):
        if index not in saved_cache:
            keys = list(PROPRIO_KEYS) + ["ee_ori"] + (list(RGB_KEYS) if rgb else [])
            saved_cache[index] = {key: np.asarray(demo["obs"][key][index])
                                  for key in keys if key in demo["obs"]}
        return saved_cache[index]

    def comparisons(obs, index):
        return {str(offset): {"source_index": index + offset,
                              "errors": compare_observation(obs, saved(index + offset), rgb)}
                for offset in (-1, 0, 1) if 0 <= index + offset < count}

    result = {"anchor": anchor, "settle_steps": settle_steps,
              "restore_before_settle_vs_source": comparisons(raw_obs, anchor), "steps": []}
    for _ in range(settle_steps):
        obs, _, _, _ = wrapper.env.step([0, 0, 0, 0, 0, 0, -1])
        raw_obs = snapshot(obs, rgb)
    result["settle_state_displacement"] = numeric_error(wrapper.sim.get_state().flatten(), before_settle)
    result["after_settle_vs_source"] = comparisons(raw_obs, anchor)
    for index in range(anchor, min(anchor + steps, count)):
        action = np.asarray(demo[action_key][index], dtype=float)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError(f"Expected finite raw seven-dimensional action at {index}")
        before = raw_obs
        obs, reward, done, _ = wrapper.env.step(action.tolist())
        raw_obs = snapshot(obs, rgb)
        row = {"action_index": index, "action": action.tolist(),
               "before_vs_source": comparisons(before, index),
               "after_vs_source": comparisons(raw_obs, index),
               "observed_step_reward": float(reward), "observed_step_done": bool(done),
               "observed_effect": {key: numeric_error(raw_obs[key], before[key])
                                   for key in PROPRIO_KEYS.values() if key in before and key in raw_obs}}
        if index + 1 < count:
            actual_state = np.asarray(wrapper.sim.get_state().flatten())
            next_state = np.asarray(demo["states"][index + 1])
            row["replay_vs_next_stored_state"] = numeric_error(actual_state, next_state)
            row["replay_vs_next_stored_state_excluding_time"] = numeric_error(actual_state[1:], next_state[1:])
        result["steps"].append(row)
    return result


def summarize_comparisons(windows):
    values = {}
    for window in windows:
        for row in window["steps"]:
            for timing in ("before_vs_source", "after_vs_source"):
                for offset, comparison in row[timing].items():
                    for field, error in comparison["errors"].items():
                        metric = "geodesic_radians" if field == "ee_ori" else "l2"
                        if error.get("comparable") and metric in error:
                            key = f"{timing}/offset_{offset}/{field}/{metric}"
                            values.setdefault(key, []).append(error[metric])
    return {key: {"count": len(items), "median": float(np.median(items)), "max": float(np.max(items))}
            for key, items in sorted(values.items())}


@contextmanager
def avoid_shared_robosuite_log():
    """Keep the upstream import-time /tmp log from changing a shared file."""
    original = logging.FileHandler.__init__

    def initialize(handler, filename, *args, **kwargs):
        return original(handler, os.devnull if str(filename) == "/tmp/robosuite.log" else filename, *args, **kwargs)

    logging.FileHandler.__init__ = initialize
    try:
        yield
    finally:
        logging.FileHandler.__init__ = original


def load_environment_dependencies(bpp_root):
    config_dir = os.environ.get("LIBERO_CONFIG_PATH")
    if not config_dir or not (Path(config_dir) / "config.yaml").is_file():
        raise RuntimeError("Set LIBERO_CONFIG_PATH to an existing config directory; refusing upstream automatic config creation")
    if not (bpp_root / "behavior_prompting").is_dir() or not (bpp_root / "deps/LIBERO/libero").is_dir():
        raise FileNotFoundError(f"Invalid BPP root: {bpp_root}")
    sys.path[:0] = [str(bpp_root), str(bpp_root / "deps/LIBERO")]
    with avoid_shared_robosuite_log():
        from behavior_prompting.train_network.env.libero.env_wrapper import ControlEnvForRunner
        from libero.libero.utils.utils import postprocess_model_xml
    return ControlEnvForRunner, postprocess_model_xml


def read_environment_metadata(source):
    for owner in (source["data"], source):
        for name in ("env_args", "env_info"):
            if name in owner.attrs:
                value = owner.attrs[name]
                if isinstance(value, bytes):
                    value = value.decode("utf-8")
                parsed = json.loads(value)
                if isinstance(parsed, dict):
                    return parsed.get("env_kwargs", parsed)
    return {}


def asset_marker(value):
    if not value.startswith("/") or not value.endswith("/assets/") or value == "/assets/":
        raise argparse.ArgumentTypeError("Use an explicit project-specific /.../assets/ marker, not /assets/")
    return value


def relocate_libero_assets(xml, assets_root, markers=(DEFAULT_LIBERO_ASSET_MARKER,)):
    """Relocate explicit LIBERO asset paths in memory; keep geometry unchanged."""
    assets_root = Path(assets_root).resolve()
    markers = tuple(asset_marker(value) for value in markers)
    tree = ET.fromstring(xml)
    mappings = []
    for element in tree.iter():
        if element.tag not in {"mesh", "texture"}:
            continue
        old_path = element.get("file")
        marker = next((value for value in markers if old_path and value in old_path), None)
        if marker is None:
            continue
        suffix = old_path.split(marker, 1)[1]
        new_path = (assets_root / suffix).resolve()
        if not new_path.is_relative_to(assets_root):
            raise ValueError(f"LIBERO asset path escapes assets directory: {old_path} -> {new_path}")
        if not new_path.is_file():
            raise FileNotFoundError(f"Relocated LIBERO asset missing: {old_path} -> {new_path}")
        element.set("file", str(new_path))
        mappings.append({"element": element.tag, "marker": marker,
                         "original": old_path, "resolved": str(new_path)})
    return ET.tostring(tree, encoding="unicode"), mappings


def run_probe(args, report):
    import h5py

    source_path = args.hdf5.expanduser().resolve()
    bddl_path = args.bddl.expanduser().resolve()
    if not bddl_path.is_file():
        raise FileNotFoundError(bddl_path)
    report["bddl_sha256"] = hashlib.sha256(bddl_path.read_bytes()).hexdigest()
    with h5py.File(source_path, "r") as source:
        demo = source[f"data/{args.demo}"]
        action_key = "actions" if args.action_rep == "delta" else "abs_actions"
        for name in (action_key, "states"):
            if name not in demo or len(demo[name].shape) != 2 or demo[name].shape[1] > 4096:
                raise ValueError(f"Missing or invalid bounded low-dimensional {name} array")
        length = int(demo[action_key].shape[0])
        if length == 0 or demo["states"].shape[0] != length or "obs" not in demo:
            raise ValueError("Require nonempty actions, equally long states, and obs")
        for key in list(PROPRIO_KEYS) + ["ee_ori"] + (list(RGB_KEYS) if args.rgb else []):
            if key in demo["obs"] and demo["obs"][key].shape[0] != length:
                raise ValueError(f"obs/{key} length differs from actions")
        if not any(key in demo["obs"] for key in PROPRIO_KEYS):
            raise ValueError("No supported proprioception observations found")
        anchors = parse_indices(args.indices, length)
        env_meta = read_environment_metadata(source)
        control_hz = args.control_hz or env_meta.get("control_freq", 20)
        if not 0 < float(control_hz) <= 1000:
            raise ValueError("Invalid control frequency")
        seed = int(demo.attrs.get("seed", args.seed))
        resolution = 128
        if args.rgb:
            shapes = [demo["obs"][key].shape[1:] for key in RGB_KEYS if key in demo["obs"]]
            if not shapes or any(len(shape) != 3 or shape[0] != shape[1] or shape[-1] != 3 or shape[0] > 512 for shape in shapes):
                raise ValueError("RGB probe requires existing square THWC images, at most 512x512")
            if len(set(shapes)) != 1:
                raise ValueError("Camera resolutions differ; explicit per-camera handling needed")
            resolution = shapes[0][0]
        xml = demo.attrs.get("model_file")
        if isinstance(xml, bytes):
            xml = xml.decode("utf-8")
        report["input_contract"] = {
            "demo_length": length, "action_key": action_key, "actions_shape": list(demo[action_key].shape),
            "states_shape": list(demo["states"].shape), "anchors": anchors,
            "effective_seed": seed, "seed_source": "demo_attribute" if "seed" in demo.attrs else "explicit_fallback_unknown_original_seed",
            "control_hz": float(control_hz), "control_hz_source": "cli" if args.control_hz else ("env_metadata" if "control_freq" in env_meta else "declared_20Hz_fallback"),
            "environment_metadata": env_meta,
            "xml_source": "stored_model_file_postprocessed_by_libero" if xml else "current_environment_xml",
            "stored_xml_sha256": hashlib.sha256(xml.encode()).hexdigest() if xml else None,
            "controller_state": "Not serialized. Rebuild environment; update controller and reset goal after state restore.",
            "rgb_comparison": "Native raw image arrays; no resize. Vertical flip is a separately reported diagnostic.",
            "first_frame_and_settling": "State[0] can precede settling while obs[0] follows it in regenerated data. Probe reports pre/post-settle differences without assigning this provenance from source code.",
        }
        bpp_root = args.bpp_root.expanduser().resolve()
        wrapper_class, process_xml = load_environment_dependencies(bpp_root)
        report["input_contract"]["libero_asset_path_remaps"] = []
        report["input_contract"]["libero_asset_markers"] = args.libero_asset_marker
        report["input_contract"]["processed_xml_sha256"] = None
        if xml:
            xml = process_xml(xml, {})
            xml, mappings = relocate_libero_assets(xml, bpp_root / "deps/LIBERO/libero/libero/assets",
                                                   args.libero_asset_marker)
            report["input_contract"]["libero_asset_path_remaps"] = mappings
            report["input_contract"]["processed_xml_sha256"] = hashlib.sha256(xml.encode()).hexdigest()
        env = wrapper_class(
            bddl_file_name=str(bddl_path), control_delta=args.action_rep == "delta",
            control_freq=float(control_hz), robots=env_meta.get("robots", ["Panda"]),
            gripper_types=env_meta.get("gripper_types", "default"),
            initialization_noise=None, has_renderer=False,
            use_camera_obs=args.rgb, has_offscreen_renderer=args.rgb,
            camera_heights=resolution, camera_widths=resolution, ignore_done=True,
        )
        try:
            report["environment_observed"] = {
                "control_freq": float(env.env.control_freq),
                "controllers": [{"type": type(robot.controller).__name__,
                                 "use_delta": bool(robot.controller.use_delta)} for robot in env.robots],
                "note": "Uses BPP default OSC controller; stored custom controller parameters are recorded but not silently substituted.",
            }
            report["windows"] = []
            for anchor in anchors:
                env.seed(seed)
                env.env.reset()
                if xml:
                    env.env.reset_from_xml_string(xml)
                env.sim.reset()
                window = probe_window(env, demo, anchor, args.steps, args.settle_steps, args.rgb, action_key)
                report["windows"].append(window)
                print(f"Probed {args.demo}, anchor {anchor}, {len(window['steps'])} action steps", flush=True)
            report["comparison_summary"] = summarize_comparisons(report["windows"])
            report["summary_scope"] = "Descriptive window comparisons only; overlapping restored windows are not independent trials."
        finally:
            env.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hdf5", type=Path)
    parser.add_argument("--bddl", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--bpp-root", type=Path, default=Path(__file__).resolve().parents[3] / "BPP")
    parser.add_argument("--demo", default="demo_0")
    parser.add_argument("--indices", default="0,1,5,6,mid,last")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--settle-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--control-hz", type=float)
    parser.add_argument("--action-rep", choices=("delta", "absolute"), default="delta")
    parser.add_argument("--rgb", action="store_true")
    parser.add_argument("--libero-asset-marker", action="append", type=asset_marker,
                        default=[DEFAULT_LIBERO_ASSET_MARKER],
                        help="Explicit additional historical LIBERO /.../assets/ marker; repeatable")
    args = parser.parse_args(argv)
    args.libero_asset_marker = list(dict.fromkeys(args.libero_asset_marker))
    if not 1 <= args.steps <= 32 or not 0 <= args.settle_steps <= 20:
        parser.error("Use 1..32 steps per anchor and 0..20 settling steps")
    if args.settle_steps and args.action_rep != "delta":
        parser.error("Dummy settling command is defined only for delta actions")
    source_path, output = args.hdf5.expanduser().resolve(), args.out.expanduser().resolve()
    if output == source_path or output.suffix.lower() != ".json":
        parser.error("Choose a new JSON report outside the source file")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        versions = {}
        for package in ("numpy", "h5py", "robosuite", "mujoco", "mujoco-py", "torch"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = None
        report = {"schema_version": "tsbpp-libero-alignment-probe-1", "started_at_utc": utc_now(),
                  "source_path": str(source_path), "bddl_path": str(args.bddl.expanduser().resolve()),
                  "demo": args.demo, "argv": list(argv) if argv is not None else sys.argv[1:],
                  "libero_asset_markers": args.libero_asset_marker,
                  "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "runtime": {"python": sys.executable, "python_version": platform.python_version(),
                              "packages": versions, "MUJOCO_GL": os.environ.get("MUJOCO_GL"),
                              "LIBERO_CONFIG_PATH": os.environ.get("LIBERO_CONFIG_PATH")},
                  "time_contract_verified": False,
                  "limitations": ["Only observed short windows of one demo; no success-rate or dataset-wide timing claim.",
                                  "Restored MuJoCo state omits historical controller/internal random state; action replay may diverge.",
                                  "Environment XML, controller defaults, seed, rendering version, and settling affect comparisons.",
                                  "Stationary/occluded observations can be ambiguous; compare all offsets and state replay errors.",
                                  "Source stat unchanged is not a content-hash guarantee. Rewards/dones are not used as effect labels."]}
        before = None
        try:
            stat = source_path.stat()
            before = (stat.st_size, stat.st_mtime_ns)
            report["source_stat_before"] = {"size_bytes": before[0], "mtime_ns": before[1]}
            run_probe(args, report)
            report["status"] = "completed_diagnostic_only"
        except Exception as exc:
            report.update(status="error", error=f"{type(exc).__name__}: {exc}")
        finally:
            if before is not None:
                stat = source_path.stat()
                report["source_stat_unchanged"] = before == (stat.st_size, stat.st_mtime_ns)
            report["finished_at_utc"] = utc_now()
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    print(f"{report['status']}: {output}", flush=True)
    return 0 if report["status"] == "completed_diagnostic_only" else 2


if __name__ == "__main__":
    raise SystemExit(main())
