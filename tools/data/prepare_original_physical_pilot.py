"""Offline physical-reference audit of original LIBERO post-action demonstrations.

Reconstructs saved states without stepping a controller or reading RGB payloads.
The result is a P diagnostic sidecar, not a policy input or an approved trainer
registration. Source observation/action time conventions remain explicit.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import importlib.metadata
import inspect
import json
import platform

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import yaml

from tools.data.collect_libero_recovery import Protocol, select_source, sha256, validate_stages
from tools.audits.libero_alignment_probe import load_environment_dependencies, relocate_libero_assets
from tools.data.privileged_recovery_supervision import build_privileged_recovery_targets


def source_time_mapping(states, joints, *, tolerance=1e-9):
    """Validate the saved post-action convention on every available row."""
    if (states.ndim != 2 or states.shape[1] < 8 or joints.shape != (len(states), 7)
            or len(states) < 3 or not np.isfinite(states).all()
            or not np.isfinite(joints).all()):
        raise ValueError("Require finite equally long original states and seven joints")
    if not np.allclose(np.diff(states[:, 0]), 0.05, atol=1e-8, rtol=0):
        raise ValueError("Original simulator clock must advance at 20 Hz")
    error = np.max(np.abs(joints[:-1] - states[1:, 1:8]))
    if error > tolerance:
        raise ValueError("Original observations do not match next saved joint state")
    return np.arange(len(states) - 1), np.arange(1, len(states)), float(error)


def preclosure_reference(actions, query_count):
    """Use the actual first close command for a baseline, never an effect label."""
    if (actions.ndim != 2 or actions.shape[1] != 7
            or not np.isfinite(actions).all()
            or query_count != len(actions) - 1):
        raise ValueError("Require finite original seven-dimensional action commands")
    close = np.flatnonzero(actions[:, -1] > 0)
    if not len(close) or not 0 < close[0] <= query_count:
        raise ValueError("Require an observed pre-closure source observation")
    return int(close[0] - 1), int(close[0])


def validate_task_binding(metadata, goal_state, object_name, place_site):
    """Bind physical labels to the native task, not independently chosen sites."""
    if object_name != "cream_cheese_1":
        raise ValueError("This pilot audits native bilateral cream-cheese contact only")
    expected = ["Grasp " + object_name, "Place " + object_name + " " + place_site]
    if validate_stages(metadata) != expected:
        raise ValueError("Selected physical object/site differs from native execution steps")
    if goal_state != [["on", object_name, place_site]]:
        raise ValueError("This pilot requires the exact single native On goal")


def proprioception_error(actual, expected):
    """Reject nonfinite or broadcastable mismatches before comparing a state."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    if (actual.shape != expected.shape or not np.isfinite(actual).all()
            or not np.isfinite(expected).all()):
        raise ValueError("Restored/source proprioception must have equal finite shapes")
    return float(np.max(np.abs(actual - expected)))


def cached_euler_position(model, data, site_id, scratch):
    """Recover pre-integration geometry without altering the saved state."""
    if model.opt.integrator != mujoco.mjtIntegrator.mjINT_EULER:
        raise ValueError("Require native Euler for inverse position integration")
    before = np.r_[data.qpos, data.qvel, data.time]
    scratch.qpos[:] = data.qpos
    mujoco.mj_integratePos(model, scratch.qpos, data.qvel, -float(model.opt.timestep))
    mujoco.mj_kinematics(model, scratch)
    if not np.array_equal(before, np.r_[data.qpos, data.qvel, data.time]):
        raise ValueError("Scratch kinematics altered the current saved integration state")
    return scratch.site_xpos[site_id].copy()


def reconstruct(env, states, observations, object_name, place_site):
    """Read saved-state physics and verify the native mixed-time proprioception.

    Native Euler stepping returns current joints but pre-integration derived
    Cartesian poses. Verify that cached pose through native inverse position
    integration in scratch data; physical references stay at the saved state.
    """
    n = len(states) - 1
    arrays = {k: [] for k in ("object_pose", "eef_pos", "grasp_contact",
                              "left_finger_contact", "right_finger_contact",
                              "task_goal", "place_predicate")}
    max_errors = {k: 0.0 for k in ("ee_pos_cached", "ee_pos_current", "joint_states", "gripper_states")}
    raw_names = {"joint_states": "robot0_joint_pos",
                 "gripper_states": "robot0_gripper_qpos"}
    model = env.sim.model._model
    if model.opt.integrator != mujoco.mjtIntegrator.mjINT_EULER:
        raise ValueError("This source diagnostic requires verified native Euler integration")
    cached_dt = float(model.opt.timestep)
    if not 0 < cached_dt < 0.05 or not np.isclose(0.05 / cached_dt, round(0.05 / cached_dt)):
        raise ValueError("Native physics clock must divide the 20 Hz source clock")
    scratch = mujoco.MjData(model)
    eef_site = env.env.robots[0].eef_site_id
    clock_diagnostics = {"integrator": int(model.opt.integrator),
                         "physics_step_seconds": cached_dt,
                         "cached_eef_errors_m": [], "current_eef_errors_m": [],
                         "scratch_saved_state_unchanged": True}
    gripper = env.env.robots[0].gripper
    obj = env.env.get_object(object_name)
    for i in range(n):
        raw = env.regenerate_obs_from_state(states[i + 1])
        for name, raw_name in raw_names.items():
            error = proprioception_error(raw[raw_name], observations[name][i])
            max_errors[name] = max(max_errors[name], error)
            if error > 1e-8:
                raise ValueError("Restored proprioception/source mismatch: " + name)
        cached_pos = cached_euler_position(model, env.sim.data, eef_site, scratch)
        cached_error = proprioception_error(cached_pos, observations["ee_pos"][i])
        current_error = proprioception_error(raw["robot0_eef_pos"], observations["ee_pos"][i])
        clock_diagnostics["cached_eef_errors_m"].append(cached_error)
        clock_diagnostics["current_eef_errors_m"].append(current_error)
        max_errors["ee_pos_cached"] = max(max_errors["ee_pos_cached"], cached_error)
        max_errors["ee_pos_current"] = max(max_errors["ee_pos_current"], current_error)
        if cached_error > 1e-8:
            raise ValueError("Native cached Euler pose/source mismatch: ee_pos")
        position = np.asarray(env.sim.data.body_xpos[env.env.obj_body_id[object_name]]).copy()
        quat = np.asarray(env.sim.data.body_xquat[env.env.obj_body_id[object_name]]).copy()
        arrays["object_pose"].append(np.r_[position, quat[[1, 2, 3, 0]]])
        arrays["eef_pos"].append(np.asarray(raw["robot0_eef_pos"]).copy())
        arrays["left_finger_contact"].append(bool(env.env.check_contact(
            gripper.important_geoms["left_fingerpad"], obj.contact_geoms)))
        arrays["right_finger_contact"].append(bool(env.env.check_contact(
            gripper.important_geoms["right_fingerpad"], obj.contact_geoms)))
        arrays["grasp_contact"].append(bool(env.env._check_grasp(gripper, obj)))
        arrays["task_goal"].append(bool(env.env._check_success()))
        arrays["place_predicate"].append(bool(env.env._eval_predicate(
            ["on", object_name, place_site])))
    return {k: np.asarray(v) for k, v in arrays.items()}, max_errors, clock_diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", required=True, type=Path)
    parser.add_argument("--source-manifest-sha256", required=True)
    parser.add_argument("--bpp-root", required=True, type=Path)
    parser.add_argument("--bddl", required=True, type=Path)
    parser.add_argument("--demo", required=True)
    parser.add_argument("--object", required=True)
    parser.add_argument("--place-site", required=True)
    parser.add_argument("--approval-id", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.approval_id != "A03-user-20261002-P-diagnostic":
        raise ValueError("This diagnostic requires the recorded A03 approval")
    manifest, episode, source_path = select_source(
        args.source_manifest, args.source_manifest_sha256, args.demo, args.bddl)
    metadata_path = args.bddl.parent / "task_metadata.yaml"
    metadata = yaml.safe_load(metadata_path.read_text())["tasks"][args.bddl.stem]
    before = source_path.stat()
    if sha256(source_path) != manifest["canonical"]["sha256"]:
        raise ValueError("Canonical original source content hash changed")
    with h5py.File(source_path, "r") as f:
        demo = f["data/" + args.demo]
        states, actions = np.asarray(demo["states"]), np.asarray(demo["actions"])
        observations = {k: np.asarray(demo["obs/" + k])
                        for k in ("ee_pos", "joint_states", "gripper_states")}
        xml = demo.attrs["model_file"]
        if isinstance(xml, bytes):
            xml = xml.decode("utf-8")
        seed = int(demo.attrs["seed"])
    for key, width in (("ee_pos", 3), ("joint_states", 7), ("gripper_states", 2)):
        if (observations[key].shape != (len(states), width)
                or not np.isfinite(observations[key]).all()):
            raise ValueError("Original proprioception shape/nonfinite values: " + key)
    query_indices, state_indices, joint_error = source_time_mapping(
        states, observations["joint_states"])
    baseline, close_action = preclosure_reference(actions, len(query_indices))
    wrapper_class, process_xml = load_environment_dependencies(args.bpp_root)
    xml = process_xml(xml, {})
    xml, remaps = relocate_libero_assets(
        xml, args.bpp_root / "deps/LIBERO/libero/libero/assets")
    env = wrapper_class(bddl_file_name=str(args.bddl), use_camera_obs=False,
                        has_renderer=False, has_offscreen_renderer=False,
                        control_delta=True, control_freq=20, ignore_done=True,
                        initialization_noise=None)
    try:
        env.seed(seed)
        env.env.reset()
        env.reset_from_xml_string(xml)
        env.sim.reset()
        if len(env.sim.get_state().flatten()) != states.shape[1]:
            raise ValueError("Original state width and saved XML environment disagree")
        validate_task_binding(metadata, env.env.parsed_problem["goal_state"],
                              args.object, args.place_site)
        audit, restored_errors, clock_diagnostics = reconstruct(
            env, states, observations, args.object, args.place_site)
    finally:
        env.close()
    protocol = Protocol()
    cached_dt = clock_diagnostics["physics_step_seconds"]
    reference = build_privileged_recovery_targets(
        audit, protocol=protocol, reference_index=baseline)
    # Original post-action queries are not a T+1 recovery rollout. This sidecar
    # does not assign or reinterpret any imitation-action mask.
    del reference["valid_imitation_action"]
    reference["query_action_source_index"] = query_indices + 1
    reference["sim_state_source_index"] = state_indices
    reference["observation_time"] = states[1:, 0].copy()
    reference["physical_reference_time"] = states[1:, 0].copy()
    reference["source_eef_cached_time"] = states[1:, 0] - cached_dt
    after = source_path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Original source changed during the diagnostic")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output_dir / "physical_audit.npz", **audit)
    np.savez_compressed(args.output_dir / "references.npz", **reference)
    counts = {}
    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
    for ax, name in zip(axes, ("grasp_event", "current_hold", "stable_goal")):
        target, weight = reference[name + "_target"], reference[name + "_weight"]
        counts[name] = {"positive": int(((target == 1) & (weight > 0)).sum()),
                        "negative": int(((target == 0) & (weight > 0)).sum()),
                        "unknown": int((weight == 0).sum())}
        ax.plot(reference["observation_time"],
                np.where(weight > 0, target, np.nan), drawstyle="steps-post")
        ax.set(ylim=(-0.1, 1.1), yticks=(0, 1), ylabel=name)
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel("Recorded source simulator time (s)")
    fig.suptitle("Same original demonstration: offline P reference, not model performance")
    fig.tight_layout()
    fig.savefig(args.output_dir / "physical_references.png", dpi=150)
    plt.close(fig)
    report = {
        "schema": "tsbpp-original-postaction-physical-diagnostic-1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "approval_id": args.approval_id, "label_source": "privileged_offline",
        "source_path": str(source_path), "episode_uid": episode["episode_uid"],
        "parent_uid": episode["episode_uid"], "split": episode["role"],
        "source_sha256": manifest["canonical"]["sha256"],
        "source_manifest_sha256": args.source_manifest_sha256,
        "bddl_sha256": sha256(args.bddl), "stored_xml_used": True,
        "task_metadata_sha256": sha256(metadata_path),
        "task_metadata": metadata, "object": args.object, "place_site": args.place_site,
        "protocol": asdict(protocol), "source_seed": seed,
        "runtime": {"python": platform.python_version(), "executable": sys.executable,
                    "versions": {name: importlib.metadata.version(name) for name in
                                 ("numpy", "h5py", "matplotlib", "mujoco", "robosuite")}},
        "arguments": {key: str(value) if isinstance(value, Path) else value
                      for key, value in vars(args).items()},
        "native_source_hashes": {str(path.relative_to(args.bpp_root)): sha256(path)
                                 for path in (Path(inspect.getfile(wrapper_class)),
                                              Path(inspect.getfile(process_xml)),
                                              args.bpp_root / "deps/LIBERO/libero/libero/envs/problems/libero_tabletop_manipulation.py")},
        "asset_remaps": remaps, "queried_observations": len(query_indices),
        "unavailable_final_observation_index": len(states) - 1,
        "time_mapping": "obs[t] -> states[t+1]; next action target index t+1",
        "physical_reference_clock": "current saved integration state",
        "source_eef_clock": "saved-state time minus one native Euler physics step",
        "source_eef_cache_delay_seconds": cached_dt,
        "clock_diagnostics": clock_diagnostics,
        "physical_references_claim_pixel_time_alignment": False,
        "joint_mapping_max_abs_error": joint_error,
        "restored_proprioception_max_abs_errors": restored_errors,
        "first_close_action_source_index": close_action,
        "preclosure_reference_observation_index": baseline,
        "baseline_is_an_effect_label": False, "counts": counts,
        "restored_snapshots_are_continuous_rollout": False,
        "new_executed_actions": 0, "rgb_payloads_read": False,
        "weak_labels_generated": False, "training_registered": False,
        "formal_training_ready": False, "visual_observability_validated": False,
        "queries_are_independent_samples": False,
        "thresholds_are_engineering_rules": True,
        "producer_sha256": sha256(Path(__file__)),
        "classifier_sha256": sha256(Path(__file__).with_name("collect_libero_recovery.py")),
        "loader_sha256": sha256((Path(__file__).resolve().parents[2] / 'tools/audits/libero_alignment_probe.py')),
        "label_module_sha256": sha256(Path(__file__).with_name("privileged_recovery_supervision.py")),
        "outputs": {n: sha256(args.output_dir / n) for n in
                    ("physical_audit.npz", "references.npz", "physical_references.png")},
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"counts": counts, "formal_training_ready": False}))


if __name__ == "__main__":
    main()
