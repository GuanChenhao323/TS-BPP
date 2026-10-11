"""Server-only checks (skip cleanly without h5py / BPP / LIBERO).

1. Synthetic raw file -> RawTaskWriter -> publish_task -> generated time sidecar ->
   GeneratedPostActionContract -> (if BPP importable) Hdf5ReplayView R1 read-back.
   Needs only h5py (+ behavior_prompting for the last step); no simulator.
2. Planner class construction against the real upstream module when
   KSP_BPP_ROOT and LIBERO_CONFIG_PATH are set (imports only, no env creation).
"""
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np


def _skip(reason):
    pytest = sys.modules.get("pytest")
    if pytest is not None and hasattr(pytest, "skip"):
        pytest.skip(reason)
    print("SKIP:", reason)


def _have(module):
    try:
        importlib.import_module(module)
        return True
    except Exception:
        return False


def _fake_arrays(T, seed):
    from ksp.tests.test_datagen_recorder import FakeEnv
    from ksp.datagen.recorder import EpisodeRecorder
    env = FakeEnv()
    rec = EpisodeRecorder(env, robot_state_fn=lambda e, o: np.zeros(3), abs_action_fn=lambda e, a: np.zeros(7))
    rec.begin()
    rng = np.random.default_rng(seed)
    for _ in range(T + 5):
        rec.step(np.concatenate([rng.uniform(-0.5, 0.5, 6), [1.0]]))
    return rec.to_arrays()


def test_raw_publish_sidecar_replay_roundtrip():
    if not _have("h5py"):
        return _skip("h5py not installed (server-only test)")
    from ksp.datagen.generated_time_contract import GeneratedPostActionContract, write_generated_time_bundle
    from ksp.datagen.publish import publish_task
    from ksp.datagen.raw_io import RawTaskWriter
    task_uid = "repo::demonstration_data/view/do_x_demo.hdf5"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        natural = tmp / "natural.manifest.json"
        natural.write_text(json.dumps({"language": "do x"}))
        raw = tmp / "raw" / "do_x_demo.hdf5"
        w = RawTaskWriter(raw, {"env_name": "Fake", "problem_info": json.dumps({"language_instruction": "do x"})})
        w.add_demo("demo_100000", _fake_arrays(30, 0), {"ksp_kind": "ec_p1_grasp_slip", "seed": 10000000,
                                                       "ksp_perturbation": json.dumps({"end": 20})})
        w.add_demo("demo_110000", _fake_arrays(25, 1), {"ksp_kind": "ec_p3_transport_drop", "seed": 20000000,
                                                       "ksp_perturbation": json.dumps({"end": 12})})
        path = w.close()
        summary = {"raw_path": str(path), "mode": "ec", "relative_path": "repo/demonstration_data/view/do_x_demo.hdf5",
                   "task_uid": task_uid, "natural_manifest": str(natural)}
        out = publish_task(summary, canonical_root=tmp / "canonical", ec_span_mode="recovery")
        record = out["record"]
        lengths = {e["demo_key"]: e["length"] for e in record["episodes"]}
        assert lengths == {"demo_100000": 30 - (20 - 5 - 1), "demo_110000": 25 - (12 - 5 - 1)}
        assert all(e["is_task_error_correction"] and not e["prompt_only"] for e in record["episodes"])
        import h5py
        with h5py.File(record["canonical_path"], "r") as c, h5py.File(path, "r") as r:
            a = c["data/demo_100000/actions"][()]
            assert np.array_equal(a, r["data/demo_100000/actions"][14:])
            assert c["data/demo_100000"].attrs["num_samples"] == 16
            assert np.array_equal(c["data/demo_100000"].attrs["init_state"], r["data/demo_100000/states"][14])
        items = [{"episode_uid": e["episode_uid"], "task_uid": task_uid, "demo_key": e["demo_key"], "role": "train",
                  "length": e["length"], "canonical_path": record["canonical_path"],
                  "manifest_path": out["manifest_path"], "ksp_data_kind": e["ksp_data_kind"]}
                 for e in record["episodes"]]
        write_generated_time_bundle(items, tmp / "sidecar")
        mpath = tmp / "sidecar" / "manifest.json"
        sha = hashlib.sha256(mpath.read_bytes()).hexdigest()
        contract = GeneratedPostActionContract(mpath, expected_sha256=sha)
        if not _have("behavior_prompting.common.replay_buffer"):
            return _skip("BPP not on PYTHONPATH; skipped Hdf5ReplayView read-back")
        from tsbpp.hdf5_replay import Hdf5ReplayView, episode_refs_from_manifests
        refs = episode_refs_from_manifests([out["manifest_path"]])
        view = Hdf5ReplayView(refs, roles=("train",), time_protocol="r1_post_action", causal_contract=contract)
        try:
            assert view.logical_episode_lengths.tolist() == [15, 12]
            assert view["action"].shape == (27, 10)
            assert view["agentview_rgb"][0].shape == (2, 2, 3)
        finally:
            view.close()


def test_planner_class_builds_against_upstream():
    root = os.environ.get("KSP_BPP_ROOT")
    if not root or not os.environ.get("LIBERO_CONFIG_PATH"):
        return _skip("set KSP_BPP_ROOT and LIBERO_CONFIG_PATH to import upstream generate_demonstrations")
    from ksp.datagen.planner import build_generator_class
    from ksp.datagen.runner import import_native
    native = import_native(root)
    cls = build_generator_class(native)
    for name in ("move_to_pose", "move_from_to", "_add_variation_to_pose", "complete_stage", "set_down_object",
                 "_print", "get_rel_robot_pose_from_teleop_data", "_process_matching_stage_for_rel_robot_pose"):
        assert hasattr(native.TaskDemonstrationGenerator, name), f"upstream lost hook {name}"
        assert getattr(cls, name) is not getattr(native.TaskDemonstrationGenerator, name)
    src = Path(native.__file__).read_text()
    # detour hook relies on these upstream log messages
    assert "Using intermediate pose override:" in src and "num_poses=" in src
    assert "Appending auto-computed intermediate pose" in src
