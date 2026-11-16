"""CPU plan/runner contract tests; simulated subprocesses never use a GPU."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import copy
import hashlib
import json
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
import numpy as np

import tools.evaluation.run_eval_time_replay as runner


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))


def make_audit(base):
    """Complete synthetic 20-task/1000-UID metadata, with no canonical files."""
    metadata, bpp = base / "metadata", base / "bpp"
    metadata.mkdir()
    tasks, rows = [], []
    groups = {i: dict(group_index=i, signature=dict(source_directory="test_source", stored_bddl_parent="fixed/test",
        env_bddl_parent="fixed/test", initial_state_clock=0.25 + i / 100,
        seed_and_abs_actions_present=[False, False], libero_xml_asset_prefixes=["/fixture/libero/libero/assets/"],
        unclassified_asset_paths=[], control_hz=20), task_uids=[], episode_count=0) for i in range(7)}
    for i in range(20):
        uid = f"task/{i}"
        task = dict(task_uid=uid, suite="chain" if i < 10 else "combination", split="test",
            source_directory="test_source", path=str(base / "canonical" / f"task{i}_demo.hdf5"),
            manifest_path=str(base / "canonical" / f"task{i}_demo.hdf5.manifest.json"),
            manifest_sha256=hashlib.sha256(uid.encode()).hexdigest(), canonical_sha256_recorded="c" * 64,
            source_stat=dict(bytes=123, mtime_ns=456), episodes=[])
        relative = Path("behavior_prompting/train_network/env/libero/bddl_files/test_source") / f"task{i}.bddl"
        (bpp / relative).parent.mkdir(parents=True, exist_ok=True)
        (bpp / relative).write_text(f"synthetic BDDL {i}")
        for j in range(50):
            episode = dict(demo_key=f"demo_{j}", episode_uid=f"{uid}::demo_{j}", role="test", length=20)
            task["episodes"].append(episode)
            group_id = (i * 50 + j) % 7
            group = groups[group_id]
            group["episode_count"] += 1
            if uid not in group["task_uids"]:
                group["task_uids"].append(uid)
            rows.append(dict(source_uid=episode["episode_uid"], task_uid=uid, role="test", raw_length=20,
                source_hash=task["manifest_sha256"], status="passed", issues=[], layout_verified=True,
                pending_source_group_id=group_id, macro_protocol_reviewed=False, model_xml_sha256="d" * 64,
                source_signature=copy.deepcopy(group["signature"]),
                joint_alignment=dict(pairs=19, exact_pairs=19, max_abs_rad=0, rmse_rad=0),
                state_time=dict(expected_dt_from_metadata=0.05, nonpositive_dt_count=0, off_metadata_dt_count=0,
                                dt_tolerance_seconds=1e-8, dt_min_median_max=[0.05] * 3)))
        tasks.append(task)
    for name in runner.SOURCE_FILES:
        (bpp / name).parent.mkdir(parents=True, exist_ok=True)
        (bpp / name).write_text("synthetic source fixture\n")
    audit = dict(metadata=metadata, bpp=bpp,
        snapshot=dict(schema_version="tsbpp-causal-eval-source-snapshot-1", split="test", pool="full_source_prompt_pool",
                      plan_sha256="a" * 64, files=tasks),
        groups=dict(status="pending_independent_source_review", groups=list(groups.values())), rows=rows,
        summary=dict(status="completed_pending_source_review", usable_causal_contract=False, rejected_uids=[],
                     task_count=20, episode_count=1000, source_group_count=7, rgb_action_payload_read=False,
                     training_or_normalizer_fitting=False, semantic_labels_generated=False))
    publish(audit)
    return audit


def publish(audit):
    root = audit["metadata"]
    dump(root / "snapshot.json", audit["snapshot"])
    dump(root / "source_groups.json", audit["groups"])
    (root / "time_evidence.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in audit["rows"]))
    for name, key in runner.METADATA_FILES.items():
        audit["summary"][key] = runner.sha(root / name)
    dump(root / "summary.json", audit["summary"])
    return runner.sha(root / "summary.json")


class EvalReplayTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="tsbpp-eval-replay-test-")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.audit = make_audit(self.base)

    def plan(self):
        return runner.build_plan(self.audit["metadata"], publish(self.audit),
            runtime_metadata_dir=self.audit["metadata"], source_bpp_root=self.audit["bpp"], bpp_root=self.audit["bpp"])

    def test_selects_hash_min_two_per_exact_group_without_hdf5_or_gpu(self):
        with patch.object(runner, "gpu_check", side_effect=AssertionError("prepare must not access GPU")), \
             patch.object(runner.subprocess, "run", side_effect=AssertionError("prepare must not execute")):
            first = self.plan()
        self.assertFalse((self.base / "canonical").exists())
        self.assertEqual(len(first["selected"]), 14)
        for group in range(7):
            expected = sorted((r["source_uid"] for r in self.audit["rows"] if r["pending_source_group_id"] == group),
                              key=lambda uid: (hashlib.sha256(uid.encode()).hexdigest(), uid))[:2]
            actual = [r["episode_uid"] for r in first["selected"] if r["group_index"] == group]
            self.assertEqual(actual, expected)
        self.audit["rows"].reverse()  # File traversal order cannot change sampling.
        second = self.plan()
        self.assertEqual([r["episode_uid"] for r in first["selected"]], [r["episode_uid"] for r in second["selected"]])
        self.assertFalse(first["usable_causal_contract"])
        self.assertFalse(first["semantic_labels_generated"])

    def test_prepare_cli_is_explicit_and_never_overwrites(self):
        destination = self.base / "plan.json"
        args = ["--prepare-only", "--plan", str(destination), "--metadata-dir", str(self.audit["metadata"]),
                "--audit-summary-sha256", publish(self.audit), "--runtime-metadata-dir", "/data/example/audit",
                "--source-bpp-root", str(self.audit["bpp"]), "--bpp-root", "/home/example/BPP"]
        with patch.object(runner, "gpu_check", side_effect=AssertionError("no GPU")):
            self.assertEqual(runner.main(args), 0)
            with self.assertRaises(FileExistsError):
                runner.main(args)
        plan = json.loads(destination.read_text())
        self.assertTrue(plan["selected"][0]["bddl_path"].startswith("/home/example/BPP/"))
        with self.assertRaises(SystemExit):
            runner.main(args + ["--gpu", "5"])

    def test_missing_group_uid_or_lowdim_evidence_rejected_without_reselection(self):
        original = copy.deepcopy(self.audit)
        for kind in ("group", "uid", "signature", "role", "joint", "unreviewed_assets", "short_chosen"):
            self.audit = copy.deepcopy(original)
            if kind == "group":
                self.audit["groups"]["groups"].pop()
            elif kind == "uid":
                self.audit["rows"].pop()
            elif kind == "signature":
                self.audit["rows"][0]["source_signature"]["stored_bddl_parent"] = "different"
            elif kind == "role":
                self.audit["rows"][0]["role"] = "train"
            elif kind == "joint":
                self.audit["rows"][0]["joint_alignment"]["exact_pairs"] = 18
            elif kind == "unreviewed_assets":
                for row in self.audit["rows"]:
                    if row["pending_source_group_id"] == 0:
                        row["source_signature"]["libero_xml_asset_prefixes"] = ["/unknown/assets/"]
                self.audit["groups"]["groups"][0]["signature"]["libero_xml_asset_prefixes"] = ["/unknown/assets/"]
            else:
                chosen = self.plan()["selected"][0]["episode_uid"]
                row = next(r for r in self.audit["rows"] if r["source_uid"] == chosen)
                row["raw_length"] = 6
                row["joint_alignment"].update(pairs=5, exact_pairs=5)
                for task in self.audit["snapshot"]["files"]:
                    for episode in task["episodes"]:
                        if episode["episode_uid"] == chosen:
                            episode["length"] = 6
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.plan()

    def test_pinned_metadata_and_readonly_old_suite_gate(self):
        digest = publish(self.audit)
        with (self.audit["metadata"] / "time_evidence.jsonl").open("a") as stream:
            stream.write("{}\n")
        with self.assertRaisesRegex(ValueError, "SHA256 changed"):
            runner.read_audit(self.audit["metadata"], digest)
        import tools.audits.run_libero_alignment_suite as original
        with self.assertRaisesRegex(ValueError, "test is forbidden"):
            original.verify_task({}, role="test")

    def prepare_execution(self):
        plan = self.plan()
        path = self.base / "plan.json"
        dump(path, plan)
        config = self.base / "private_libero"
        config.mkdir()
        (config / "config.yaml").write_text("assets: fixture\n")
        return plan, path, config

    @staticmethod
    def simulated_result(item):
        comparisons = {str(offset): dict(errors={camera: dict(raw=dict(comparable=True, mae=float(abs(offset))),
            vertical_flip_diagnostic=dict(comparable=True, mae=2.0)) for camera in ("agentview_rgb", "eye_in_hand_rgb")})
            for offset in (-1, 0, 1)}
        return dict(status="completed_diagnostic_only", source_stat_unchanged=True,
            source_path=item["canonical_path"], demo=item["demo_key"], bddl_sha256=item["bddl_sha256"],
            input_contract=dict(demo_length=item["raw_length"], anchors=item["anchors"],
                                stored_xml_sha256=item["model_xml_sha256"], action_key="actions", control_hz=20),
            windows=[dict(anchor=anchor, settle_steps=0, steps=[dict(action_index=k,
                before_vs_source=comparisons, after_vs_source=comparisons)
                for k in range(anchor, min(anchor + 2, item["raw_length"]))])
                     for anchor in item["anchors"]])

    def test_real_hdf5_header_manifest_xml_and_length_checks_without_rgb_reads(self):
        item = copy.deepcopy(self.plan()["selected"][0])
        source = Path(item["canonical_path"])
        source.parent.mkdir()
        xml = "<mujoco model='synthetic'/>"
        with h5py.File(source, "w") as file:
            demo = file.create_group("data/" + item["demo_key"])
            demo.attrs["model_file"] = xml
            for name, shape in (("actions", (20, 7)), ("states", (20, 8)), ("obs/joint_states", (20, 7)),
                                ("obs/agentview_rgb", (20, 8, 8, 3)), ("obs/eye_in_hand_rgb", (20, 8, 8, 3))):
                demo.create_dataset(name, data=np.zeros(shape, dtype=np.uint8))
        item["model_xml_sha256"] = hashlib.sha256(xml.encode()).hexdigest()
        stat = source.stat()
        item["source_stat"] = dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
        item["canonical_sha256_recorded"] = runner.sha(source)
        record = dict(split="test", status="success", verified=True, canonical_published=True,
            task_uid=item["task_uid"], canonical_path=str(source),
            canonical=dict(sha256=item["canonical_sha256_recorded"], bytes=stat.st_size),
            episodes=[dict(episode_uid=item["episode_uid"], demo_key=item["demo_key"], role="test", length=20)])
        dump(Path(item["manifest_path"]), record)
        item["manifest_sha256"] = runner.sha(item["manifest_path"])
        with patch.object(h5py.Dataset, "__getitem__", side_effect=AssertionError("no payload reads")):
            runner.validate_source(item)
        for field, value in (("model_xml_sha256", "0" * 64), ("raw_length", 21),
                             ("bddl_sha256", "0" * 64), ("manifest_sha256", "0" * 64)):
            changed = item | {field: value}
            with self.subTest(field=field), self.assertRaises(ValueError):
                runner.validate_source(changed)

    def test_execution_retains_failure_and_continues_every_fixed_uid_with_gpu_checks(self):
        plan, path, config = self.prepare_execution()
        calls = []

        def fake_run(command, **kwargs):
            index = len(calls)
            calls.append((command, kwargs["env"]))
            item = plan["selected"][index]
            self.assertEqual(command[command.index("--indices") + 1], runner.ANCHORS)
            self.assertEqual(command[command.index("--steps") + 1], "2")
            self.assertEqual(command[command.index("--settle-steps") + 1], "0")
            self.assertIn("--rgb", command)
            self.assertEqual(kwargs["env"]["MUJOCO_EGL_DEVICE_ID"], "5")
            self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "5")
            self.assertEqual(kwargs["env"]["PYOPENGL_PLATFORM"], "egl")
            dump(Path(command[command.index("--out") + 1]), self.simulated_result(item))
            return SimpleNamespace(returncode=2 if index == 0 else 0)

        with patch.object(runner, "validate_source"), patch.object(runner, "gpu_check", return_value={"idle": True}) as gpu, \
             patch.object(runner.resource, "setrlimit"), patch.object(runner.subprocess, "run", side_effect=fake_run):
            result = runner.execute(path, runner.sha(path), self.base / "execution", 5, config)
        self.assertEqual(len(calls), 14)
        self.assertEqual(gpu.call_count, 14)
        self.assertEqual([r["episode_uid"] for r in result["runs"]], [e["episode_uid"] for e in plan["selected"]])
        self.assertEqual(result["status"], "completed_with_probe_errors")
        self.assertEqual(result["runs"][0]["status"], "probe_error")
        self.assertTrue(Path(result["runs"][0]["output"]).exists())
        self.assertEqual(len(result["runs"][1]["offsets"]), 6)
        self.assertFalse(result["usable_causal_contract"])

    def test_occupied_gpu_stops_before_subprocess_and_retains_all_not_executed_uids(self):
        plan, path, config = self.prepare_execution()
        out = self.base / "blocked"
        with patch.object(runner, "validate_source"), patch.object(runner, "gpu_check", side_effect=RuntimeError("occupied")), \
             patch.object(runner.resource, "setrlimit"), patch.object(runner.subprocess, "run") as run:
            with self.assertRaisesRegex(RuntimeError, "occupied"):
                runner.execute(path, runner.sha(path), out, 5, config)
        run.assert_not_called()
        result = json.loads((out / "suite.json").read_text())
        self.assertEqual(result["status"], "blocked_or_error")
        self.assertEqual(len(result["runs"]), 14)
        self.assertTrue(all(r["status"] == "not_executed" for r in result["runs"][1:]))

    def test_rehashed_selection_or_extent_change_cannot_bypass_fixed_plan(self):
        plan, path, config = self.prepare_execution()
        original = copy.deepcopy(plan)
        for kind in ("selection", "extent"):
            plan = copy.deepcopy(original)
            if kind == "selection":
                plan["selected"][0] = plan["selected"][1]
            else:
                plan["steps"] = 3
            dump(path, plan)
            with patch.object(runner, "gpu_check", side_effect=AssertionError("must reject first")):
                with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "deterministic selection"):
                    runner.execute(path, runner.sha(path), self.base / "forbidden", 5, config)


if __name__ == "__main__":
    unittest.main()
