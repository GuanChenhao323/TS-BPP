"""Synthetic TEST-contract boundaries; no simulator, GPU, or real audit claims."""

import ast
import copy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import pickle
import unittest
from unittest.mock import patch

import numpy as np

import test_canonical_libero_hooks as fixtures
from test_causal_replay import original_post_action_indices
from tsbpp.causal_eval_replay import (EvalCausalReplayContract, SCHEMA_VERSION,
    SNAPSHOT_SCHEMA, REVIEW_SCHEMA, PURPOSE, EVIDENCE_TYPE, PROTOCOL_ASSUMPTION)
from tsbpp.causal_replay import CausalReplayContract
from tsbpp.hdf5_replay import Hdf5ReplayView, episode_refs_from_manifests


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_bytes(value):
    return json.dumps(value, sort_keys=True).encode()


def publish(bundle):
    """Re-pin mutated synthetic evidence to exercise validation beyond hashing."""
    base = bundle["base"]
    (base / "snapshot.json").write_bytes(json_bytes(bundle["snapshot"]))
    bundle["reviewed"]["source_snapshot_sha256"] = sha(base / "snapshot.json")
    (base / "reviewed.json").write_bytes(json_bytes(bundle["reviewed"]))
    lines = [json_bytes(row) for row in bundle["evidence"]]
    digests = {row["source_uid"]: hashlib.sha256(line).hexdigest()
               for row, line in zip(bundle["evidence"], lines)}
    (base / "evidence.jsonl").write_bytes(b"\n".join(lines) + b"\n")
    for row in bundle["entries"]:
        if row["source_uid"] in digests:
            row["time_evidence_sha256"] = digests[row["source_uid"]]
    (base / "episodes.jsonl").write_bytes(b"\n".join(map(json_bytes, bundle["entries"])) + b"\n")
    manifest = bundle["manifest"]
    for prefix, name in (("source_snapshot", "snapshot.json"), ("reviewed_sources", "reviewed.json")):
        manifest[prefix + "_file"] = name
        manifest[prefix + "_sha256"] = sha(base / name)
    for prefix, name in (("time_evidence", "evidence.jsonl"), ("episodes", "episodes.jsonl")):
        manifest[prefix + "_jsonl"] = name
        manifest[prefix + "_jsonl_sha256"] = sha(base / name)
    path = base / "manifest.json"
    path.write_bytes(json_bytes(manifest))
    return path, sha(path)


def fixture_bundle(base, record):
    base.mkdir()
    record = copy.deepcopy(record)
    path = Path(record["canonical_path"])
    record.update(split="test", canonical=dict(path=str(path), sha256=sha(path), bytes=path.stat().st_size),
                  selection=dict(source_demo_count=len(record["episodes"]),
                                 source_demo_names=[e["demo_key"] for e in record["episodes"]]))
    source_manifest = base / "source.manifest.json"
    source_manifest.write_bytes(json_bytes(record))
    stat = path.stat()
    item = dict(task_uid=record["task_uid"], split="test", path=str(path),
                manifest_path=str(source_manifest), manifest_sha256=sha(source_manifest),
                canonical_sha256_recorded=sha(path), source_stat=dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns),
                episodes=copy.deepcopy(record["episodes"]))
    signature = dict(source_directory="actual_test_directory", stored_bddl_parent="test_bddl",
                     env_bddl_parent="test_bddl", libero_xml_asset_prefixes=["/fixture/assets"],
                     control_hz=20, initial_state_clock=0.0, seed_and_abs_actions_present=False,
                     unclassified_asset_paths=[])
    reviewed_signature = {key: value for key, value in signature.items()
                          if key not in {"initial_state_clock", "seed_and_abs_actions_present", "unclassified_asset_paths"}}
    reviewed_signature.update(initial_state_clocks=[0.0], seed_and_abs_actions_present=[False])
    evidence_file = base / "synthetic_review.txt"
    evidence_file.write_text("Synthetic fixture only; not physical evidence about any real TEST source.\n")
    reviewed = dict(schema_version=REVIEW_SCHEMA, status="reviewed", metadata_strata=[
        dict(group_index=0, signature=reviewed_signature, reviewed_task_uids=[record["task_uid"]],
             macro_post_action_supported=True,
             evidence_files=[dict(file=evidence_file.name, sha256=sha(evidence_file))])])
    entries, evidence = [], []
    for i, episode in enumerate(record["episodes"]):
        length, uid = episode["length"], episode["episode_uid"]
        arrays = base / f"episode_{i}.npz"
        np.savez_compressed(arrays, **original_post_action_indices(length))
        common = dict(source_uid=uid, task_uid=record["task_uid"], role="test", raw_length=length,
                      source_hash=sha(source_manifest))
        evidence.append(common | dict(status="passed", layout_verified=True, issues=[],
            source_signature=copy.deepcopy(signature), matching_stratum_ids=[0], source_stratum_id=0,
            joint_alignment=dict(pairs=length-1, exact_pairs=length-1, max_abs_rad=0, rmse_rad=0),
            state_time=dict(expected_dt_from_metadata=0.05, nonpositive_dt_count=0, off_metadata_dt_count=0,
                            dt_tolerance_seconds=1e-8, dt_min_median_max=[0.05] * 3)))
        entries.append(common | dict(schema_version=SCHEMA_VERSION, evidence_type=EVIDENCE_TYPE,
            split="test", canonical_source_split="test", time_convention="obs_after_action",
            per_uid_rgb_verified=False, effect_labels_generated=False, imitation_quality_verified=False,
            terminal_success=None, terminal_action_source_index=None,
            source_hash_kind="published_manifest_sha256", manifest_path=str(source_manifest),
            source_path=str(path), source_stat=dict(size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns),
            canonical_sha256_recorded=sha(path), arrays_path=arrays.name, arrays_sha256=sha(arrays),
            query_count=length-1, terminal_obs_source_index=length-1, source_stratum_id=0))
    bundle = dict(base=base, record=record, entries=entries, evidence=evidence, reviewed=reviewed,
                  snapshot=dict(schema_version=SNAPSHOT_SCHEMA, split="test", pool="full_source_prompt_pool", files=[item]),
                  manifest=dict(schema_version=SCHEMA_VERSION, purpose=PURPOSE, status="complete",
                      evidence_type=EVIDENCE_TYPE, time_convention="obs_after_action",
                      protocol_assumption=PROTOCOL_ASSUMPTION, per_uid_rgb_verified=False,
                      semantic_labels_generated=False, episode_count=len(entries),
                      query_count=sum(e["query_count"] for e in entries)))
    publish(bundle)
    return bundle


class EvalCausalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.CanonicalHookTests.setUpClass()
        cls.addClassCleanup(fixtures.CanonicalHookTests.tearDownClass)
        cls.module = fixtures.CanonicalHookTests.module

    def setUp(self):
        fixtures.CanonicalHookTests.setUp(self)
        self.bundle = fixture_bundle(self.base / "eval", self.records[2])
        self.refs = episode_refs_from_manifests([self.bundle["record"]])

    def contract(self):
        path, digest = publish(self.bundle)
        return EvalCausalReplayContract(path, expected_sha256=digest)

    def view(self, contract):
        view = Hdf5ReplayView(self.refs, roles=("test",), time_protocol="r1_post_action", causal_contract=contract)
        self.addCleanup(view.close)
        return view

    def runner_class(self):
        # Same constructor-only harness as existing hook tests; no env imported.
        source = Path(__file__).resolve().parents[1] / "tsbpp/canonical_libero_runner.py"
        node = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.ClassDef))

        class Parent:
            def __init__(self, **kwargs):
                self.replay_buffer = None
                self.received_args = kwargs

        namespace = dict(LiberoImageRunner=Parent, Path=Path, Hdf5ReplayView=Hdf5ReplayView,
                         episode_refs_from_manifests=episode_refs_from_manifests,
                         select_experiment_episodes=self.module.select_experiment_episodes,
                         replay_options_from_shape_meta=self.module.replay_options_from_shape_meta)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
        return namespace["CanonicalLiberoRunner"]

    def runner_args(self):
        path, digest = publish(self.bundle)
        return dict(manifest_paths=[self.bundle["record"]], task_uids=[self.refs[0].task_uid],
                    train_episode_uids=None, dataset_path=self.refs[0].path, shape_meta=self.shape,
                    is_seen=False, time_protocol="r1_post_action", eval_causal_sidecar_manifest=str(path),
                    eval_causal_sidecar_sha256=digest)

    def test_native_view_offsets_terminal_and_pickle_without_cache(self):
        contract = self.contract()
        contract.validate_task_episodes(self.refs)
        view = self.view(contract)
        native = Hdf5ReplayView(self.refs, roles=("test",))
        self.addCleanup(native.close)
        self.assertEqual([e.length for e in view.episodes], [6, 6])
        self.assertEqual(view.logical_episode_lengths.tolist(), [5, 5])
        for key in view.keys():
            expected = np.concatenate([native[key][native.get_episode_slice(i)][1:]
                if key == "action" else native[key][native.get_episode_slice(i)][:-1] for i in range(2)])
            np.testing.assert_array_equal(view[key][:], expected)
        np.testing.assert_array_equal(view["agentview_rgb"][[8, 0, 8, -1]], native["agentview_rgb"][[9, 0, 9, 10]])
        terminal = view.get_terminal_observation(self.refs[0].episode_uid)
        np.testing.assert_array_equal(terminal.obs["agentview_rgb"], native["agentview_rgb"][5])
        self.assertIsNone(terminal.action_source_index)
        self.assertIsNone(terminal.success)
        restored = pickle.loads(pickle.dumps(view))
        self.addCleanup(restored.close)
        self.assertEqual(len(restored._pool.handles), 0)
        np.testing.assert_array_equal(restored["action"][:], view["action"][:])
        with self.assertRaisesRegex(ValueError, "never appear in a training split"):
            view.fixed_training_split_info()
        self.assertFalse((self.base / "cache").exists())

    def test_original_training_parser_and_dataset_reject_eval_schema(self):
        path, digest = publish(self.bundle)
        with self.assertRaisesRegex(ValueError, "pure-time sidecar bundle"):
            CausalReplayContract(path, expected_sha256=digest)
        with patch("tsbpp.hdf5_replay.h5py.File", side_effect=AssertionError("training must reject before HDF5")):
            with self.assertRaisesRegex(ValueError, "pure-time sidecar bundle"):
                self.module.CanonicalLiberoDataset(**(self.args | dict(time_protocol="r1_post_action",
                    causal_sidecar_manifest=str(path), causal_sidecar_sha256=digest)))
        contract = self.contract()
        with self.assertRaisesRegex(ValueError, "rejects train/val"):
            contract.validate_episode(replace(self.refs[0], role="train"))
        with self.assertRaisesRegex(ValueError, "rejects train/val"):
            Hdf5ReplayView([replace(self.refs[0], role="val")], roles=("val",),
                           time_protocol="r1_post_action", causal_contract=contract)

    def test_frozen_task_metadata_is_detached_from_the_contract(self):
        contract = self.contract()
        tasks = contract.task_records
        tasks[0]["episodes"].clear()
        self.assertEqual(len(contract.task_records[0]["episodes"]), 2)
        self.assertEqual(contract.source_snapshot_sha256, sha(self.bundle["base"] / "snapshot.json"))
        contract.validate_task_episodes(self.refs)

    def test_runner_uses_eval_only_contract_and_native_run_is_inherited(self):
        cls = self.runner_class()
        runner = cls(**self.runner_args())
        self.addCleanup(runner.replay_buffer.close)
        self.assertIsInstance(runner.replay_buffer.causal_contract, EvalCausalReplayContract)
        self.assertEqual(runner.replay_buffer.episode_ends.tolist(), [5, 10])
        self.assertNotIn("run", cls.__dict__)
        for change in (dict(is_seen=True), dict(time_protocol="r0_native"),
                       dict(causal_sidecar_manifest="train.json"), dict(eval_causal_sidecar_sha256=None)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                cls(**(self.runner_args() | change))
        missing = self.runner_args()
        missing.pop("eval_causal_sidecar_manifest"); missing.pop("eval_causal_sidecar_sha256")
        with self.assertRaisesRegex(ValueError, "explicit evaluation-only"):
            cls(**missing)
        # R0 still has the full physical length and no time contract.
        args = self.runner_args()
        args.pop("eval_causal_sidecar_manifest"); args.pop("eval_causal_sidecar_sha256")
        args["time_protocol"] = "r0_native"
        original = cls(**args)
        self.addCleanup(original.replay_buffer.close)
        self.assertEqual(original.replay_buffer.episode_ends.tolist(), [6, 12])
        self.assertIsNone(original.replay_buffer.causal_contract)

    def test_runner_rejects_subsets_duplicates_order_and_wrong_task_before_open(self):
        contract = self.contract()
        for refs in (self.refs[:1], self.refs[::-1], [self.refs[0], self.refs[0]],
                     [replace(self.refs[0], task_uid="unknown")]):
            with self.subTest(refs=refs), self.assertRaises(ValueError):
                contract.validate_task_episodes(refs)
        args = self.runner_args()
        short = copy.deepcopy(self.bundle["record"])
        short["episodes"].pop()
        args["manifest_paths"] = [short]
        with patch("tsbpp.hdf5_replay.h5py.File", side_effect=AssertionError("reject subset before open")):
            with self.assertRaisesRegex(ValueError, "full TEST prompt pool"):
                self.runner_class()(**args)

    def test_entry_and_evidence_pool_must_be_complete(self):
        self.bundle["entries"].pop()
        with self.assertRaisesRegex(ValueError, "complete fixed TEST UID pool"):
            self.contract()

    def test_snapshot_cannot_shrink_official_source_pool(self):
        self.bundle["snapshot"]["files"][0]["episodes"].pop()
        with self.assertRaisesRegex(ValueError, "full source pool"):
            self.contract()

    def test_per_uid_evidence_omission_or_duplicate_rejected(self):
        original = copy.deepcopy(self.bundle["evidence"])
        for changed in (original[:1], original + [original[0]]):
            self.bundle["evidence"] = changed
            with self.subTest(length=len(changed)), self.assertRaises(ValueError):
                self.contract()

    def test_pending_review_missing_artefact_and_train_signature_are_rejected(self):
        original = copy.deepcopy(self.bundle["reviewed"])
        for kind in ("pending", "no_evidence", "train_signature", "missing_signature", "wrong_task"):
            self.bundle["reviewed"] = copy.deepcopy(original)
            group = self.bundle["reviewed"]["metadata_strata"][0]
            if kind == "pending":
                self.bundle["reviewed"]["status"] = "pending"
            elif kind == "no_evidence":
                group["evidence_files"] = []
            elif kind == "train_signature":
                group["signature"]["source_directory"] = "TRAIN_directory"
            elif kind == "missing_signature":
                del group["signature"]["source_directory"]
            else:
                group["reviewed_task_uids"] = ["unreviewed"]
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.contract()

    def test_evidence_manifest_and_arrays_hash_tampering_rejected(self):
        path, digest = publish(self.bundle)
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            EvalCausalReplayContract(path, expected_sha256="0" * 64)
        evidence = self.bundle["base"] / "synthetic_review.txt"
        evidence.write_text("changed review")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            EvalCausalReplayContract(path, expected_sha256=digest)

    def test_rehashed_wrong_time_indices_rejected(self):
        row = self.bundle["entries"][0]
        path = self.bundle["base"] / row["arrays_path"]
        arrays = original_post_action_indices(row["raw_length"])
        arrays["act_source_index"] -= 1
        np.savez_compressed(path, **arrays)
        row["arrays_sha256"] = sha(path)
        with self.assertRaisesRegex(ValueError, "post-action index contract"):
            self.contract()

    def test_lowdim_clock_and_label_claims_cannot_be_promoted(self):
        original = copy.deepcopy(self.bundle)
        cases = ("joint", "clock", "success", "rgb", "train_role", "length")
        for kind in cases:
            self.bundle = copy.deepcopy(original)
            if kind == "joint":
                self.bundle["evidence"][0]["joint_alignment"]["exact_pairs"] -= 1
            elif kind == "clock":
                self.bundle["evidence"][0]["state_time"]["off_metadata_dt_count"] = 1
            elif kind == "success":
                self.bundle["entries"][0]["terminal_success"] = True
            elif kind == "rgb":
                self.bundle["manifest"]["per_uid_rgb_verified"] = True
            elif kind == "train_role":
                self.bundle["entries"][0]["role"] = "train"
            else:
                self.bundle["entries"][0]["raw_length"] += 1
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.contract()

    def test_source_sha_verified_even_if_size_and_mtime_are_preserved(self):
        contract = self.contract()
        path = Path(self.refs[0].path)
        original_stat = path.stat()
        with path.open("r+b") as stream:
            byte = stream.read(1)
            stream.seek(0)
            stream.write(bytes([byte[0] ^ 1]))
        os.utime(path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, "canonical SHA256 mismatch"):
            contract.validate_episode(self.refs[0])

    def test_changed_source_manifest_and_foreign_paths_rejected(self):
        contract = self.contract()
        with self.assertRaisesRegex(ValueError, "reviewed TEST identity"):
            contract.validate_episode(replace(self.refs[0], path=str(self.base / "foreign.hdf5")))
        source = Path(self.bundle["snapshot"]["files"][0]["manifest_path"])
        source.write_text("{}")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            contract.validate_episode(self.refs[0])


if __name__ == "__main__":
    unittest.main()
