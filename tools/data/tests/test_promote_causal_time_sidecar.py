"""Synthetic TRAIN+val promotion, publication and loader gates; no RGB/GPU."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import copy
import hashlib
import json
import os
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
import numpy as np

import tools.data.promote_causal_time_sidecar as promote
from tsbpp.causal_replay import CausalReplayContract
from tsbpp.source_stratum_contract import matching_strata


class PromotionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "task.hdf5"
        self.uid = "repo::source/task.hdf5"
        self.xml = '<mujoco><asset><mesh file="/fixture/libero/libero/assets/bowl.msh"/></asset><worldbody><body>' + ''.join(
            f'<joint name="robot0_joint{i}" type="hinge"/>' for i in range(1, 8)) + '</body></worldbody></mujoco>'
        episodes = []
        with h5py.File(self.source, "w") as h:
            data = h.create_group("data")
            data.attrs["bddl_file_name"] = "/fixture/generator/source/task.bddl"
            data.attrs["env_args"] = json.dumps({"env_kwargs": {"bddl_file_name": "/fixture/generator/source/task.bddl", "control_freq": 20}})
            for i in range(25):
                role = "train" if i < 20 else "val"
                demo = data.create_group(f"demo_{i}")
                demo.attrs["model_file"] = self.xml
                if i != 20: demo.attrs["seed"] = i
                qpos = np.arange(12, dtype=float)[:, None] * np.arange(1, 8)[None, :] * .01
                states = np.zeros((12, 15)); states[:, 0] = .25 + np.arange(12) * .05; states[:, 1:8] = qpos
                demo.create_dataset("states", data=states)
                demo.create_dataset("obs/joint_states", data=np.r_[qpos[1:], qpos[-1:]])
                demo["obs/agentview_rgb"] = h5py.ExternalLink("forbidden_rgb.hdf5", "/missing")
                demo["actions"] = h5py.ExternalLink("forbidden_actions.hdf5", "/missing")
                demo["abs_actions"] = h5py.ExternalLink("forbidden_actions.hdf5", "/missing")
                episodes.append({"demo_key": f"demo_{i}", "episode_uid": self.uid + f"::demo_{i}", "role": role, "length": 12})
        self.published = self.root / "task.hdf5.manifest.json"
        self.record = {"status": "success", "verified": True, "split": "train", "canonical_published": True,
            "canonical_path": str(self.source), "task_uid": self.uid, "source_sha256": "raw",
            "source": {"observed_sha256": "raw", "revision": "fixed"}, "episodes": episodes,
            "selection": {"partitions": {role: [e["demo_key"] for e in episodes if e["role"] == role]
                                            for role in ("train", "val", "test")}}}
        self.refresh_manifest()
        item = {"split": "train", "suite": "chain", "task_uid": self.uid, "source_sha256": "raw",
                "revision": "fixed", "relative_path": self.source.name, "path": "source/task.hdf5"}
        self.plan = self.root / "plan.json"
        self.plan.write_text(json.dumps({"files": [item, dict(item, split="test", relative_path="test.hdf5")],
                                        "train_demos_per_task": 20, "validation_demos_per_task": 5}))
        (self.root / "test.hdf5.manifest.json").write_text("INVALID: must not read test manifests")
        signature = {"source_directory": "source", "stored_bddl_parent": "/fixture/generator/source",
                     "env_bddl_parent": "/fixture/generator/source", "initial_state_clocks": [.25],
                     "seed_and_abs_actions_present": [[False, True], [True, True]],
                     "libero_xml_asset_prefixes": ["/fixture/libero/libero/assets/"], "control_hz": 20}
        groups = [{"group_index": i, "signature": copy.deepcopy(signature)} for i in range(13)]
        groups[1]["signature"]["seed_and_abs_actions_present"] = [[True, True]]
        for i in range(2, 13): groups[i]["signature"]["source_directory"] = f"different_{i}"
        self.reviewed = self.root / "reviewed.json"
        self.reviewed.write_text(json.dumps({"metadata_strata": groups,
            "claims": {"macro_post_action_support_for_replayed_uids": True}}))
        self.out = self.root / "bundle"

    def refresh_manifest(self):
        self.record.update(canonical={"sha256": promote.sha(self.source), "bytes": self.source.stat().st_size},
                           output_bytes=self.source.stat().st_size)
        self.published.write_text(json.dumps(self.record))

    def generate(self):
        return promote.generate(self.plan, self.root, self.reviewed, self.out,
                                expected_reviewed_sha256=promote.sha(self.reviewed))

    def load(self):
        return CausalReplayContract(self.out / "manifest.json", expected_sha256=promote.sha(self.out / "manifest.json"))

    def test_full_role_quota_roundtrip_and_missing_seed_val_has_reviewed_class(self):
        m = self.generate()
        self.assertEqual(m["role_counts"], {"train": 20, "val": 5})
        self.assertEqual(m["query_count"], 275)
        self.assertNotIn("evidence_suite_sha256", m)
        contract = self.load()
        for episode in self.record["episodes"]:
            contract.validate_episode(SimpleNamespace(**episode, task_uid=self.uid, path=str(self.source)))
        val = contract.episodes[self.uid + "::demo_20"].source
        self.assertEqual(val["source_stratum_id"], 0)
        self.assertEqual(contract.episodes[self.uid + "::demo_0"].source["source_stratum_id"], 1)
        self.assertFalse(val["per_uid_rgb_verified"])
        self.assertIsNone(val["terminal_success"])

    def test_one_bad_val_joint_rejects_whole_task_and_retains_evidence(self):
        with h5py.File(self.source, "r+") as h: h["data/demo_20/obs/joint_states"][4, 0] += .1
        self.refresh_manifest()
        with self.assertRaisesRegex(ValueError, "No complete task"): self.generate()
        self.assertFalse((self.out / "manifest.json").exists())
        self.assertFalse(list(self.out.glob("*.npz")))
        rows = [json.loads(line) for line in (self.out / "rejected_evidence.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 25)
        self.assertEqual(sum(row["status"] == "rejected" for row in rows), 1)

    def test_unknown_asset_source_is_not_ignored_even_with_known_assets(self):
        with h5py.File(self.source, "r+") as h:
            h["data/demo_22"].attrs["model_file"] = self.xml.replace('</asset>', '<mesh file="/unreviewed/assets/new.msh"/></asset>')
        self.refresh_manifest()
        with self.assertRaisesRegex(ValueError, "No complete task"): self.generate()
        self.assertFalse((self.out / "manifest.json").exists())
        rows = [json.loads(line) for line in (self.out / "rejected_evidence.jsonl").read_text().splitlines()]
        self.assertIn("Unknown saved-source", rows[22]["error"])

    def test_unknown_clock_rejects_whole_task(self):
        with h5py.File(self.source, "r+") as h: h["data/demo_24/states"][6, 0] = h["data/demo_24/states"][5, 0]
        self.refresh_manifest()
        with self.assertRaisesRegex(ValueError, "No complete task"): self.generate()

    def test_existing_output_is_protected(self):
        self.out.mkdir(); sentinel = self.out / "keep"; sentinel.write_text("preserve")
        with patch.object(promote, "audit_task") as audit:
            with self.assertRaises(FileExistsError): self.generate()
            audit.assert_not_called()
        self.assertEqual(sentinel.read_text(), "preserve")

    def test_publication_failure_never_advertises_partial_task(self):
        with patch.object(promote, "write_episode", side_effect=OSError("synthetic full disk")):
            with self.assertRaises(OSError): self.generate()
        self.assertFalse((self.out / "manifest.json").exists())

    def test_source_change_before_commit_prevents_complete_manifest(self):
        original = promote.write_episode
        def mutate_after_write(*args):
            original(*args)
            stat = self.source.stat()
            os.utime(self.source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000))
        with patch.object(promote, "write_episode", side_effect=mutate_after_write):
            with self.assertRaisesRegex(ValueError, "changed before publication"): self.generate()
        self.assertFalse((self.out / "manifest.json").exists())

    def test_self_consistent_rehashed_bad_evidence_is_rejected_by_loader(self):
        self.generate()
        manifest_path = self.out / "manifest.json"
        original_manifest = json.loads(manifest_path.read_text())
        original_rows = [json.loads(line) for line in (self.out / "time_evidence.jsonl").read_text().splitlines()]
        original_entries = [json.loads(line) for line in (self.out / "episodes.jsonl").read_text().splitlines()]
        for kind in ("joint", "source", "role", "clock"):
            rows, entries, manifest = copy.deepcopy(original_rows), copy.deepcopy(original_entries), copy.deepcopy(original_manifest)
            if kind == "joint": rows[0]["joint_alignment"]["exact_pairs"] -= 1
            if kind == "source": rows[0]["source_signature"]["stored_bddl_parent"] = "/new/unreviewed"
            if kind == "role": rows[0]["role"] = "test"
            if kind == "clock": rows[0]["state_time"]["dt_min_median_max"][1] = .1
            encoded = [promote.json_line(row) for row in rows]
            (self.out / "time_evidence.jsonl").write_text('\n'.join(encoded) + '\n')
            for entry, line in zip(entries, encoded): entry["time_evidence_sha256"] = hashlib.sha256(line.encode()).hexdigest()
            (self.out / "episodes.jsonl").write_text(''.join(promote.json_line(e) + '\n' for e in entries))
            manifest["time_evidence_jsonl_sha256"] = promote.sha(self.out / "time_evidence.jsonl")
            manifest["episodes_jsonl_sha256"] = promote.sha(self.out / "episodes.jsonl")
            manifest_path.write_text(json.dumps(manifest))
            with self.subTest(kind=kind), self.assertRaises(ValueError): self.load()

    def test_evidence_type_cannot_silently_downgrade_to_replay_suite(self):
        self.generate(); p = self.out / "manifest.json"; m = json.loads(p.read_text())
        m.pop("evidence_type"); m["evidence_suite_sha256"] = "a" * 64; p.write_text(json.dumps(m))
        with self.assertRaises(ValueError): self.load()

    def test_partial_val_quota_rejected_even_after_rehashing(self):
        self.generate(); p = self.out / "manifest.json"; m = json.loads(p.read_text())
        lines = (self.out / "episodes.jsonl").read_text().splitlines()[:-1]
        (self.out / "episodes.jsonl").write_text('\n'.join(lines) + '\n')
        m.update(episode_count=24, query_count=264, episodes_jsonl_sha256=promote.sha(self.out / "episodes.jsonl"))
        p.write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError, "every frozen"): self.load()


if __name__ == "__main__":
    unittest.main()
