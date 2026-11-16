"""CPU-only publishing tests; all reviews/replays here are synthetic fixtures.

The tiny canonical byte fixtures exercise pinned source-file verification;
neither these tests nor the publisher infer a physical claim from those bytes.
The lowdim/RGB evidence is supplied by earlier, separately reviewed tools.
"""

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

import numpy as np

import tools.data.publish_eval_time_contract as publisher
import tools.evaluation.run_eval_time_replay as replay
from tools.evaluation.tests.test_run_eval_time_replay import dump, make_audit, publish as write_audit
from tsbpp.causal_replay import CausalReplayContract


class PublishEvalTimeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="tsbpp-publish-eval-test-")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.audit = make_audit(self.base)
        by_task = {}
        for index, task in enumerate(self.audit["snapshot"]["files"]):
            source = Path(task["path"])
            source.parent.mkdir(exist_ok=True)
            source.write_bytes(f"Synthetic canonical hash fixture {index:02d}; not a physical replay".encode())
            stat = source.stat()
            task["source_stat"] = dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
            task["canonical_sha256_recorded"] = replay.sha(source)
            for j, episode in enumerate(task["episodes"]):
                episode["length"] = 20 + index % 3 + j % 2
            record = dict(task_uid=task["task_uid"], split="test", status="success", verified=True,
                canonical_published=True, canonical_path=task["path"],
                canonical=dict(sha256=task["canonical_sha256_recorded"], bytes=stat.st_size),
                episodes=task["episodes"], selection=dict(source_demo_count=50,
                    source_demo_names=[e["demo_key"] for e in task["episodes"]]))
            dump(Path(task["manifest_path"]), record)
            task["manifest_sha256"] = replay.sha(task["manifest_path"])
            by_task[task["task_uid"]] = task
        for row in self.audit["rows"]:
            task = by_task[row["task_uid"]]
            episode = next(e for e in task["episodes"] if e["episode_uid"] == row["source_uid"])
            row.update(source_hash=task["manifest_sha256"], raw_length=episode["length"])
            row["joint_alignment"].update(pairs=episode["length"] - 1, exact_pairs=episode["length"] - 1)
        self.audit_sha = write_audit(self.audit)
        self.plan = replay.build_plan(self.audit["metadata"], self.audit_sha,
            runtime_metadata_dir=self.audit["metadata"], source_bpp_root=self.audit["bpp"], bpp_root=self.audit["bpp"])
        self.plan_path = self.base / "plan.json"
        dump(self.plan_path, self.plan)
        self.suite_path = self.base / "replays" / "suite.json"
        runs = []
        for index, item in enumerate(self.plan["selected"]):
            report_path = self.suite_path.parent / f"replay_{index:02d}.json"
            dump(report_path, self.report(item))
            runs.append(dict(episode_uid=item["episode_uid"], group_index=item["group_index"], role="test",
                status="completed_diagnostic_only", exit_code=0, output=str(report_path), report_sha256=replay.sha(report_path)))
        self.suite = dict(schema="tsbpp-eval-time-replay-suite-1", status="completed_diagnostic_only",
            plan_path=str(self.plan_path), plan_sha256=replay.sha(self.plan_path), plan=self.plan,
            runs=runs, usable_causal_contract=False, semantic_labels_generated=False, training_or_normalizer_fitting=False)
        dump(self.suite_path, self.suite)
        self.review_path = self.base / "review" / "reviewed_sources.json"
        self.review_path.parent.mkdir()
        receipt = self.review_path.parent / "source_review.md"
        receipt.write_text("Synthetic test-only written review. This is not real physical evidence.\n")
        self.review = dict(schema_version=publisher.REVIEW_SCHEMA, status="reviewed",
            source_snapshot_sha256=self.audit["summary"]["snapshot_sha256"], audit_summary_sha256=self.audit_sha,
            replay_suite_sha256=replay.sha(self.suite_path), replay_plan_sha256=replay.sha(self.plan_path),
            protocol_assumption=publisher.PROTOCOL_ASSUMPTION, per_uid_rgb_verified=False, semantic_labels_generated=False,
            review_method="Synthetic unit-test fixture only", reviewed_utc="2026-10-01T00:00:00+00:00",
            metadata_strata=[dict(group_index=group["group_index"],
                source_signature=copy.deepcopy(group["signature"]), signature=publisher.review_signature(group["signature"]),
                reviewed_task_uids=group["task_uids"], macro_post_action_supported=True,
                review_conclusion="Synthetic fixture approves only the macro time mapping for this group.",
                evidence_files=[dict(file=receipt.name, sha256=replay.sha(receipt))])
                for group in self.audit["groups"]["groups"]])
        dump(self.review_path, self.review)

    def report(self, item):
        windows = []
        for anchor in item["anchors"]:
            steps = []
            for index in range(anchor, min(anchor + 2, item["raw_length"])):
                comparisons = {str(offset): dict(source_index=index + offset, errors={camera: dict(
                    raw=dict(comparable=True, mae=9.0), vertical_flip_diagnostic=dict(comparable=True, mae=4.0))
                    for camera in ("agentview_rgb", "eye_in_hand_rgb")})
                    for offset in (-1, 0, 1) if 0 <= index + offset < item["raw_length"]}
                steps.append(dict(action_index=index, before_vs_source=copy.deepcopy(comparisons),
                                  after_vs_source=copy.deepcopy(comparisons)))
            windows.append(dict(anchor=anchor, settle_steps=0, steps=steps))
        return dict(schema_version="tsbpp-libero-alignment-probe-1", status="completed_diagnostic_only",
            source_stat_unchanged=True, time_contract_verified=False, source_path=item["canonical_path"],
            demo=item["demo_key"], bddl_path=item["bddl_path"], bddl_sha256=item["bddl_sha256"],
            script_sha256=self.plan["probe_sha256"],
            source_stat_before=dict(size_bytes=item["source_stat"]["bytes"], mtime_ns=item["source_stat"]["mtime_ns"]),
            input_contract=dict(demo_length=item["raw_length"], action_key="actions", control_hz=20,
                                stored_xml_sha256=item["model_xml_sha256"], anchors=item["anchors"]), windows=windows)

    def repin(self):
        """Simulate intentional input edits with fresh hashes, not hidden tampering."""
        dump(self.plan_path, self.plan)
        self.suite.update(plan=copy.deepcopy(self.plan), plan_sha256=replay.sha(self.plan_path))
        dump(self.suite_path, self.suite)
        self.review.update(replay_suite_sha256=replay.sha(self.suite_path), replay_plan_sha256=replay.sha(self.plan_path))
        dump(self.review_path, self.review)

    def publish(self, out=None):
        return publisher.publish(self.audit["metadata"], self.audit_sha, self.review_path, replay.sha(self.review_path),
            self.suite_path, replay.sha(self.suite_path), out or self.base / "published")

    def test_complete_pool_roundtrip_preserves_raw_audit_and_rejects_training_consumer(self):
        manifest = self.publish()
        out = self.base / "published"
        self.assertEqual(manifest["episode_count"], 1000)
        self.assertEqual(manifest["task_count"], 20)
        self.assertFalse((out / "manifest.pending.json").exists())
        self.assertEqual((out / "raw_time_evidence.jsonl").read_bytes(),
                         (self.audit["metadata"] / "time_evidence.jsonl").read_bytes())
        original = {json.loads(line)["source_uid"]: line for line in
                    (out / "raw_time_evidence.jsonl").read_bytes().splitlines()}
        for line in (out / "time_evidence.jsonl").read_bytes().splitlines():
            row = json.loads(line)
            self.assertEqual(row["original_time_evidence_row_sha256"], hashlib.sha256(original[row["source_uid"]]).hexdigest())
            self.assertEqual(row["source_signature"], json.loads(original[row["source_uid"]])["source_signature"])
            self.assertTrue(row["macro_protocol_reviewed"])
        contract = publisher.EvalCausalReplayContract(out / "manifest.json", expected_sha256=replay.sha(out / "manifest.json"))
        total = 0
        for task in self.audit["snapshot"]["files"]:
            refs = [SimpleNamespace(path=task["path"], task_uid=task["task_uid"], **e) for e in task["episodes"]]
            contract.validate_task_episodes(refs)
            for ref in refs:
                indices = contract.validate_episode(ref)
                np.testing.assert_array_equal(indices.obs_source_index, np.arange(ref.length - 1))
                np.testing.assert_array_equal(indices.act_source_index, np.arange(1, ref.length))
                np.testing.assert_array_equal(indices.history_end_index, np.arange(ref.length - 1))
                self.assertEqual(indices.terminal_obs_source_index, ref.length - 1)
                self.assertEqual(indices.action_has_stored_pre_obs.tolist(), [False] + [True] * (ref.length - 1))
                self.assertIsNone(indices.source["terminal_success"])
                self.assertFalse(indices.source["effect_labels_generated"])
                total += indices.logical_length
        self.assertEqual(total, manifest["query_count"])
        with self.assertRaises(ValueError):
            CausalReplayContract(out / "manifest.json", expected_sha256=replay.sha(out / "manifest.json"))
        validation = json.loads((out / "validation.json").read_text())
        self.assertTrue(validation["canonical_sha256_verified"])
        self.assertEqual(validation["episode_count"], 1000)
        self.assertFalse(validation["gpu_used"])
        self.assertFalse(list(out.glob("*.hdf5")))
        # Finite but uninformative tied RGB rankings do not themselves reject
        # or approve anything; the independently pinned review is mandatory.
        self.assertEqual(len(list(out.glob("episode_*.npz"))), 1000)

    def test_completed_replay_never_promotes_pending_or_missing_written_review(self):
        original = copy.deepcopy(self.review)
        for key, value in (("status", "pending_independent_source_review"), ("review_method", ""),
                           ("reviewed_utc", ""), ("replay_suite_sha256", "0" * 64),
                           ("protocol_assumption", "Automatically pass on exit zero")):
            self.review = copy.deepcopy(original)
            self.review[key] = value
            dump(self.review_path, self.review)
            with self.subTest(field=key), self.assertRaises(ValueError):
                self.publish()
            self.assertFalse((self.base / "published").exists())

    def test_review_cannot_drop_test_source_identity_group_or_receipt(self):
        original = copy.deepcopy(self.review)
        for kind in ("directory", "signature", "group", "task", "conclusion", "receipt", "traversal", "collision"):
            self.review = copy.deepcopy(original)
            group = self.review["metadata_strata"][0]
            if kind == "directory":
                group["source_signature"]["source_directory"] = "train_source"
            elif kind == "signature":
                group["signature"]["initial_state_clocks"].append(999)
            elif kind == "group":
                self.review["metadata_strata"].pop()
            elif kind == "task":
                group["reviewed_task_uids"].pop()
            elif kind == "conclusion":
                group["review_conclusion"] = ""
            elif kind == "receipt":
                group["evidence_files"][0]["sha256"] = "0" * 64
            elif kind == "traversal":
                group["evidence_files"][0]["file"] = "../source_review.md"
            else:
                source = self.review_path.parent / "manifest.json"
                source.write_text("Explicit synthetic review")
                group["evidence_files"] = [dict(file=source.name, sha256=replay.sha(source))]
            dump(self.review_path, self.review)
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.publish()
            self.assertFalse((self.base / "published").exists())

    def test_rehashed_incomplete_or_changed_fixed_replay_cannot_be_published(self):
        original_suite, original_plan = copy.deepcopy(self.suite), copy.deepcopy(self.plan)
        for kind in ("missing", "duplicate", "failed", "anchors", "settle", "source"):
            self.suite, self.plan = copy.deepcopy(original_suite), copy.deepcopy(original_plan)
            if kind == "missing":
                self.suite["runs"].pop()
            elif kind == "duplicate":
                self.suite["runs"][0] = self.suite["runs"][1]
            elif kind == "failed":
                self.suite["runs"][0]["exit_code"] = 1
            elif kind == "anchors":
                self.plan["selected"][0]["anchors"][2] = 4
            elif kind == "settle":
                self.plan["settle_steps"] = 1
            else:
                self.plan["selected"][0]["canonical_sha256_recorded"] = "0" * 64
            self.repin()
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.publish()
            self.assertFalse((self.base / "published").exists())

    def test_rehashed_probe_omission_and_source_change_rejected(self):
        run = self.suite["runs"][0]
        path = Path(run["output"])
        original = json.loads(path.read_text())
        for kind in ("camera", "offset", "step", "nan", "source", "length", "xml"):
            report = copy.deepcopy(original)
            step = report["windows"][1]["steps"][0]
            if kind == "camera":
                del step["before_vs_source"]["0"]["errors"]["eye_in_hand_rgb"]["raw"]
            elif kind == "offset":
                del step["after_vs_source"]["1"]
            elif kind == "step":
                report["windows"][1]["steps"].pop()
            elif kind == "nan":
                step["before_vs_source"]["0"]["errors"]["agentview_rgb"]["raw"]["mae"] = float("nan")
            elif kind == "source":
                report["source_path"] = "/wrong/test.hdf5"
            elif kind == "length":
                report["input_contract"]["demo_length"] += 1
            else:
                report["input_contract"]["stored_xml_sha256"] = "0" * 64
            dump(path, report)
            run["report_sha256"] = replay.sha(path)
            self.repin()
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.publish()
            self.assertFalse((self.base / "published").exists())

    def test_changed_canonical_bytes_fail_even_if_stat_preserved_and_never_publish_manifest(self):
        source = Path(self.audit["snapshot"]["files"][0]["path"])
        stat = source.stat()
        original = source.read_bytes()
        source.write_bytes(b"X" + original[1:])
        os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, "canonical SHA256 mismatch"):
            self.publish()
        out = self.base / "published"
        self.assertFalse((out / "manifest.json").exists())
        failed = out / "manifest.pending.json"
        self.assertEqual(json.loads(failed.read_text())["status"], "validation_failed")
        with self.assertRaises(ValueError):
            publisher.EvalCausalReplayContract(failed, expected_sha256=replay.sha(failed))
        self.assertEqual(source.read_bytes(), b"X" + original[1:])

    def test_existing_directory_is_never_touched(self):
        out = self.base / "already_exists"
        out.mkdir()
        marker = out / "preserved.txt"
        marker.write_text("original")
        with self.assertRaises(FileExistsError):
            self.publish(out)
        self.assertEqual(marker.read_text(), "original")
        self.assertEqual(list(out.iterdir()), [marker])


if __name__ == "__main__":
    unittest.main()
