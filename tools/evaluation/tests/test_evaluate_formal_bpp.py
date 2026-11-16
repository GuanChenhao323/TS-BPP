"""Formal evaluation must follow saved validation choice and complete TEST pool."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import copy
import hashlib
import json
import tempfile
import unittest

from tools.evaluation.evaluate_formal_bpp import bound_evaluation_plan, choose_validation_checkpoint, suite_test_inputs
from tools.audits.audit_eval_prompt_time import sha


class FormalCheckpointChoiceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "checkpoints").mkdir()
        self.chosen = self.root / "checkpoints/epoch=0009-val_loss=0.012345.ckpt"
        self.chosen.write_bytes(b"synthetic checkpoint identity; no model load")
        (self.root / "checkpoints/latest.ckpt").write_bytes(b"final is not validation-selected")
        self.cfg = dict(checkpoint=dict(topk=dict(monitor_key="val_loss", mode="min", k=1)),
                        training=dict(use_ema=True, num_epochs=13, max_train_steps=None))
        self.progress = dict(counters=dict(epoch=13), topk=[{str(self.chosen): .0123452}, {}])

    def test_saved_validation_choice_wins_over_latest(self):
        path, score, epoch = choose_validation_checkpoint(self.root, self.cfg, self.progress, 13)
        self.assertEqual(path, self.chosen)
        self.assertEqual(epoch, 9)
        self.assertEqual(score, .0123452)  # preserve stored full precision, not rounded filename

    def test_incomplete_or_test_selected_training_cannot_enter_formal_eval(self):
        for change in ("epochs", "steps", "test_score", "no_ema", "empty_val"):
            cfg, progress = copy.deepcopy(self.cfg), copy.deepcopy(self.progress)
            if change == "epochs": progress["counters"]["epoch"] = 12
            if change == "steps": cfg["training"]["max_train_steps"] = 20
            if change == "test_score": cfg["checkpoint"]["topk"]["monitor_key"] = "test_mean_score"
            if change == "no_ema": cfg["training"]["use_ema"] = False
            if change == "empty_val": progress["topk"] = [{}, {str(self.chosen): .001}]
            with self.subTest(change=change), self.assertRaises(ValueError):
                choose_validation_checkpoint(self.root, cfg, progress, 13)

    def test_selected_checkpoint_cannot_escape_or_have_nonfinite_score(self):
        outside = self.root / self.chosen.name
        outside.write_bytes(b"unrelated run")
        for path, score in ((outside, .01), (self.chosen, float("nan"))):
            progress = copy.deepcopy(self.progress)
            progress["topk"][0] = {str(path): score}
            with self.subTest(path=path, score=score), self.assertRaises(ValueError):
                choose_validation_checkpoint(self.root, self.cfg, progress, 13)


class CompleteTestPlanTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.plan = self.root / "plan.json"
        self.snapshot = dict(files=[])
        planned = []
        for index in range(10):
            source = self.root / f"test_{index}.hdf5"
            source.write_bytes(b"synthetic identity only")
            manifest = source.with_name(source.name + ".manifest.json")
            manifest.write_text(json.dumps(dict(source_sha256="official", source=dict(revision="fixed"))))
            planned.append(dict(task_uid=str(index), suite="chain", split="test",
                                relative_path=source.name, source_sha256="official", revision="fixed"))
            self.snapshot["files"].append(dict(task_uid=str(index), split="test", path=str(source),
                manifest_path=str(manifest), manifest_sha256=sha(manifest)))
        planned.append(dict(task_uid="training", suite="chain", split="train"))
        self.plan.write_text(json.dumps(dict(files=planned)))
        self.approved = sha(self.plan)

    def inputs(self, snapshot=None):
        return suite_test_inputs(self.plan, sha(self.plan), self.root, "chain",
            self.snapshot if snapshot is None else snapshot, approved_plan_sha256=self.approved)

    def test_missing_task_or_changed_publication_is_rejected(self):
        manifests, tasks = self.inputs()
        self.assertEqual(len(manifests), 10)
        self.assertEqual(tasks, {str(i) for i in range(10)})
        missing = copy.deepcopy(self.snapshot); missing["files"].pop()
        with self.assertRaisesRegex(ValueError, "misses or changes"):
            self.inputs(missing)
        manifest = manifests[0]
        record = json.loads(manifest.read_text()); record["source"]["revision"] = "different"
        manifest.write_text(json.dumps(record))
        self.snapshot["files"][0]["manifest_sha256"] = sha(manifest)
        with self.assertRaisesRegex(ValueError, "approved official source"):
            self.inputs()

    def test_cli_cannot_rehash_a_smaller_test_plan_to_skip_tasks(self):
        plan = json.loads(self.plan.read_text()); plan["files"] = plan["files"][:1]
        self.plan.write_text(json.dumps(plan))
        with self.assertRaisesRegex(ValueError, "Approved complete"):
            self.inputs()

    def test_derived_chain_scope_binds_parent_plan_and_preserves_exact_train_set(self):
        parent = json.loads(self.plan.read_text())
        scope = dict(schema="tsbpp-derived-training-scope-1", not_a_download_plan=True,
            parent_plan=str(self.plan), parent_plan_sha256=self.approved, suite="chain", split="train",
            task_count=1, files=[parent["files"][-1]])
        scope_path = self.root / "scope.json"; scope_path.write_text(json.dumps(scope))
        snapshot = self.root / "snapshot.json"
        snapshot.write_text(json.dumps(dict(plan_path=str(scope_path), plan_sha256=sha(scope_path))))
        bundle = self.root / "bundle.json"
        bundle.write_text(json.dumps(dict(source_snapshot_file=snapshot.name, source_snapshot_sha256=sha(snapshot))))
        selection = dict(suite="chain", task_uids=["training"], plan_sha256=sha(scope_path),
                         causal_sidecar_manifest=str(bundle), causal_sidecar_sha256=sha(bundle))
        (self.root / "selection.json").write_text(json.dumps(selection))
        cfg = dict(training_state=dict(protocol=dict(causal_sidecar_sha256=sha(bundle),
            selection_sha256=hashlib.sha256(json.dumps(selection, sort_keys=True).encode()).hexdigest())))
        self.assertEqual(bound_evaluation_plan(self.root, cfg, "chain"), self.approved)
        scope["files"] = [parent["files"][0]]
        scope_path.write_text(json.dumps(scope))
        with self.assertRaisesRegex(ValueError, "Training plan identity"):
            bound_evaluation_plan(self.root, cfg, "chain")


if __name__ == "__main__":
    unittest.main()
