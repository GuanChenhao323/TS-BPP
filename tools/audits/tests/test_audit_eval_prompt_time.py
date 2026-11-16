"""Real temporary HDF5 evidence audit with unreadable RGB/action payloads."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import json
import unittest

import h5py

import tools.audits.audit_eval_prompt_time as audit
import tools.data.tests.test_promote_causal_time_sidecar as fixtures


class EvalPromptTimeTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.PromotionTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        f = self.fixture
        for episode in f.record["episodes"]:
            episode["role"] = "test"
        names = [e["demo_key"] for e in f.record["episodes"]]
        f.record["split"] = "test"
        f.record["selection"] = dict(source_demo_count=len(names), source_demo_names=names,
                                      partitions=dict(train=[], val=[], test=names))
        f.refresh_manifest()
        plan = json.loads(f.plan.read_text())
        plan["files"][0]["split"] = "test"
        plan["files"][1]["split"] = "train"  # unreadable manifest must not enter TEST audit
        f.plan.write_text(json.dumps(plan))

    def run_audit(self):
        f = self.fixture
        return audit.audit(f.plan, audit.sha(f.plan), f.root, f.out)

    def test_complete_pool_is_pending_not_a_published_contract(self):
        result = self.run_audit()
        self.assertEqual(result["episode_count"], 25)
        self.assertEqual(result["counts"], dict(passed=25, joint_pairs=275, exact_joint_pairs=275))
        self.assertFalse(result["usable_causal_contract"])
        self.assertFalse(result["rgb_action_payload_read"])
        self.assertFalse((self.fixture.out / "manifest.json").exists())
        self.assertFalse(list(self.fixture.out.glob("*.npz")))
        rows = [json.loads(line) for line in (self.fixture.out / "time_evidence.jsonl").read_text().splitlines()]
        self.assertTrue(all(row["role"] == "test" and not row["macro_protocol_reviewed"] for row in rows))

    def test_bad_joint_is_reported_without_approving_or_dropping_the_episode(self):
        f = self.fixture
        with h5py.File(f.source, "r+") as handle:
            handle["data/demo_0/obs/joint_states"][3, 1] += 0.2
        f.refresh_manifest()
        result = self.run_audit()
        self.assertEqual(result["counts"]["rejected"], 1)
        self.assertEqual(result["episode_count"], 25)
        self.assertEqual(result["rejected_uids"], [f.uid + "::demo_0"])
        self.assertFalse(result["usable_causal_contract"])

    def test_incomplete_or_mixed_test_pool_is_rejected_before_arrays(self):
        f = self.fixture
        f.record["episodes"][0]["role"] = "train"
        f.refresh_manifest()
        with self.assertRaisesRegex(ValueError, "full prompt pool"):
            self.run_audit()
        self.assertFalse(f.out.exists())


if __name__ == "__main__":
    unittest.main()
