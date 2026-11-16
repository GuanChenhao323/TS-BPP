"""Scoped paired engineering fixture source binding and selection tests."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

from types import SimpleNamespace
import unittest

import torch
from tools.checks.check_joint_paired_memory import distinct_longest_position, SyntheticEngineeringPair
from tsbpp.prompt_pair_supervision import PromptPairRequest


class EngineeringPairTests(unittest.TestCase):
    def test_distinct_longest_keeps_task_and_train_role(self):
        refs = [SimpleNamespace(episode_uid=uid, task_uid=task, role=role, length=length)
                for uid, task, role, length in [('a','task','train',477),
                    ('b','task','train',400), ('c','task','train',451),
                    ('d','task','val',900), ('e','other','train',1000)]]
        self.assertEqual(distinct_longest_position(refs, 0), 2)
        with self.assertRaises(ValueError):
            distinct_longest_position(refs[:1], 0)

    def request(self, **changes):
        fields = dict(prompt_uid='a', query_uids=('q',), eligible_prompt_uids=('b',),
            source_sha256={'a':'a'*64,'b':'b'*64,'q':'c'*64},
            observation_indices=((7,), (19,), (31,), (43,)),
            observation_times=((.4,), (1.,), (1.6,), (2.2,)),
            time_audit_sha256='d'*64, split='train', label_source='weak_obs')
        fields.update(changes)
        return PromptPairRequest(**fields)

    def test_synthetic_fixture_exact_source_query_clock_receipt_binding(self):
        provider = SyntheticEngineeringPair('a','b', ((.05,23.85),(.05,22.55)), 'e'*64)
        pair = provider(self.request())
        self.assertEqual(pair.provenance.prompt_source_sha256, ('a'*64,'b'*64))
        self.assertEqual(pair.provenance.query_source_sha256, ('c'*64,))
        self.assertEqual(pair.provenance.approval_id, 'synthetic-engineering-only-not-semantic-training')
        self.assertTrue(torch.equal(pair.observation_indices, torch.tensor([[7],[19],[31],[43]])))
        self.assertTrue(torch.equal(pair.observation_times, torch.tensor([[.4],[1.],[1.6],[2.2]], dtype=torch.float64)))
        self.assertEqual(pair.confidence.shape, (4,1))
        self.assertEqual(float(pair.prompt_b_windows[3,0,1]),22.55)

    def test_fixture_refuses_wrong_role_primary_alternate_and_supervision(self):
        provider = SyntheticEngineeringPair('a','b', ((0.,2.),(0.,3.)), 'e'*64)
        for changes in ({'split':'validation'},{'prompt_uid':'x'},
                        {'eligible_prompt_uids':()}, {'label_source':'privileged_offline'}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                provider(self.request(**changes))


if __name__ == '__main__':
    unittest.main()
