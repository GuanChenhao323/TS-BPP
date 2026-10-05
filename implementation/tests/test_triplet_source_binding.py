"""Full native small-policy triplet regression with synthetic source records."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import torch

from tsbpp.prompt_pair_supervision import (
    EquivalentPromptPair, EquivalentPromptPairManifest, EquivalentPromptPairProvenance,
)
from tsbpp.structured_training import reviewed_pair_weights
from test_structured_training import make_joint, batch_for, prompt_inputs


def triplet_batch(meta, policy):
    batch = batch_for(meta, policy)
    batch['steps'] = batch['steps'][:1]
    batch.update(
        paired_prompt_uid='p2', third_prompt_uid='p3',
        paired_training_prompt_encoding=policy.encode_training_prompt(prompt_inputs(meta)),
        third_training_prompt_encoding=policy.encode_training_prompt(prompt_inputs(meta)),
        adapter_diagnostics=dict(
            role='train', task_uid='task-A', time_contract_sha256='e' * 64,
            prompt_source_sha256='b' * 64, paired_prompt_source_sha256='f' * 64,
            third_prompt_source_sha256='8' * 64, query_source_sha256=('c' * 64, 'd' * 64)))
    for role in ('paired', 'third'):
        alternate = batch[role + '_prompt_uid']
        source = batch['adapter_diagnostics']
        provenance = EquivalentPromptPairProvenance(
            ('p', alternate), ('b' * 64, source[role + '_prompt_source_sha256']),
            batch['query_uids'], source['query_source_sha256'], '9' * 64, 'e' * 64,
            'synthetic-triplet-only', 'train', 'task-A', EquivalentPromptPairManifest.BASIS,
            .2, ('motion-p', 'motion-' + alternate), ('fingerprint-p', 'fingerprint-' + alternate))
        pair = EquivalentPromptPair(
            provenance, torch.stack([s.observation_index for s in batch['steps']]),
            torch.stack([s.observation_time for s in batch['steps']]), torch.ones(1, 2))
        batch['pair_supervision' if role == 'paired' else 'third_pair_supervision'] = pair
    policy.approved_prompt_pairs = {'9' * 64: 'synthetic-triplet-only'}
    return batch


class TripletSourceBindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(157)
        self.meta, self.policy = make_joint(supervision_mode='weak_progress')
        self.policy.unroll_steps = 1
        self.policy.obs_encoder.locator_source = 'native_current'
        self.batch = triplet_batch(self.meta, self.policy)

    def test_full_triplet_forward_backward_checks_actual_roles_and_reaches_cycle_loss(self):
        encoded = (self.batch['steps'][0].context.encoding,
                   self.batch['paired_training_prompt_encoding'],
                   self.batch['third_training_prompt_encoding'])
        for item in encoded:
            item.diagnostics['progress_embeddings'].retain_grad()
        with patch('tsbpp.structured_training.reviewed_pair_weights',
                   wraps=reviewed_pair_weights) as checked:
            loss = self.policy(self.batch)
            loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual([c.kwargs['alternate_role'] for c in checked.call_args_list],
                         ['paired', 'third'])
        for call, alternate in zip(checked.call_args_list, encoded[1:]):
            self.assertIs(call.args[1], self.batch)
            self.assertIs(call.args[2][0], encoded[0])
            self.assertIs(call.args[2][1], alternate)
        report = self.policy.get_training_report()
        self.assertEqual(report['progress_alignment']['status'], 'active_triplet')
        self.assertEqual(set(report['progress_alignment']['pair_reports']), {'ab', 'ac', 'bc'})
        self.assertGreater(report['denominators']['action'], 0)
        self.assertGreater(report['denominators']['progress'], 0)
        for item in encoded:
            gradient = item.diagnostics['progress_embeddings'].grad
            self.assertIsNotNone(gradient)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertTrue(bool(gradient.any()))
        self.assertEqual((self.batch['paired_prompt_uid'], self.batch['third_prompt_uid']), ('p2', 'p3'))

    def rejected_record(self, role, **fields):
        key = 'pair_supervision' if role == 'paired' else 'third_pair_supervision'
        pair = self.batch[key]
        changed = dict(self.batch)
        changed[key] = replace(pair, provenance=replace(pair.provenance, **fields))
        with self.assertRaises(ValueError):
            self.policy(changed)

    def test_third_identity_cannot_be_replaced_by_second(self):
        self.rejected_record('third', prompt_uids=('p', 'p2'))

    def test_third_hash_cannot_be_second_or_self_declared_other_hash(self):
        for digest in ('f' * 64, '0' * 64):
            with self.subTest(digest=digest):
                self.rejected_record('third', prompt_source_sha256=('b' * 64, digest))

    def test_primary_pair_identity_and_hash_tampering_still_fail(self):
        self.rejected_record('paired', prompt_uids=('p', 'p3'))
        self.rejected_record('paired', prompt_source_sha256=('b' * 64, '8' * 64))

    def test_actual_batch_source_records_are_the_independent_expectation(self):
        changed = dict(self.batch)
        changed['adapter_diagnostics'] = dict(self.batch['adapter_diagnostics'],
                                             third_prompt_source_sha256='0' * 64)
        with self.assertRaisesRegex(ValueError, 'task/source/time'):
            self.policy(changed)

    def test_duplicate_third_primary_second_or_query_are_rejected(self):
        for uid in ('p', 'p2', 'q0'):
            with self.subTest(uid=uid):
                changed = dict(self.batch, third_prompt_uid=uid)
                pair = self.batch['third_pair_supervision']
                changed['third_pair_supervision'] = replace(
                    pair, provenance=replace(pair.provenance, prompt_uids=('p', uid)))
                with self.assertRaises(ValueError):
                    self.policy(changed)

    def test_task_split_clock_authorization_and_independence_checks_are_preserved(self):
        for role in ('paired', 'third'):
            for fields in (dict(task_uid='other-task'), dict(split='validation'),
                           dict(time_audit_sha256='0' * 64), dict(approval_id='not-approved'),
                           dict(source_group_ids=('same', 'same'))):
                with self.subTest(role=role, fields=fields):
                    self.rejected_record(role, **fields)


if __name__ == '__main__':
    unittest.main()
