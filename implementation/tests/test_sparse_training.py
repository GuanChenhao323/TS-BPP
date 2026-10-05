"""Sparse main training semantics, native targets, causal input pool and masks."""
import copy
from contextlib import nullcontext
from unittest.mock import patch
import unittest

import torch

from test_canonical_joint_batch import CanonicalJointBatchTests
from test_temporal_visual import physical_fixture, configure_augmentation
from test_structured_training import make_joint
from test_joint_gradient_execution import _fixed_prediction
from test_libero_joint_runner import LiberoJointRunnerTests, ObservationChecks, POLICY_KEYS
from tsbpp.canonical_joint_batch import QueryStart
from tsbpp.evidence import ExecutionEvidenceEncoder
from tsbpp.logical_batch_gradients import backward_joint_logical_batch
from tsbpp.temporal_visual import StepVisualBatch


def sparse_fixture():
    dense = physical_fixture()
    dense['steps'] = dense['steps'][:1]
    for name in ('observation_quality', 'history_sufficient', 'supervision'):
        if name in dense:
            dense[name] = dense[name][:1]
    raw = dense['steps'][0]
    raw['history']['history_rgb_valid'] = torch.tensor([[False, True, True]]).expand(2, -1).clone()
    dense['comparison_reference']['history']['history_rgb_valid'] = torch.ones(2, 1, dtype=torch.bool)
    compact = copy.deepcopy(dense)
    step = compact['steps'][0]
    reference = compact['comparison_reference']['history']
    cameras = ('agentview_rgb', 'eye_in_hand_rgb')
    images = {key:torch.cat((raw['obs'][key][0],
        dense['comparison_reference']['history']['history_obs'][key][0, 0, -1][None])) for key in cameras}
    compact['frame_pool'] = dict(images=images, source_uids=('source_A',) * 3, source_indices=(2, 3, 1))
    step['frame_pool_indices'] = torch.tensor([[0, 1]]).expand(2, -1).clone()
    step['history']['frame_pool_indices'] = torch.tensor([[-1, 0, 1]]).expand(2, -1).clone()
    reference['frame_pool_indices'] = torch.full((2, 1), 2, dtype=torch.long)
    step['obs'] = {key:value for key,value in step['obs'].items() if key not in cameras}
    step['history']['history_obs'] = {key:value for key,value in step['history']['history_obs'].items() if key not in cameras}
    reference['history_obs'] = {key:value for key,value in reference['history_obs'].items() if key not in cameras}
    return dense, compact


class SparseReaderTests(CanonicalJointBatchTests):
    def test_sparse_preserves_native_target_and_never_materializes_history_rgb(self):
        queries = [QueryStart('train/a::demo_1', 2), QueryStart('train/a::demo_1', 3)]
        dense = self.adapter(unroll_steps=1).build_batch('train/a::demo_0', queries)
        sparse = self.adapter(unroll_steps=1, visual_history='sparse_reference_current').build_batch(
            'train/a::demo_0', queries)
        left, right = dense['steps'][0], sparse['steps'][0]
        torch.testing.assert_close(left['action'], right['action'], rtol=0, atol=0)
        torch.testing.assert_close(left['action_valid'], right['action_valid'], rtol=0, atol=0)
        torch.testing.assert_close(left['meta']['action_source_indices'], right['meta']['action_source_indices'])
        self.assertEqual(set(right['obs']), {'ee_pos', 'ee_ori', 'gripper_states'})
        self.assertEqual(set(right['history']['history_obs']), set(right['obs']))
        self.assertLessEqual(sparse['adapter_diagnostics']['query_unique_camera_images'], 6 * len(queries))
        pool = sparse['frame_pool']
        for camera in self.adapter().rgb_keys:
            actual = pool['images'][camera][right['frame_pool_indices']]
            torch.testing.assert_close(actual, left['obs'][camera], rtol=0, atol=0)
        reference = sparse['comparison_reference']
        self.assertTrue((reference['observation_index'][reference['valid']] <
            right['meta']['observation_index'][reference['valid']]).all())
        self.assertTrue((right['history']['history_offsets'] <= 0).all())
        self.assertLessEqual(int(right['history']['history_rgb_valid'].sum()), 2 * len(queries))


class SparsePolicyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(24)
        torch.set_num_threads(1)

    def test_current_state_is_independent_of_history_even_if_history_is_empty(self):
        encoder = ExecutionEvidenceEncoder(32, 4)
        history = torch.randn(2, 4, 3, 32)
        valid = torch.ones(2, 4, 3, dtype=torch.bool)
        valid[1] = False
        current = torch.randn(2, 10, 32, requires_grad=True)
        args = (torch.tensor([[-.3, -.2, -.1, 0.]]).expand(2, -1), valid,
                torch.zeros(2, 4, dtype=torch.bool))
        first = encoder(history, *args, current_tokens=current)
        second = encoder(history * 5, *args, current_tokens=current)
        torch.testing.assert_close(first['state'], second['state'], atol=0, rtol=0)
        self.assertGreater(float(first['state'][1].detach().abs().sum()), 0)
        first['state'].square().sum().backward()
        self.assertGreater(float(current.grad[1].abs().sum()), 0)

    def test_single_query_has_one_actor_forward_and_no_python_training_runtime(self):
        meta, policy = make_joint()
        configure_augmentation(policy)
        policy.unroll_steps = 1
        policy.obs_encoder.locator_source = 'native_current'
        batch = physical_fixture()
        batch['steps'] = batch['steps'][:1]
        batch['observation_quality'] = batch['observation_quality'][:1]
        batch['history_sufficient'] = batch['history_sufficient'][:1]
        if 'supervision' in batch:
            batch['supervision'] = batch['supervision'][:1]
        with patch.object(policy, '_training_runtime', side_effect=AssertionError('No pointwise runtime')):
            with patch.object(policy, 'diffusion_prediction', side_effect=_fixed_prediction(policy)) as actor:
                result = backward_joint_logical_batch(policy, policy, batch,
                    microbatch_size=2, autocast=nullcontext, visual_protocol=dict(global_seed=0,
                        optimizer_step=0, deduplicate=True, checkpoint_frames=3))
        self.assertEqual(actor.call_count, 1)
        self.assertEqual(result['microbatch_reports'][0]['training_organization'], 'single_query_sparse_causal')
        for module in (policy.obs_encoder.evidence_encoder, policy.obs_encoder.locator,
                       policy.obs_encoder.verifier, policy.obs_encoder.lookup, policy.model):
            gradients = [parameter.grad for parameter in module.parameters() if parameter.grad is not None]
            self.assertTrue(all(torch.isfinite(value).all() for value in gradients))

    def test_locator_current_memory_keeps_previous_current_order(self):
        _, policy = make_joint()
        policy.obs_encoder.locator_source = 'native_current'
        dim = policy.obs_encoder.n_emb
        current = torch.randn(1, policy.obs_encoder.current_token_count, dim)
        history = torch.randn(1, 2, 3, dim)
        offsets = torch.tensor([[-.1, 0.]])
        valid = torch.ones(1, 2, 3, dtype=torch.bool)
        reference = torch.zeros(1, 2, dtype=torch.bool)
        position = policy.obs_encoder.query_position
        first = policy.obs_encoder.evidence_encoder(history, offsets, valid, reference,
            current_tokens=current + position)['state']
        swapped = current.reshape(1, 2, -1, dim).flip(1).reshape_as(current)
        second = policy.obs_encoder.evidence_encoder(history, offsets, valid, reference,
            current_tokens=swapped + position)['state']
        self.assertFalse(torch.allclose(first, second, atol=1e-6, rtol=1e-6))

    def test_compact_pool_matches_new_protocol_repeated_inputs_losses_gradients_and_update(self):
        _, actual = make_joint()
        configure_augmentation(actual)
        actual.unroll_steps = 1
        actual.obs_encoder.locator_source = 'native_current'
        reference = copy.deepcopy(actual)
        dense, compact = sparse_fixture()
        settings = dict(global_seed=0, optimizer_step=0, checkpoint_frames=3)
        torch.manual_seed(90)
        prepared, _ = StepVisualBatch(reference, dense, **settings, deduplicate=False).encode()
        with patch.object(reference, 'diffusion_prediction', side_effect=_fixed_prediction(reference)):
            loss = reference(prepared)
        loss.backward()
        torch.manual_seed(90)
        with patch.object(actual, 'diffusion_prediction', side_effect=_fixed_prediction(actual)):
            result = backward_joint_logical_batch(actual, actual, compact,
                microbatch_size=2, autocast=nullcontext, visual_protocol=dict(settings, deduplicate=True))
        self.assertAlmostEqual(float(loss.detach()), result['loss'], places=6)
        self.assertEqual(result['temporal_visual']['branches']['pool']['unique_frames'], 6)
        for (name,left),(other,right) in zip(reference.named_parameters(), actual.named_parameters()):
            self.assertEqual(name, other)
            self.assertEqual(left.grad is None, right.grad is None, name)
            if left.grad is not None:
                torch.testing.assert_close(left.grad, right.grad, rtol=3e-4, atol=3e-5, msg=name)
        torch.optim.SGD(reference.parameters(), lr=.01).step()
        torch.optim.SGD(actual.parameters(), lr=.01).step()
        for (name,left),(_,right) in zip(reference.named_parameters(), actual.named_parameters()):
            torch.testing.assert_close(left, right, rtol=3e-4, atol=3e-5, msg=name)

    def test_all_heads_receive_loss_only_supervision_gradients(self):
        from test_structured_training import batch_for
        meta, policy = make_joint()
        policy.unroll_steps = 1
        policy.obs_encoder.locator_source = 'native_current'
        batch = batch_for(meta, policy, supervised=True)
        batch['steps'] = batch['steps'][:1]
        policy(batch).backward()
        for name in ('evidence_encoder', 'locator', 'verifier', 'lookup', 'structure_encoder'):
            module = getattr(policy.obs_encoder, name)
            gradients = [value.grad for value in module.parameters() if value.grad is not None]
            self.assertTrue(gradients, name)
            self.assertTrue(all(torch.isfinite(value).all() for value in gradients), name)
            self.assertGreater(sum(float(value.abs().sum()) for value in gradients), 0, name)


class SparseOnlineTests(LiberoJointRunnerTests):
    def test_sparse_native_current_loop_reuses_current_rgb_and_model_reference(self):
        import tempfile
        self.policy.obs_encoder.locator_source = 'native_current'
        self.policy.unroll_steps = 1

        def checker(current, history):
            self.assertEqual(set(current), set(POLICY_KEYS))
            self.assertEqual(set(history['history_obs']), {'ee_pos', 'ee_ori', 'gripper_states'})
            self.assertTrue((history['history_offsets'] <= 0).all())
            self.assertTrue((history['history_rgb_valid'].sum(-1) <= 2).all())
            self.checker_calls.append((current, history))
            return ObservationChecks(1., True, False, True)

        runner = self.runner(checker=checker)
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(self.policy.obs_encoder.current_encoder, 'forward',
                    wraps=self.policy.obs_encoder.current_encoder.forward) as current:
                report = self.run_trial(runner, directory)
        self.assertEqual(report['trials'][0]['status'], 'budget_exhausted')
        self.assertEqual(len(self.checker_calls), 2)
        self.assertEqual(current.call_count, 2)
        self.assertEqual(report['trials'][0]['policy_actions'], 4)
        for _, history in self.checker_calls:
            self.assertTrue((history['history_action_offsets'] <= 0).all())


if __name__ == '__main__':
    unittest.main()
