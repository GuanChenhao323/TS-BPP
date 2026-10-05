"""Actual native CPU engineering tests of the separately named X10.2 control.

Random tiny native/timm/diffusion weights are used, with no download, checkpoint
publication, simulator action, or task-success claim. The fake environment only
tests dispatch accounting and actual input timing; it is not a LIBERO rollout.
"""
import copy
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from diffusers import DDPMScheduler
from diffusers.training_utils import EMAModel
from timm.layers import AttentionPoolLatent

from behavior_prompting.train_network.model.prompt.prompt_obs_encoder import PairPromptObsEncoder, PairPromptTransformerTokenizer
from behavior_prompting.train_network.utils.training_utils import validate_optimizer_parameters
from test_structured_obs_encoder import make_native, make_normalizer, make_obs
from tsbpp.libero_joint_runner import RAW_KEYS, _ObservedHistory
from omegaconf import OmegaConf
from bpp_controls.workspace import HistoryMatchedWorkspace

from bpp_controls.history_encoder import HistoryMatchedObsEncoder
from bpp_controls.history_policy import HistoryMatchedDiffusionPolicy
from bpp_controls.libero_runner import ControlTrial, LiberoHistoryControlRunner, ReviewedControlPrompt
from bpp_controls.logical_batch import backward_control_batch


def fixture_control(*, normalizer=True):
    meta, previous = make_native()
    visual = previous.obs_encoder.receding_obs_encoder
    pool = AttentionPoolLatent(in_features=32, embed_dim=32, out_features=32,
                              num_heads=4, mlp_ratio=2, pool_type='token')
    tokenizer = PairPromptTransformerTokenizer(meta, visual, 32, False,
        merge_prompt_tokens='obs_and_action', prompt_attention_pool=pool)
    pair = PairPromptObsEncoder(meta, tokenizer, flatten_output=True, n_emb=32,
        prompt_with_obs_decoder_n_head=4, prompt_with_obs_decoder_n_layer=1,
        p_drop_attn=0, use_attention_sink=True)
    encoder = HistoryMatchedObsEncoder(pair, history_heads=4, history_layers=1)
    policy = HistoryMatchedDiffusionPolicy(meta, DDPMScheduler(num_train_timesteps=4, clip_sample=False),
        encoder, num_inference_steps=2, diffusion_step_embed_dim=16, down_dims=(16, 32),
        n_groups=4, input_pertub=.1, unroll_steps=4)
    if normalizer:
        policy.set_normalizer(make_normalizer(meta, affine=True))
    return meta, policy


def canonical_prompt(meta):
    count, ca = 3, meta['prompt_chunk_n_actions']
    valid = torch.ones(count, ca, dtype=torch.bool)
    valid[-1, -1] = False
    times = torch.arange(count * ca, dtype=torch.float64).reshape(count, ca) * .05 + .05
    times[~valid] = float('nan')
    return dict(chunk_obs={key: torch.rand(count, *spec['shape']) for key, spec in meta['obs'].items()},
        actions=torch.rand(count, ca, 10), action_valid=valid, chunk_valid=valid.any(-1),
        obs_times={key: torch.arange(count, dtype=torch.float64) * ca * .05 for key in meta['obs']},
        action_times=times, terminal_obs={key: torch.rand(*spec['shape']) for key, spec in meta['obs'].items()},
        terminal_time=torch.tensor(.3, dtype=torch.float64))


def causal_batch(meta, *, size=2):
    steps = []
    for index in range(4):
        obs = make_obs(meta, size)
        history = dict(history_obs={key: value[:, None].expand(size, 3, *value.shape[1:]).clone()
                                    for key, value in obs.items()},
            history_pair_valid=torch.ones(size, 3, 2, dtype=torch.bool),
            history_offsets=torch.tensor([[-.2, -.1, 0.]]).expand(size, -1).clone(),
            history_action_exec=torch.rand(size, 3, 10),
            history_action_valid=torch.ones(size, 3, dtype=torch.bool),
            history_action_offsets=torch.tensor([[-.25, -.15, -.05]]).expand(size, -1).clone())
        action_valid = torch.ones(size, meta['action']['horizon'], dtype=torch.bool)
        action_valid[-1, -2:] = False
        steps.append(dict(obs=obs, history=history,
            action=torch.rand(size, meta['action']['horizon'], 10), action_valid=action_valid,
            meta=dict(query_valid=torch.ones(size, dtype=torch.bool))))
    return dict(steps=steps, prompt=canonical_prompt(meta), prompt_uid='train_prompt',
                query_uids=tuple('train_query_' + str(row) for row in range(size)))


class HistoryControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(21)
        self.meta, self.policy = fixture_control()
        self.policy.eval()
        self.batch = causal_batch(self.meta)

    def test_missing_success_evaluation_is_refused_before_native_run(self):
        workspace = HistoryMatchedWorkspace.__new__(HistoryMatchedWorkspace)
        workspace.cfg = OmegaConf.create({
            'checkpoint': {'topk': {'monitor_key': 'unseen_test_mean_score'}},
            'training': {'rollout_every': -1}})
        with patch('bpp_controls.workspace.TrainPolicyWorkspace.run') as native_run:
            with self.assertRaisesRegex(ValueError, 'integrated control task evaluation'):
                workspace.run()
            native_run.assert_not_called()

    def condition(self, batch):
        encoding = self.policy.encode_training_prompt(batch['prompt'])
        step = batch['steps'][0]
        with self.policy.obs_encoder.condition(encoding, self.policy.normalized_history(step['history'])):
            return self.policy.obs_encoder(self.policy.normalizer.normalize(step['obs']))[0]

    def test_terminal_actionless_native_lookup_width_and_padding_invariance(self):
        prompt = self.batch['prompt']
        encoding = self.policy.encode_training_prompt(prompt)
        self.assertEqual((encoding.source_chunks, encoding.real_actions), (3, 5))
        self.assertEqual(encoding.memory.shape, (1, 4, 32))
        self.assertEqual(self.condition(self.batch).shape, (2, 20 * 32))
        altered = copy.deepcopy(self.batch)
        altered['prompt']['actions'][~prompt['action_valid']] = float('nan')
        torch.testing.assert_close(self.policy.encode_training_prompt(altered['prompt']).memory,
                                   encoding.memory, rtol=0, atol=0)
        altered = copy.deepcopy(self.batch)
        altered['prompt']['terminal_obs']['ee_pos'] += 7.
        self.assertFalse(torch.equal(self.policy.encode_training_prompt(altered['prompt']).memory, encoding.memory))
        self.assertIs(self.policy.obs_encoder.current_encoder, self.policy.obs_encoder.native_pair.obs_encoder.receding_obs_encoder)

    def test_clock_access_and_causal_action_refusal(self):
        first = self.condition(self.batch)
        altered = copy.deepcopy(self.batch)
        altered['steps'][0]['history']['history_action_offsets'][0, 0] = -.19
        with self.assertRaisesRegex(ValueError, 'complete by its observation'):
            self.condition(altered)
        altered = copy.deepcopy(self.batch)
        altered['steps'][0]['history']['history_offsets'] *= 2.
        altered['steps'][0]['history']['history_action_offsets'] *= 2.
        self.assertFalse(torch.equal(first, self.condition(altered)))
        altered = copy.deepcopy(self.batch)
        altered['steps'][0]['history']['history_action_exec'] += 10.
        self.assertFalse(torch.equal(first, self.condition(altered)))
        altered = copy.deepcopy(self.batch)
        altered['prompt']['action_times'][altered['prompt']['action_valid']] *= 2.
        altered['prompt']['terminal_time'] *= 2.
        self.assertFalse(torch.equal(first, self.condition(altered)))
        altered['prompt']['terminal_time'].fill_(0.)
        with self.assertRaisesRegex(ValueError, 'real later terminal'):
            self.condition(altered)

    def test_label_target_quality_pair_isolation_and_invalid_history_padding(self):
        baseline = self.condition(self.batch)
        altered = copy.deepcopy(self.batch)
        altered.update(supervision={'oracle_stage': torch.tensor([99])}, pair_supervision={'effect': 'not_consumed'},
                       observation_quality=torch.ones(4, 2), history_sufficient=torch.ones(4, 2, dtype=torch.bool))
        torch.manual_seed(55)
        original_loss = self.policy(self.batch)
        torch.manual_seed(55)
        torch.testing.assert_close(original_loss, self.policy(altered), rtol=0, atol=0)
        altered['steps'][0]['action'].fill_(12345.)
        torch.testing.assert_close(baseline, self.condition(altered), rtol=0, atol=0)
        altered = copy.deepcopy(self.batch)
        history = altered['steps'][0]['history']
        history['history_pair_valid'][:, 0] = False
        history['history_action_valid'][:, 0] = False
        expected = self.condition(altered)
        for value in history['history_obs'].values():
            value[:, 0] = float('nan')
        history['history_action_exec'][:, 0] = float('nan')
        torch.testing.assert_close(expected, self.condition(altered), rtol=0, atol=0)

    def test_masked_bc_real_native_backward_optimizer_and_EMA(self):
        self.meta, self.policy = fixture_control(normalizer=False)
        self.policy.train()
        optimizer = self.policy.get_optimizer(lr=1e-4, weight_decay=1e-6)
        validate_optimizer_parameters(optimizer, self.policy)
        self.policy.set_normalizer(make_normalizer(self.meta, affine=True))
        grouped = [id(parameter) for group in optimizer.param_groups for parameter in group['params']]
        self.assertEqual(len(grouped), len(set(grouped)))
        native_trainable = {id(parameter) for parameter in self.policy.obs_encoder.native_pair.parameters()
                            if parameter.requires_grad}
        self.assertTrue(native_trainable <= set(grouped))
        ema = EMAModel(self.policy.parameters(), decay=.9)
        record = backward_control_batch(self.policy, self.policy, self.batch,
                                       microbatch_size=1, autocast=nullcontext)
        self.assertEqual(record['action_target_count'], 56)
        self.assertTrue(np.isfinite(record['loss']))
        for name in ('history_features', 'history_temporal', 'history_readout', 'native_pair'):
            parameters = getattr(self.policy.obs_encoder, name).parameters()
            self.assertTrue(any(parameter.grad is not None and bool(parameter.grad.any()) for parameter in parameters))
        before = copy.deepcopy(self.policy.state_dict())
        optimizer.step()
        ema.step(self.policy.parameters())
        self.assertTrue(any(not torch.equal(before[key], value) for key, value in self.policy.state_dict().items()))
        self.assertEqual(ema.optimization_step, 1)

    def test_full_vs_microbatch_exact_support_and_all_gradients(self):
        first, second = copy.deepcopy(self.policy), copy.deepcopy(self.policy)
        first.train()
        second.train()
        torch.manual_seed(991)
        full = backward_control_batch(first, first, self.batch, microbatch_size=2, autocast=nullcontext)
        torch.manual_seed(991)
        split = backward_control_batch(second, second, self.batch, microbatch_size=1, autocast=nullcontext)
        self.assertEqual(full['action_target_count'], split['action_target_count'])
        self.assertAlmostEqual(full['loss'], split['loss'], places=5)
        for (name, left), (other, right) in zip(first.named_parameters(), second.named_parameters()):
            self.assertEqual(name, other)
            self.assertEqual(left.grad is None, right.grad is None, name)
            if left.grad is not None:
                torch.testing.assert_close(left.grad, right.grad, rtol=2e-4, atol=3e-6, msg=name)

    def test_future_target_padding_and_all_failed_BC_are_not_admitted(self):
        first = copy.deepcopy(self.batch)
        second = copy.deepcopy(first)
        for step in second['steps']:
            step['action'][~step['action_valid']] = float('nan')
        torch.manual_seed(10)
        left = self.policy(first)
        torch.manual_seed(10)
        right = self.policy(second)
        torch.testing.assert_close(left, right, rtol=0, atol=0)
        for step in second['steps']:
            step['action_valid'].fill_(False)
        with self.assertRaisesRegex(ValueError, 'actual BC support'):
            backward_control_batch(self.policy, self.policy, second, microbatch_size=1, autocast=nullcontext)

    def test_one_empty_microbatch_preserves_full_loss_and_all_gradients(self):
        batch = copy.deepcopy(self.batch)
        for step in batch['steps']:
            step['action_valid'][1].fill_(False)
            step['action'][1].fill_(float('nan'))
        first, second = copy.deepcopy(self.policy), copy.deepcopy(self.policy)
        first.train()
        second.train()
        torch.manual_seed(881)
        full = backward_control_batch(first, first, batch, microbatch_size=2, autocast=nullcontext)
        torch.manual_seed(881)
        split = backward_control_batch(second, second, batch, microbatch_size=1, autocast=nullcontext)
        self.assertEqual((full['action_target_count'], split['action_target_count']), (32, 32))
        self.assertAlmostEqual(full['loss'], split['loss'], places=6)
        for (name, left), (other, right) in zip(first.named_parameters(), second.named_parameters()):
            self.assertEqual(name, other)
            self.assertEqual(left.grad is None, right.grad is None, name)
            if left.grad is not None:
                torch.testing.assert_close(left.grad, right.grad, rtol=2e-4, atol=3e-6, msg=name)

    def test_prompt_version_reset_and_mode_invalidate_cache(self):
        prompt = self.batch['prompt']
        self.policy.prompt_canonical(prompt, model_version='weights1', normalizer_version='norm1', prompt_uid='p1')
        step = self.batch['steps'][0]
        result = self.policy.predict_history_action(step['obs'], step['history'],
            prompt_version=('weights1', 'norm1', 'p1'), generator=torch.Generator().manual_seed(4))
        self.assertEqual(result['action'].shape, (2, 8, 10))
        with self.assertRaises(ValueError):
            self.policy.predict_history_action(step['obs'], step['history'], prompt_version=('weights2', 'norm1', 'p1'))
        self.policy.reset()
        self.assertIsNone(self.policy._prompt_encoding)
        self.assertIsNone(self.policy.obs_encoder._context)
        self.policy.prompt_canonical(prompt, model_version='weights1', normalizer_version='norm1', prompt_uid='p1')
        self.policy.set_normalizer(make_normalizer(self.meta, affine=False))
        self.assertIsNone(self.policy._prompt_encoding)
        with self.assertRaises(ValueError):
            self.policy.predict_history_action(step['obs'], step['history'], prompt_version=('weights1', 'norm1', 'p1'))
        self.policy.prompt_canonical(prompt, model_version='weights1', normalizer_version='norm2', prompt_uid='p1')
        self.policy.train()
        self.assertIsNone(self.policy._prompt_encoding)

    def runner(self, environment):
        meta = copy.deepcopy(self.meta)
        meta['action']['rep'] = 'delta'
        return LiberoHistoryControlRunner(self.policy, shape_meta=meta, env_factory=lambda trial: environment,
            observation_clock=lambda env: env.clock, clock_id='synthetic_actual_20hz',
            exec_action_horizon=2, max_steps=4, history_steps=3, history_seconds=.2)

    def test_online_history_same_clock_slots_and_dispatch_denominators(self):
        environment = FakeNativeEnvironment()
        runner = self.runner(environment)
        history = _ObservedHistory(runner)
        history.append_observation(environment.raw(), 0.)
        for index in range(5):
            action = np.array([.01, 0., 0., 0., 0., 0., -1.])
            raw, _, _, _ = environment.step(action)
            history.append_observation(raw, environment.clock)
            history.append_action(action, environment.clock)
        current, past, indices = history.tensors()
        self.assertTrue((past['history_action_offsets'][past['history_action_valid']]
                         <= past['history_offsets'][past['history_action_valid']]).all())
        self.assertEqual(indices['observation_index'], 5)
        native = np.array([[.01, 0., 0., .1, -.2, .3, -1.]])
        np.testing.assert_allclose(runner.to_native_action(runner.to_policy_action(native)), native, atol=1e-6)
        prompt = ReviewedControlPrompt(self.batch['prompt'], 'train_prompt', 'w1', 'n1', 'a' * 64, 'b' * 64, 'fixture')
        trial = ControlTrial('fixture', 'synthetic_task', 'synthetic', 'engineering', 0, np.zeros(3), prompt)
        with tempfile.TemporaryDirectory() as directory:
            report = runner.run([trial], Path(directory) / 'dispatch', generator=torch.Generator().manual_seed(3))
            self.assertEqual((report['planned_trials'], report['recorded_trials']), (1, 1))
            self.assertEqual(report['trials'][0]['actions_acknowledged'], 14)
            self.assertEqual(report['trials'][0]['status'], 'budget_exhausted')
            self.assertFalse(report['process_success_verified'])
            self.assertIsNone(self.policy._prompt_encoding)
            self.assertTrue(environment.closed)
            plan = json.loads((Path(directory) / 'dispatch/plan.json').read_text())
            self.assertEqual(plan['control_hz'], 20)

    def test_returned_success_retained_after_clock_or_trace_failure(self):
        prompt = ReviewedControlPrompt(self.batch['prompt'], 'train_prompt', 'w1', 'n1', 'a' * 64, 'b' * 64, 'fixture')
        trial = ControlTrial('fixture', 'synthetic_task', 'synthetic', 'engineering', 0, np.zeros(3), prompt)
        for failure in ('clock', 'trace'):
            environment = RewardNativeEnvironment()
            runner = self.runner(environment)
            original = runner.observation_clock
            def failing_clock(env):
                if round(env.clock / .05) == 11:
                    raise ValueError('synthetic clock failure after acknowledged reward')
                return original(env)
            if failure == 'clock':
                runner.observation_clock = failing_clock
            from bpp_controls import libero_runner
            observed = libero_runner._Trace.observation
            calls = []
            def failing_observation(trace, *args):
                calls.append(1)
                if failure == 'trace' and len(calls) == 12:
                    raise OSError('synthetic trace failure after acknowledged reward')
                return observed(trace, *args)
            with tempfile.TemporaryDirectory() as directory, patch.object(
                    libero_runner._Trace, 'observation', failing_observation):
                report = runner.run([trial], Path(directory) / 'dispatch', generator=torch.Generator().manual_seed(3))
            result = report['trials'][0]
            self.assertEqual((result['status'], result['actions_acknowledged']), ('error', 11))
            self.assertTrue(result['native_success'])
            self.assertEqual(result['native_max_reward'], 1.)
            self.assertEqual(report['planned_trials'], 1)
            self.assertTrue(environment.closed)

    def test_environment_close_failure_keeps_planned_trial_record(self):
        environment = FakeNativeEnvironment()
        runner = self.runner(environment)
        prompt = ReviewedControlPrompt(self.batch['prompt'], 'train_prompt', 'w1', 'n1', 'a' * 64, 'b' * 64, 'fixture')
        trial = ControlTrial('fixture', 'synthetic_task', 'synthetic', 'engineering', 0, np.zeros(3), prompt)
        with tempfile.TemporaryDirectory() as directory, patch.object(environment, 'close', side_effect=OSError('close failed')):
            report = runner.run([trial], Path(directory) / 'dispatch', generator=torch.Generator().manual_seed(3))
        self.assertEqual((report['planned_trials'], report['recorded_trials']), (1, 1))
        self.assertEqual(report['trials'][0]['status'], 'error')
        self.assertIn('environment_close', report['trials'][0]['reason'])


class FakeNativeEnvironment:
    def __init__(self):
        self.clock, self.closed = 0., False

    def register_init_state(self, state):
        self.state = state

    def seed(self, seed):
        self.seed_value = seed

    def reset(self):
        self.clock = 0.
        return self.raw()

    def raw(self):
        return dict(agentview_image=np.zeros((16, 16, 3), dtype=np.uint8),
            robot0_eye_in_hand_image=np.zeros((16, 16, 3), dtype=np.uint8),
            robot0_eef_pos=np.zeros(3), robot0_eef_quat=np.array([0., 0., 0., 1.]),
            robot0_gripper_qpos=np.zeros(2))

    def step(self, action):
        self.clock += .05
        return self.raw(), 0., False, {}

    def close(self):
        self.closed = True


class RewardNativeEnvironment(FakeNativeEnvironment):
    def step(self, action):
        raw, _, done, info = super().step(action)
        return raw, float(round(self.clock / .05) == 11), done, info


if __name__ == '__main__':
    unittest.main()
