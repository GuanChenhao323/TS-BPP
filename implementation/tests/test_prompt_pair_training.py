"""Real small joint policy: source-bound paired losses, no robotics claims."""
from contextlib import nullcontext
from dataclasses import replace
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from tsbpp.logical_batch_gradients import backward_joint_logical_batch, evaluate_joint_logical_batch
from tsbpp.prompt_pair_supervision import (
    PromptPairProvenance, PromptPairRequest, ReviewedPromptPairManifest, TrustedPromptPair,
    EquivalentPromptPairManifest, EquivalentPromptPair, reviewed_pair_weights,
)
from tsbpp.structured_training import DiffusionRandomness
from test_structured_training import make_joint, batch_for, prompt_inputs


def paired_batch(meta, policy):
    batch = batch_for(meta, policy)
    alternate = policy.encode_training_prompt(prompt_inputs(meta))
    batch.update(paired_prompt_uid='p2', paired_training_prompt_encoding=alternate,
        adapter_diagnostics=dict(role='train', time_contract_sha256='e' * 64,
            prompt_source_sha256='b' * 64, paired_prompt_source_sha256='f' * 64,
            query_source_sha256=('c' * 64, 'd' * 64)))
    indices = torch.stack([s.observation_index for s in batch['steps']])
    times = torch.stack([s.observation_time for s in batch['steps']])
    windows = []
    for encoding in (batch['steps'][0].context.encoding, alternate):
        bounds = encoding.diagnostics['boundary_times'].detach()
        windows.append(torch.stack((bounds[0], bounds[-1])).double().expand(4, 2, 2).clone())
    batch['pair_supervision'] = TrustedPromptPair(
        PromptPairProvenance(('p', 'p2'), ('b' * 64, 'f' * 64), ('q0', 'q1'),
            ('c' * 64, 'd' * 64), '9' * 64, 'e' * 64, 'synthetic-pair-only', 'train', 'weak_obs'),
        indices, times, *windows, torch.ones(4, 2, dtype=torch.bool),
        torch.ones(4, 2, dtype=torch.bool), torch.ones(4, 2, dtype=torch.bool),
        torch.tensor([[.25, 1.]] * 4))
    policy.approved_prompt_pairs = {'9' * 64: 'synthetic-pair-only'}
    return batch


class PromptPairTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(149)
        self.meta, self.policy = make_joint()

    def test_both_prompts_get_invariance_gradients_with_same_actions_and_randomness(self):
        batch = paired_batch(self.meta, self.policy)
        encodings = (batch['steps'][0].context.encoding, batch['paired_training_prompt_encoding'])
        for encoding in encodings:
            encoding.structure.memory.retain_grad()
        pair = batch['pair_supervision']
        confidence = pair.confidence.clone().requires_grad_()
        batch['pair_supervision'] = replace(pair, confidence=confidence)
        calls, objectives = [], []
        original = self.policy.diffusion_prediction

        def observed(condition, actions, *, randomness=None):
            result = original(condition, actions, randomness=randomness)
            calls.append((actions.detach().clone(), result[2]))
            return result

        with patch.object(self.policy, 'diffusion_prediction', side_effect=observed), \
                self.policy.capture_training_objective(objectives.append):
            loss = self.policy(batch)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(len(calls), 8)
        for primary, alternate in zip(calls[::2], calls[1::2]):
            self.assertTrue(torch.equal(primary[0], alternate[0]))
            for name in ('noise', 'perturbation', 'timesteps'):
                self.assertTrue(torch.equal(getattr(primary[1], name), getattr(alternate[1], name)))
        self.assertGreater(objectives[0].denominators['invariance'], 0)
        self.assertGreater(float(objectives[0].components['invariance'].detach()), 0)
        objectives[0].components['invariance'].backward()
        for encoding in encodings:
            self.assertIsNotNone(encoding.structure.memory.grad)
            self.assertTrue(torch.isfinite(encoding.structure.memory.grad).all())
            self.assertTrue(bool(encoding.structure.memory.grad.any()))
        self.assertIsNone(confidence.grad)
        self.assertTrue(any(p.grad is not None and bool(p.grad.any()) for p in self.policy.model.parameters()))

    def test_same_current_features_and_base_history_separate_predicted_runtimes(self):
        batch = paired_batch(self.meta, self.policy)
        runtimes, conditions, histories = [], [], []
        runtime = self.policy._training_runtime
        condition = self.policy.obs_encoder.condition_from_scores
        scores = self.policy.obs_encoder.score_context

        def record_runtime(*args):
            result = runtime(*args)
            runtimes.append((args[0], result))
            return result

        def record_condition(*args, **kwargs):
            conditions.append(kwargs['current_tokens'])
            return condition(*args, **kwargs)

        def record_history(context):
            histories.append(context.history_tokens[:, :3].detach().clone())
            return scores(context)

        with patch.object(self.policy, '_training_runtime', side_effect=record_runtime), \
                patch.object(self.policy.obs_encoder, 'encode_current_observation', wraps=self.policy.obs_encoder.encode_current_observation) as encoded, \
                patch.object(self.policy.obs_encoder, 'condition_from_scores', side_effect=record_condition), \
                patch.object(self.policy.obs_encoder, 'score_context', side_effect=record_history):
            self.policy(batch)
        self.assertEqual([x[0] for x in runtimes], ['p', 'p2'])
        self.assertIsNot(runtimes[0][1], runtimes[1][1])
        self.assertEqual(encoded.call_count, 4)
        for a, b in zip(conditions[::2], conditions[1::2]):
            self.assertIs(a, b)
        for a, b in zip(histories[::2], histories[1::2]):
            self.assertTrue(torch.equal(a, b))

    def test_unknown_process_compatibility_keeps_BC_but_never_alt_diffusion(self):
        batch = paired_batch(self.meta, self.policy)
        pair = batch['pair_supervision']
        batch['pair_supervision'] = replace(pair, process_compatible=torch.zeros_like(pair.process_compatible))
        objectives = []
        with patch.object(self.policy, 'diffusion_prediction', wraps=self.policy.diffusion_prediction) as predicted, \
                self.policy.capture_training_objective(objectives.append):
            self.policy(batch)
        self.assertEqual(predicted.call_count, 4)
        self.assertEqual(objectives[0].denominators['invariance'], 0)
        self.assertEqual(float(objectives[0].components['invariance']), 0)
        self.assertEqual(self.policy.get_training_report()['valid_action_steps'], 64)
        self.assertEqual(self.policy.get_training_report()['invariance_status'], 'reviewed_pair_without_supported_query')

    def test_source_role_clock_approval_and_process_extent_refuse_before_scoring(self):
        batch = paired_batch(self.meta, self.policy)
        pair = batch['pair_supervision']
        cases = [replace(pair, observation_times=pair.observation_times + .01),
            replace(pair, observation_indices=pair.observation_indices + 1),
            replace(pair, provenance=replace(pair.provenance, split='validation')),
            replace(pair, provenance=replace(pair.provenance, manifest_sha256='8' * 64)),
            replace(pair, provenance=replace(pair.provenance, prompt_source_sha256=('0' * 64, 'f' * 64))),
            replace(pair, provenance=replace(pair.provenance, label_source='privileged_offline')),
            replace(pair, prompt_b_windows=pair.prompt_b_windows + 100),
            replace(pair, confidence=pair.confidence * 2)]
        for altered in cases:
            with self.subTest(altered=altered.provenance):
                with patch.object(self.policy.obs_encoder, 'score_context', side_effect=AssertionError('actor scored before source validation')):
                    with self.assertRaises(ValueError):
                        self.policy({**batch, 'pair_supervision': altered})

    def test_whole_and_split_validation_use_weighted_pair_support(self):
        batch = paired_batch(self.meta, self.policy)
        original = self.policy.diffusion_prediction

        def fixed(condition, actions, *, randomness=None):
            if randomness is None:
                randomness = DiffusionRandomness(torch.zeros_like(actions), torch.zeros_like(actions),
                    torch.zeros(len(actions), dtype=torch.long))
            return original(condition, actions, randomness=randomness)

        with patch.object(self.policy, 'diffusion_prediction', side_effect=fixed):
            whole = evaluate_joint_logical_batch(self.policy, self.policy, batch, microbatch_size=2, autocast=nullcontext)
            split = evaluate_joint_logical_batch(self.policy, self.policy, batch, microbatch_size=1, autocast=nullcontext)
        self.assertEqual(whole['denominators'], split['denominators'])
        self.assertGreater(split['denominators']['invariance'], 0)
        self.assertAlmostEqual(whole['losses']['invariance'], split['losses']['invariance'], places=5)
        self.assertAlmostEqual(whole['loss'], split['loss'], places=5)

    def test_preencoded_steps_cannot_reencode_second_graph_per_microbatch(self):
        batch = paired_batch(self.meta, self.policy)
        batch.pop('paired_training_prompt_encoding')
        batch['paired_prompt'] = prompt_inputs(self.meta)
        with patch.object(self.policy, 'encode_training_prompt', side_effect=AssertionError('second prompt reencoded')):
            with self.assertRaisesRegex(ValueError, 'explicit shared second prompt'):
                self.policy(batch)

    def test_raw_public_forward_and_replayed_microbatch_share_two_fresh_graphs(self):
        from test_joint_workspace import TinyJointRawDataset
        raw = TinyJointRawDataset()[0]
        raw['paired_prompt_uid'] = 'second_full_prompt'
        raw['paired_prompt'] = prompt_inputs(self.meta)
        raw['adapter_diagnostics'].update(prompt_source_sha256='b' * 64,
            paired_prompt_source_sha256='f' * 64, query_source_sha256=('c' * 64, 'd' * 64))
        raw['pair_supervision'] = TrustedPromptPair(
            PromptPairProvenance((raw['prompt_uid'], raw['paired_prompt_uid']), ('b' * 64, 'f' * 64),
                raw['query_uids'], ('c' * 64, 'd' * 64), '9' * 64, 'a' * 64,
                'synthetic-pair-only', 'train', 'weak_obs'),
            torch.stack([s['meta']['observation_index'] for s in raw['steps']]),
            torch.stack([s['meta']['observation_time'] for s in raw['steps']]),
            torch.tensor([0., .1], dtype=torch.float64).expand(4, 2, 2).clone(),
            torch.tensor([0., .1], dtype=torch.float64).expand(4, 2, 2).clone(),
            torch.ones(4, 2, dtype=torch.bool), torch.ones(4, 2, dtype=torch.bool),
            torch.ones(4, 2, dtype=torch.bool), torch.ones(4, 2))
        self.policy.approved_prompt_pairs = {'9' * 64: 'synthetic-pair-only'}
        self.assertTrue(torch.isfinite(self.policy(raw)))
        self.assertEqual(self.policy.get_training_report()['invariance_status'], 'reviewed_pair_active')
        self.policy.zero_grad(set_to_none=True)
        with patch.object(self.policy, 'encode_training_prompt', wraps=self.policy.encode_training_prompt) as encoded:
            result = backward_joint_logical_batch(self.policy, self.policy, raw,
                microbatch_size=1, autocast=nullcontext)
        self.assertEqual(encoded.call_count, 2)  # each shared prompt is encoded once
        self.assertGreater(result['denominators']['invariance'], 0)
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in self.policy.parameters()))
        self.assertTrue(any(p.grad is not None and bool(p.grad.any()) for p in self.policy.obs_encoder.structure_encoder.parameters()))

    def test_paired_backward_matches_all_parameters_with_unequal_and_missing_support(self):
        second = copy.deepcopy(self.policy)
        state = torch.get_rng_state()
        whole = paired_batch(self.meta, self.policy)
        torch.set_rng_state(state)
        split = paired_batch(self.meta, second)
        support = torch.tensor([[.25, 1.], [0., 1.], [.5, 0.], [0., 0.]])
        for batch in (whole, split):
            batch['pair_supervision'] = replace(batch['pair_supervision'], confidence=support)

        def fixed_for(policy):
            original = policy.diffusion_prediction

            def fixed(condition, actions, *, randomness=None):
                if randomness is None:
                    randomness = DiffusionRandomness(torch.zeros_like(actions), torch.zeros_like(actions),
                        torch.zeros(len(actions), dtype=torch.long))
                return original(condition, actions, randomness=randomness)

            return fixed

        objectives = []
        with patch.object(self.policy, 'diffusion_prediction', side_effect=fixed_for(self.policy)), \
                self.policy.capture_training_objective(objectives.append):
            loss = self.policy(whole)
            loss.backward()
        with patch.object(second, 'diffusion_prediction', side_effect=fixed_for(second)):
            result = backward_joint_logical_batch(second, second, split, microbatch_size=1, autocast=nullcontext)
        self.assertGreater(result['denominators']['invariance'], 0)
        self.assertEqual(result['denominators'], objectives[0].denominators)
        self.assertAlmostEqual(float(loss.detach()), result['loss'], places=5)
        compared = 0
        for (name, primary), (other_name, micro) in zip(self.policy.named_parameters(), second.named_parameters()):
            self.assertEqual(name, other_name)
            self.assertEqual(primary.grad is None, micro.grad is None, name)
            if primary.grad is not None:
                torch.testing.assert_close(primary.grad, micro.grad, rtol=2e-4, atol=2e-5, msg=name)
                compared += 1
        self.assertGreater(compared, 100)


class PairManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'pair_map.jsonl'
        self.row = dict(schema='tsbpp-prompt-pair-1', prompt_uids=['p', 'p2'],
            prompt_source_sha256=['b' * 64, 'f' * 64], query_uid='q', query_source_sha256='c' * 64,
            observation_index=4, observation_time=1., prompt_a_window=[0., .1],
            prompt_b_window=[0., .2], role_compatible=True, process_compatible=True,
            condition_compatible=True, confidence=.5, time_audit_sha256='e' * 64,
            split='train', label_source='weak_obs', approval_id='synthetic-pair-only')
        self.request = PromptPairRequest('p', ('q',), ('p2',),
            {'p': 'b' * 64, 'p2': 'f' * 64, 'q': 'c' * 64}, ((4,), (5,)), ((1.,), (1.1,)),
            'e' * 64, 'train', 'weak_obs')

    def publish(self, rows=None):
        self.path.write_text(''.join(json.dumps(r) + '\n' for r in (rows or [self.row])), encoding='ascii')
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        return ReviewedPromptPairManifest(self.path, digest, 'synthetic-pair-only')

    def test_missing_query_rows_are_unknown_and_changed_manifest_is_rejected(self):
        provider = self.publish()
        pair = provider(self.request)
        self.assertEqual(pair.confidence.tolist(), [[.5], [0.]])
        self.assertEqual(pair.process_compatible.tolist(), [[True], [False]])
        self.assertEqual(provider.candidate_prompt_uids('p'), ('p2',))
        self.path.write_text('')
        with self.assertRaisesRegex(ValueError, 'changed'):
            provider(self.request)

    def test_automatic_same_task_pair_is_stage_agnostic_and_source_bound(self):
        auto_path = Path(self.temp.name) / 'equivalent_pairs.json'
        payload = {
            'schema': 'tsbpp-equivalent-prompt-pair-1',
            'status': 'complete',
            'approval_id': 'auto-pair',
            'equivalence_basis': 'same_exact_task_successful_demonstrations',
            'pairs': [{
                'prompt_uids': ['p', 'p2'],
                'prompt_source_sha256': ['b' * 64, 'f' * 64],
                'source_group_ids': ['motion-group-p', 'motion-group-p2'],
                'independence_evidence_ids': ['fingerprint-p', 'fingerprint-p2'],
                'task_uid': 'task-A',
                'split': 'train',
                'confidence': .75,
                'realization_distance': .2,
                'success_evidence': ['verified-success-p', 'verified-success-p2'],
            }],
        }
        auto_path.write_text(json.dumps(payload), encoding='ascii')
        digest = hashlib.sha256(auto_path.read_bytes()).hexdigest()
        provider = EquivalentPromptPairManifest(auto_path, digest, 'auto-pair')
        pair = provider(self.request)
        self.assertIsInstance(pair, EquivalentPromptPair)
        self.assertEqual(pair.provenance.task_uid, 'task-A')
        self.assertEqual(pair.provenance.source_group_ids, ('motion-group-p', 'motion-group-p2'))
        self.assertEqual(pair.confidence.tolist(), [[.75], [.75]])
        meta, policy = make_joint()
        batch = paired_batch(meta, policy)
        batch['adapter_diagnostics']['task_uid'] = 'task-A'
        batch['adapter_diagnostics']['query_source_sha256'] = ('c' * 64,)
        # Match the one-query typed batch to the provider request.
        batch['query_uids'] = ('q',)
        batch['steps'] = [replace(step,
            observation_index=torch.tensor([int(pair.observation_indices[i, 0])]),
            observation_time=torch.tensor([float(pair.observation_times[i, 0])], dtype=torch.float64),
            query_valid=torch.tensor([True])) for i, step in enumerate(batch['steps'][:2])]
        pair = provider(self.request)
        batch['pair_supervision'] = pair
        policy.approved_prompt_pairs = {digest: 'auto-pair'}
        encodings = (batch['steps'][0].context.encoding, batch['paired_training_prompt_encoding'])
        weights = reviewed_pair_weights(pair, batch, encodings,
            approved_pairs=policy.approved_prompt_pairs, supervision_mode='weak_obs', alternate_role='paired')
        torch.testing.assert_close(weights, torch.full_like(weights, .75))
        bad = replace(pair, provenance=replace(pair.provenance, task_uid='other-task'))
        with self.assertRaisesRegex(ValueError, 'task/source/time'):
            reviewed_pair_weights(bad, batch, encodings,
                approved_pairs=policy.approved_prompt_pairs, supervision_mode='weak_obs', alternate_role='paired')

    def test_rehashed_duplicate_truthy_flag_clock_and_source_changes_refuse(self):
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            self.publish([self.row, self.row])
        self.row['process_compatible'] = 1
        with self.assertRaisesRegex(ValueError, 'explicit bool'):
            self.publish()
        self.row['process_compatible'] = True
        provider = self.publish()
        with self.assertRaisesRegex(ValueError, 'query time'):
            provider(replace(self.request, observation_times=((1.01,), (1.1,))))
        with self.assertRaisesRegex(ValueError, 'binding'):
            provider(replace(self.request, source_sha256={**self.request.source_sha256, 'p2': '0' * 64}))


def render_pair_engineering_evidence(out_dir):
    """Persistent real-model CPU debug visual; synthetic sources/random weights."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(149)
    meta, policy = make_joint()
    batch = paired_batch(meta, policy)
    encodings = (batch['steps'][0].context.encoding, batch['paired_training_prompt_encoding'])
    for encoding in encodings:
        encoding.structure.memory.retain_grad()
    predictions, objectives = [], []
    original = policy.diffusion_prediction

    def recorded(condition, actions, *, randomness=None):
        result = original(condition, actions, randomness=randomness)
        predictions.append((actions.detach().clone(), result[0].detach(), result[2]))
        return result

    with patch.object(policy, 'diffusion_prediction', side_effect=recorded), \
            policy.capture_training_objective(objectives.append):
        loss = policy(batch)
    objectives[0].components['invariance'].backward()
    distances, equal_randomness = [], []
    for a, b in zip(predictions[::2], predictions[1::2]):
        distances.append(float((a[1] - b[1]).square().mean()))
        equal_randomness.append(torch.equal(a[0], b[0]) and all(
            torch.equal(getattr(a[2], name), getattr(b[2], name)) for name in ('noise', 'perturbation', 'timesteps')))
    gradients = [float(encoding.structure.memory.grad.norm()) for encoding in encodings]
    report = policy.get_training_report()
    unsupported = paired_batch(meta, policy)
    pair = unsupported['pair_supervision']
    unsupported['pair_supervision'] = replace(pair, process_compatible=torch.zeros_like(pair.process_compatible))
    with patch.object(policy, 'diffusion_prediction', wraps=policy.diffusion_prediction) as predicted:
        policy(unsupported)
    unknown = policy.get_training_report()
    result = dict(scope='CPU real small joint model, synthetic reviewed receipts/random weights; no robotics result',
        paired_loss=float(loss.detach()), components={k: float(v.detach()) for k, v in objectives[0].components.items()},
        denominators=objectives[0].denominators, primary_prompt_memory_gradient_norm=gradients[0],
        alternate_prompt_memory_gradient_norm=gradients[1], same_actions_noise_perturbation_timestep=equal_randomness,
        per_step_noise_prediction_mse=distances,
        per_step_pair_support=[step['supervision_weight_sums']['invariance'] for step in report['steps']],
        unknown_pair=dict(invariance_loss=unknown['losses']['invariance'], diffusion_calls=predicted.call_count,
                          action_targets=unknown['valid_action_steps']),
        cuda_used=False, optimizer_updates=0, benchmark_success_claim=False,
        executed_test_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if not all(equal_randomness) or min(gradients) <= 0 or unknown['losses']['invariance'] != 0:
        raise ValueError('Engineering visual evidence failed its actual computation checks')
    (out_dir / 'receipt.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='ascii')
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    axes[0].plot(range(1, 5), distances, marker='o')
    axes[0].set(xlabel='Contiguous query step', ylabel='Noise-prediction MSE', title='Same query/actions/diffusion randomness')
    axes[1].bar(range(1, 5), result['per_step_pair_support'])
    axes[1].set(xlabel='Contiguous query step', ylabel='Confidence-weighted valid targets', title='Reviewed paired support; unknown = zero')
    axes[2].bar(['Prompt A', 'Prompt B'], gradients)
    axes[2].set(ylabel='Prompt-memory gradient norm', title='Both graphs receive invariance gradients')
    fig.suptitle('CPU engineering fixture only: actual joint model, random weights\nNo learned path separation, LIBERO success or full-training claim')
    fig.savefig(out_dir / 'paired_training_trace.png', dpi=130)
    plt.close(fig)
    return result


if __name__ == '__main__':
    unittest.main()
