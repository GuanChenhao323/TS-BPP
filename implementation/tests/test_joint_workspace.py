"""Actual tiny TS model through native optimizer/EMA/validation/resume lifecycle.

Synthetic raw histories and identity receipts validate engineering only. Real
canonical/HDF5 selection is tested separately in test_canonical_joint_batch.
No simulator, external checkpoints, downloads or real task-success claims.
"""
import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf
import torch
from torch.utils.data import Dataset

from test_structured_obs_encoder import make_obs, make_normalizer
from test_structured_training import make_joint, prompt_inputs
import test_epoch_resume as epoch_fixtures
from tsbpp.joint_task_batching import take_single_joint_batch


def fixture_joint_policy():
    # The native lifecycle initializes normalization after optimizer creation.
    return make_joint(initialize_normalizer=False)[1]


class ExplicitEvaluationFixture:
    def __init__(self, cfg, output_dir, dataset, accelerator):
        self.cfg, self.output_dir = cfg, output_dir
        self.dataset, self.accelerator = dataset, accelerator


class TinyJointRawDataset(Dataset):
    def __init__(self, validation=False):
        self.role = 'val' if validation else 'train'
        self.order = np.arange(2 if validation else 3)
        self.meta = {'obs': {key: {'shape': shape, 'type': kind, 'prompt_type': prompt, 'horizon': 2}
            for key, shape, kind, prompt in (
                ('agentview_rgb', [3, 16, 16], 'rgb', 'observation'),
                ('eye_in_hand_rgb', [3, 16, 16], 'rgb', 'observation'),
                ('ee_pos', [3], 'low_dim', 'proprioception'),
                ('ee_ori', [6], 'low_dim', 'proprioception'),
                ('gripper_states', [2], 'low_dim', 'proprioception'))},
            'action': {'shape': [10], 'horizon': 8}, 'prompt_chunk_n_actions': 2,
            'max_sequence_length': 12}

    def __len__(self):
        return len(self.order)

    def __getitem__(self, index):
        value = int(self.order[index])
        uids = tuple(f'{self.role}_query_{value}_{row}' for row in range(2))
        steps = []
        for step in range(4):
            obs = make_obs(self.meta)
            history = dict(history_obs={key: tensor[:, None].expand(2, 3, *tensor.shape[1:]).clone()
                                       for key, tensor in obs.items()},
                history_pair_valid=torch.ones(2, 3, 2, dtype=torch.bool),
                history_offsets=torch.tensor([[-.2, -.1, 0.]], dtype=torch.float64).expand(2, -1),
                history_action_exec=torch.rand(2, 3, 10), history_action_valid=torch.ones(2, 3, dtype=torch.bool),
                history_action_offsets=torch.tensor([[-.25, -.15, -.05]], dtype=torch.float64).expand(2, -1))
            steps.append(dict(obs=obs, history=history, action=torch.rand(2, 8, 10),
                action_valid=torch.ones(2, 8, dtype=torch.bool), meta=dict(
                    observation_index=torch.full((2,), value * 10 + step + 4, dtype=torch.long),
                    action_index=torch.full((2,), value * 10 + step + 5, dtype=torch.long),
                    observation_time=torch.full((2,), value + 1. + .1 * step, dtype=torch.float64),
                    query_valid=torch.ones(2, dtype=torch.bool), source_uids=uids)))
        return dict(steps=steps, prompt=prompt_inputs(self.meta), prompt_uid=self.role + '_prompt',
            query_uids=uids, query_stride=1, model_version='synthetic-lifecycle-fixture',
            observation_quality=torch.zeros(4, 2), history_sufficient=torch.zeros(4, 2, dtype=torch.bool),
            adapter_diagnostics=dict(role=self.role, task_uid='synthetic/task', time_contract_sha256='a' * 64))

    def get_training_split_info(self):
        return {'synthetic_train': True, 'synthetic_validation': False}

    def get_validation_dataset(self):
        return TinyJointRawDataset(validation=True)

    def requires_epoch_shuffle(self):
        return True

    def shuffle_data_ordering(self, seed):
        self.order = np.random.RandomState(seed).permutation(len(self))

    def get_normalizer(self):
        return make_normalizer(self.meta, affine=True)


class JointWorkspaceTests(unittest.TestCase):
    assert_tree_equal = epoch_fixtures.EpochResumeTests.assert_tree_equal
    @classmethod
    def setUpClass(cls):
        import test_canonical_libero_hooks as fixtures
        fixtures.CanonicalHookTests.setUpClass()
        cls.addClassCleanup(fixtures.CanonicalHookTests.tearDownClass)
        from tsbpp.joint_workspace import ResumableJointTrainPolicyWorkspace
        from tsbpp.native_training_workspace import TrainPolicyWorkspace
        from tsbpp.epoch_resume import EpochResumeMixin
        from behavior_prompting.train_network.workspace.train_policy_workspace import TrainPolicyWorkspace as Native

        class FixtureJointWorkspace(ResumableJointTrainPolicyWorkspace):
            def make_train_batch_dataset(self, cfg, dataset, settings, prompt_dataset):
                return dataset, {**settings, 'batch_size': 1, 'collate_fn': take_single_joint_batch}

            def make_validation_batch_dataset(self, cfg, dataset, settings):
                return dataset, {**settings, 'batch_size': 1, 'collate_fn': take_single_joint_batch}

        cls.Workspace = FixtureJointWorkspace
        cls.Native = type('NativeCPUResume', (EpochResumeMixin, Native), {})
        cls.Hooked = type('HookedCPUResume', (EpochResumeMixin, TrainPolicyWorkspace), {})

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='tsbpp-joint-workspace-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        env = patch.dict(os.environ, {'ACCELERATE_USE_CPU': 'true', 'WANDB_MODE': 'disabled'})
        env.start()
        self.addCleanup(env.stop)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)

    def config(self, *, stop=None, resume=None, joint=True):
        cfg = epoch_fixtures.EpochResumeTests.config(self, stop=stop, resume=resume)
        if joint:
            cfg.optimizer.weight_decay = 1e-6
            cfg.model = {'_target_': 'test_joint_workspace.fixture_joint_policy'}
            cfg.task.dataset = {'_target_': 'test_joint_workspace.TinyJointRawDataset'}
            cfg.training.group_dataloader_by_task = {'enabled': True, 'balanced': True, 'log_frequency': False}
            cfg.joint_training = {'microbatch_size': 1, 'validation_microbatch_size': 1}
            cfg.joint_data = {'model_version': 'synthetic-lifecycle-fixture'}
            from tsbpp.joint_workspace import joint_execution_source_receipt
            cfg.training_state.protocol.executed_ts_package = joint_execution_source_receipt()
        return cfg

    def run_workspace(self, cls, output, cfg):
        output.mkdir(parents=True, exist_ok=True)
        workspace = cls(cfg, output_dir=str(output))
        workspace.run()
        return workspace

    def test_checkpoint_and_epoch_metadata_restore_actual_calibrated_runtime(self):
        from types import SimpleNamespace
        from tsbpp.epoch_resume import TrainingProgress
        output = self.root / 'calibration-persistence'
        output.mkdir()
        cfg = self.config()
        source = self.Workspace(copy.deepcopy(cfg), output_dir=str(output))
        calibrated = replace(source.model.runtime_config, min_locator_probability=.25,
            max_locator_entropy=.75, min_completion_support=.7)
        source.model.runtime_config = calibrated
        source.inference_runtime_state = dict(runtime_settings=vars(calibrated),
            evaluated_weights_sha256='a' * 64, source_role='val')
        source.global_step, source.num_grad_steps, source.epoch, source.num_rollout_completed = 4, 3, 1, 1
        path = source.save_checkpoint()
        checkpoint = self.Workspace(copy.deepcopy(cfg), output_dir=str(output))
        checkpoint.load_checkpoint(path)
        self.assertEqual(checkpoint.model.runtime_config, calibrated)
        self.assertEqual(checkpoint.inference_runtime_state, source.inference_runtime_state)
        accelerator = SimpleNamespace(unwrap_model=lambda model: model)
        state = TrainingProgress(source, [None], accelerator).state_dict()
        resumed = self.Workspace(copy.deepcopy(cfg), output_dir=str(output))
        TrainingProgress(resumed, [None], accelerator).load_state_dict(state)
        self.assertEqual(resumed.model.runtime_config, calibrated)
        self.assertEqual(resumed.inference_runtime_state, source.inference_runtime_state)
        self.assertEqual(resumed.num_grad_steps, 3)

    def test_default_hooks_preserve_native_loop_model_and_optimizer_exactly(self):
        cfg = self.config(joint=False)
        cfg.training.num_epochs = 2
        left = self.run_workspace(self.Native, self.root / 'native', copy.deepcopy(cfg))
        right = self.run_workspace(self.Hooked, self.root / 'hooked', copy.deepcopy(cfg))
        self.assert_tree_equal(left.model.state_dict(), right.model.state_dict())
        self.assert_tree_equal(left.optimizer.state_dict(), right.optimizer.state_dict())
        self.assertEqual((left.epoch, left.global_step, left.num_grad_steps),
                         (right.epoch, right.global_step, right.num_grad_steps))

    def test_unseen_score_selects_best_evaluated_epoch_and_its_EMA_weights(self):
        cfg = self.config(joint=False)
        cfg.training.rollout_every = 1
        cfg.training.rollout = {
            'enable_expensive_vis_every': -1, 'enable_expensive_vis_last_epoch': False,
            'intermediate_max_tasks': 20, 'intermediate_init_runner_kwargs': None}
        cfg.checkpoint.topk = {
            'monitor_key': 'unseen_test_mean_score', 'mode': 'max', 'k': 1,
            'format_str': 'epoch={epoch:04d}-unseen_test_mean_score={unseen_test_mean_score:.3f}.ckpt'}
        scores = iter((.2, .7, .4))
        evaluated = []

        def rollout(config, runners, policy, **kwargs):
            evaluated.append(copy.deepcopy(policy.state_dict()))
            return {'unseen_test_mean_score': next(scores)}

        output = self.root / 'synthetic-unseen-checkpoint'
        with patch('tsbpp.native_training_workspace.load_env_runner', return_value=()), \
                patch('tsbpp.native_training_workspace.env_rollout', side_effect=rollout):
            workspace = self.run_workspace(self.Hooked, output, cfg)
        self.assertEqual(len(evaluated), 3)
        selected = list((output / 'checkpoints').glob('epoch=*-unseen_test_mean_score=*.ckpt'))
        self.assertEqual([path.name for path in selected],
                         ['epoch=0001-unseen_test_mean_score=0.700.ckpt'])
        import dill
        saved = torch.load(selected[0], pickle_module=dill, map_location='cpu')
        self.assert_tree_equal(saved['state_dicts']['model'], evaluated[1])
        self.assertEqual(workspace.cfg.checkpoint.topk.monitor_key, 'unseen_test_mean_score')
        self.assertEqual(workspace.cfg.checkpoint.topk.mode, 'max')

    def test_actual_TS_raw_batch_full_epochs_and_resume_match_model_optimizer_EMA(self):
        full = self.run_workspace(self.Workspace, self.root / 'full', self.config())
        split_path = self.root / 'split'
        stopped = self.run_workspace(self.Workspace, split_path, self.config(stop=1))
        self.assertEqual(stopped.epoch, 1)
        resume = split_path / 'training_state/epoch_000001'
        resumed = self.run_workspace(self.Workspace, split_path, self.config(resume=str(resume)))
        self.assert_tree_equal(full.model.state_dict(), resumed.model.state_dict())
        self.assert_tree_equal(full.optimizer.state_dict(), resumed.optimizer.state_dict())
        full_ema = torch.load(self.root / 'full/training_state/epoch_000003/custom_checkpoint_1.pkl',
                              weights_only=False, map_location='cpu')
        resumed_ema = torch.load(split_path / 'training_state/epoch_000003/custom_checkpoint_1.pkl',
                                 weights_only=False, map_location='cpu')
        self.assert_tree_equal(full_ema, resumed_ema)
        self.assertEqual((full.epoch, full.num_grad_steps), (3, 9))
        records = [json.loads(line) for line in (split_path / 'joint_updates_rank0.jsonl').read_text().splitlines()]
        self.assertEqual(len(records), 9)
        self.assertEqual([record['metrics']['grad_steps'] for record in records], list(range(1, 10)))
        self.assertTrue(all(record['action_target_count'] == 64 for record in records))
        self.assertTrue(all(not record['formal_ready'] for record in records))
        self.assertEqual(resumed._validation_summary['weights'], 'raw')
        self.assertEqual(resumed._validation_summary['checkpoint_weights'], 'complete_model_ema')
        epochs = [json.loads(line) for line in (split_path / 'joint_epoch_metrics.jsonl').read_text().splitlines()]
        self.assertEqual([row['epoch'] for row in epochs], [0, 1, 2])
        self.assertTrue(all(row['validation_performed'] for row in epochs))
        self.assertTrue(all(row['validation']['weights'] == 'raw' for row in epochs))
        self.assertTrue(all(row['checkpoint_weights'] == 'complete_model_ema' for row in epochs))

    def test_enabled_task_frequency_uses_causal_metadata_and_persists_epoch_report(self):
        cfg = self.config()
        cfg.training.num_epochs = 1
        cfg.training.group_dataloader_by_task.log_frequency = True
        output = self.root / 'frequencies'
        workspace = self.run_workspace(self.Workspace, output, cfg)
        self.assertEqual(workspace.num_grad_steps, 3)
        epoch = json.loads((output / 'joint_epoch_metrics.jsonl').read_text().splitlines()[0])
        self.assertEqual(epoch['metrics']['task_frequency/synthetic/task'], 6)
        self.assertEqual(epoch['metrics']['task_frequency/prompt/synthetic/task'], 3)

    def test_changed_executed_package_is_refused_before_run(self):
        cfg = self.config()
        cfg.training_state.protocol.executed_ts_package.files['joint_workspace.py'] = 'f' * 64
        with self.assertRaisesRegex(ValueError, 'Executed TS package'):
            self.Workspace(cfg, output_dir=str(self.root / 'changed-source'))

    def test_joint_workspace_refuses_native_noncausal_evaluation_before_run(self):
        for setting in ('rollout_every', 'sample_every'):
            cfg = self.config()
            cfg.training[setting] = 1
            message = 'explicit TS evaluation runner' if setting == 'rollout_every' else 'action-MSE evaluation'
            with self.assertRaisesRegex(ValueError, message):
                self.Workspace(cfg, output_dir=str(self.root / setting))

    def test_evaluator_factory_retains_target_bearing_training_config_as_data(self):
        cfg = self.config()
        cfg.training.rollout_every = 1
        cfg.joint_evaluation = {'_target_': 'test_joint_workspace.ExplicitEvaluationFixture'}
        workspace = self.Workspace(cfg, output_dir=str(self.root / 'evaluation-factory'))
        runner = workspace.make_evaluation_runners(cfg, None, None)
        self.assertIsInstance(runner, ExplicitEvaluationFixture)
        self.assertEqual(runner.cfg.model._target_, cfg.model._target_)
        self.assertEqual(runner.cfg.training.rollout_every, 1)

    def test_native_validation_limit_is_accepted_but_missing_success_evaluation_cannot_run(self):
        cfg = self.config()
        cfg.training.max_val_steps = 64
        cfg.checkpoint.topk.monitor_key = 'unseen_test_mean_score'
        cfg.checkpoint.topk.mode = 'max'
        workspace = self.Workspace(cfg, output_dir=str(self.root / 'native-validation-limit'))
        self.assertEqual(workspace.cfg.training.max_val_steps, 64)
        with self.assertRaisesRegex(ValueError, 'integrated TS task evaluation'):
            workspace.run()


if __name__ == '__main__':
    unittest.main()
