"""Native recipe composition and actual small Hydra TS model construction.

No data, pretrained weights, GPU, optimizer epochs or simulator actions are used.
"""
import copy
from dataclasses import asdict
from pathlib import Path
import unittest
from unittest.mock import patch

import hydra
from omegaconf import OmegaConf
import torch

from tsbpp.belief import BeliefConfig
from tsbpp.formal_training_protocol import load_official_protocol
from tsbpp.joint_configuration import compose_joint_training_config
from tsbpp.structured_factory import build_joint_policy
from tsbpp.structured_training import JointLossWeights, JointStructuredDiffusionPolicy
from test_structured_obs_encoder import make_native


def native_pair_fixture():
    return make_native()[1]


def settings():
    return dict(encoder_config=dict(region_grid=(2, 2),
                    structure_config=dict(heads=4, local_layers=1, alternating_pairs=1),
                    evidence_config=dict(heads=4, layers=1), locator_config=dict(hidden=24),
                    verifier_config=dict(heads=4, layers=1, hidden=24)),
                runtime_config=asdict(BeliefConfig(min_quality=1, min_locator_probability=1,
                    max_locator_entropy=0, min_completion_support=1, min_candidate_mass=1e-6,
                    max_uncertain_steps=10, max_attempt_steps=100,
                    max_elapsed_observations=1000, retry_budget=0)),
                loss_weights=asdict(JointLossWeights()), approved_sidecars={}, approved_prompt_pairs={})


class JointConfigurationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bpp = Path('/home/guanchenhao/BPP')
        cls.protocols = {suite: load_official_protocol(cls.bpp, suite)
                         for suite in ('chain', 'combination')}

    def selection(self, suite):
        # Synthetic identity lists test configuration only, not corpus readiness.
        return dict(suite=suite, task_uids=['task'], manifest_paths=['unused-manifest.json'],
            train_episode_uids=['task::train_' + str(i) for i in range(20)],
            validation_episode_uids=['task::val_' + str(i) for i in range(5)],
            expected_train_demos=20, expected_val_demos=5, time_protocol='r1_post_action',
            causal_sidecar_manifest='unused-time.json', causal_sidecar_sha256='a' * 64)

    def arguments(self, suite):
        return dict(run_name='composition-contract', **settings(), workers=0,
            joint_data=dict(clock_provider=dict(_target_='tsbpp.canonical_clock_registry.ReviewedCanonicalClockProvider',
                    registry_path='unused-clocks.json', registry_sha256='b' * 64),
                quality_provider=None, supervision_provider=None, pair_provider=None,
                model_version='composition-only', unroll_steps=4, history_size=8,
                max_history_seconds=2., query_stride=12, supervision_mode='weak_obs'),
            joint_training=dict(microbatch_size=1, validation_microbatch_size=1),
            training_state=dict(protocol={}, from_state=None, stop_after_epoch=None,
                save_every=1, save_final=True, keep_last=1,
                storage_budget=dict(root='unused-root', total_bytes=400_000_000_000,
                                    reserve_bytes=16_000_000_000)))

    def test_both_native_recipes_preserve_optimization_shapes_and_all_model_settings(self):
        for suite, expected_epochs in (('chain', 7), ('combination', 13)):
            with self.subTest(suite=suite):
                protocol = self.protocols[suite]
                before = OmegaConf.to_container(protocol.cfg, resolve=True)
                cfg = compose_joint_training_config(protocol, self.selection(suite), **self.arguments(suite))
                self.assertEqual(cfg.training.num_epochs, expected_epochs)
                self.assertEqual(cfg.model.native_model_config, protocol.cfg.model)
                self.assertFalse(cfg.model._recursive_)
                for key in ('optimizer', 'ema', 'shape_meta'):
                    self.assertEqual(cfg[key], protocol.cfg[key])
                for key in ('lr_scheduler', 'lr_warmup_proportion', 'use_ema', 'clip_grad_norm',
                            'gradient_accumulate_every', 'max_train_steps', 'max_val_steps', 'val_every'):
                    self.assertEqual(cfg.training[key], protocol.cfg.training[key])
                self.assertEqual(cfg.dataloader.batch_size, 100)
                self.assertEqual(cfg.val_dataloader.batch_size, protocol.cfg.val_dataloader.batch_size)
                self.assertEqual(cfg.checkpoint, protocol.cfg.checkpoint)
                self.assertEqual(cfg.checkpoint.topk.monitor_key, 'unseen_test_mean_score')
                self.assertEqual(cfg.checkpoint.topk.mode, 'max')
                self.assertIsNone(cfg.joint_data.quality_provider)
                self.assertIsNone(cfg.joint_data.supervision_provider)
                self.assertEqual(OmegaConf.to_container(protocol.cfg, resolve=True), before)

    def test_split_resume_and_provider_omissions_are_refused_before_model_construction(self):
        original, arguments = self.selection('chain'), self.arguments('chain')
        mutations = []
        overlap = copy.deepcopy(original)
        overlap['validation_episode_uids'][0] = overlap['train_episode_uids'][0]
        mutations.append((overlap, arguments))
        missing = copy.deepcopy(arguments)
        missing['joint_data'].pop('quality_provider')
        mutations.append((original, missing))
        resumed = copy.deepcopy(arguments)
        resumed['training_state']['from_state'] = 'unchecked-state'
        mutations.append((original, resumed))
        native_time = copy.deepcopy(original)
        native_time['time_protocol'] = 'r0_native'
        mutations.append((native_time, arguments))
        for selection, args in mutations:
            with self.assertRaises(ValueError):
                compose_joint_training_config(self.protocols['chain'], selection, **args)

    def test_hydra_constructs_one_real_backbone_and_all_TS_modules(self):
        torch.manual_seed(7)
        meta, pair = make_native()
        native = dict(_target_='behavior_prompting.train_network.policy.diffusion_unet_policy.DiffusionUnetPolicy',
            shape_meta=meta, obs_encoder=dict(_target_='test_joint_configuration.native_pair_fixture'),
            noise_scheduler=dict(_target_='diffusers.DDIMScheduler', num_train_timesteps=4),
            num_inference_steps=2, diffusion_step_embed_dim=16, down_dims=[16, 32],
            n_groups=4, input_pertub=.1, train_diffusion_n_samples=1, obs_as_global_cond=True)
        model = dict(_target_='tsbpp.structured_factory.build_joint_policy', _recursive_=False,
            native_model_config=native, **settings(), supervision_mode='weak_obs', unroll_steps=4)
        with patch('test_joint_configuration.native_pair_fixture', return_value=pair) as factory:
            policy = hydra.utils.instantiate(model)
        factory.assert_called_once()
        self.assertIsInstance(policy, JointStructuredDiffusionPolicy)
        self.assertIs(policy.obs_encoder.current_encoder, pair.obs_encoder.receding_obs_encoder)
        self.assertEqual(policy.noise_scheduler.config.num_train_timesteps, 4)
        self.assertEqual(policy.action_dim, 10)
        self.assertEqual(policy.action_horizon, 8)
        for name in ('structure_encoder', 'evidence_encoder', 'locator', 'verifier', 'history_features'):
            self.assertTrue(hasattr(policy.obs_encoder, name), name)
        optimizer = policy.get_optimizer(lr=5e-5, weight_decay=1e-6, betas=(.95, .999))
        actual = [id(p) for group in optimizer.param_groups for p in group['params'] if p.requires_grad]
        expected = [id(p) for p in policy.parameters() if p.requires_grad]
        self.assertEqual(len(actual), len(set(actual)))
        self.assertEqual(set(actual), set(expected))
        self.assertIsNone(policy.loss_supervision_provider)


if __name__ == '__main__':
    unittest.main()
