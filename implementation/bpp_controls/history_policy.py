"""Native diffusion decoder with explicit matched causal batches and BC masks."""
from dataclasses import dataclass

import torch

from behavior_prompting.train_network.policy.diffusion_unet_policy import DiffusionUnetPolicy

from .history_encoder import HistoryMatchedObsEncoder


@dataclass(frozen=True)
class ControlRandomness:
    noise: torch.Tensor
    perturbation: torch.Tensor
    timesteps: torch.Tensor

    def rows(self, rows):
        return ControlRandomness(self.noise[rows], self.perturbation[rows], self.timesteps[rows])


class HistoryMatchedDiffusionPolicy(DiffusionUnetPolicy):
    """An X10.2 control, not the unchanged original BPP.

    Noise scheduling, perturbation, native FiLM UNet, sampling, normalization,
    optimizer groups and EMA protocol remain native. Only encoder plumbing and
    support-masked loss differ. Labels/quality/provider payloads are not read.
    """
    def __init__(self, *args, unroll_steps=4, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(self.obs_encoder, HistoryMatchedObsEncoder) or type(unroll_steps) is not int or unroll_steps < 1:
            raise ValueError('Require the named history control encoder and positive causal unroll')
        self.unroll_steps = unroll_steps
        self._report = None
        self._prompt_encoding = None
        self._prompt_version = None

    def encode_training_prompt(self, prompt):
        inputs = dict(prompt)
        normalizer = self.normalizer.get_prompt_normalizer()
        inputs['chunk_obs'] = normalizer.normalize(inputs['chunk_obs'])
        inputs['terminal_obs'] = normalizer.normalize(inputs['terminal_obs'])
        clean = inputs['actions'].masked_fill(~inputs['action_valid'][..., None], 0)
        inputs['actions'] = normalizer['action'].normalize(clean).masked_fill(~inputs['action_valid'][..., None], 0)
        return self.obs_encoder.encode_prompt(inputs)

    def normalized_history(self, history):
        # Select the actual observation-derived fields explicitly; no target or
        # oracle payload can become an encoder input by adding a dictionary key.
        result = {name: history[name] for name in ('history_pair_valid', 'history_offsets',
                  'history_action_valid', 'history_action_offsets')}
        result['history_obs'] = self.normalizer.normalize(history['history_obs'])
        valid = result['history_action_valid']
        clean = history['history_action_exec'].masked_fill(~valid[..., None], 0)
        result['history_action_exec'] = self.normalizer['action'].normalize(clean).masked_fill(~valid[..., None], 0)
        return result

    def draw_randomness(self, size):
        shape = (size, self.train_diffusion_n_samples, self.action_horizon, self.action_dim)
        return ControlRandomness(torch.randn(shape, device=self.device),
            torch.randn(shape, device=self.device),
            torch.randint(self.noise_scheduler.config.num_train_timesteps,
                          shape[:2], device=self.device).long())

    def compute_loss(self, batch):
        steps, size = batch['steps'], len(batch['query_uids'])
        if len(steps) != self.unroll_steps or size < 1 or batch['prompt_uid'] in batch['query_uids']:
            raise ValueError('Require the identical distinct-prompt, contiguous U-step query batch')
        encoding = batch.get('ordinary_prompt_encoding')
        if encoding is None:
            encoding = self.encode_training_prompt(batch['prompt'])
        supplied = batch.get('control_randomness')
        if supplied is not None and len(supplied) != len(steps):
            raise ValueError('Loss randomness must bind each actual unroll step')
        numerator, support = encoding.memory.flatten()[:0].sum(), 0
        for index, step in enumerate(steps):
            mask = step['action_valid']
            query_valid = step['meta']['query_valid']
            if (mask.dtype != torch.bool or mask.shape != (size, self.action_horizon)
                    or query_valid.dtype != torch.bool or query_valid.shape != (size,)
                    or step['action'].shape != (size, self.action_horizon, self.action_dim)):
                raise ValueError('Require explicit known-good action and query support')
            mask = mask & query_valid[:, None]
            rows = mask.any(-1)
            if not bool(rows.any()):
                continue
            observed = {key: value[rows] for key, value in step['obs'].items()}
            raw_history = {key: ({name: value[rows] for name, value in values.items()}
                if isinstance(values, dict) else values[rows]) for key, values in step['history'].items()}
            history = self.normalized_history(raw_history)
            with self.obs_encoder.condition(encoding, history):
                condition, _ = self.obs_encoder(self.normalizer.normalize(observed))
            clean = step['action'][rows].masked_fill(~mask[rows, :, None], 0)
            if not torch.isfinite(clean).all():
                raise ValueError('Nonfinite physically admitted action target')
            trajectory = self.normalizer['action'].normalize(clean).masked_fill(~mask[rows, :, None], 0)
            repeats = self.train_diffusion_n_samples
            trajectory = trajectory.repeat_interleave(repeats, 0)
            condition = condition.repeat_interleave(repeats, 0)
            random = self.draw_randomness(size) if supplied is None else supplied[index]
            wanted = (size, repeats, self.action_horizon, self.action_dim)
            if (random.noise.shape != wanted or random.perturbation.shape != wanted
                    or random.timesteps.shape != wanted[:2] or random.timesteps.dtype != torch.long
                    or not torch.isfinite(random.noise).all() or not torch.isfinite(random.perturbation).all()
                    or (random.timesteps < 0).any()
                    or (random.timesteps >= self.noise_scheduler.config.num_train_timesteps).any()):
                raise ValueError('Invalid independently sampled diffusion loss randomness')
            noise = random.noise[rows].flatten(0, 1)
            perturbation = random.perturbation[rows].flatten(0, 1)
            timesteps = random.timesteps[rows].flatten()
            noisy = self.noise_scheduler.add_noise(trajectory, noise + self.input_pertub * perturbation, timesteps)
            prediction = self.model(noisy, timesteps, local_cond=None, global_cond=condition)
            kind = self.noise_scheduler.config.prediction_type
            if kind not in ('epsilon', 'sample'):
                raise ValueError('Unsupported native diffusion prediction type')
            target = noise if kind == 'epsilon' else trajectory
            error = (prediction - target).square().mean(-1)
            repeated_mask = mask[rows].repeat_interleave(repeats, 0)
            numerator = numerator + error[repeated_mask].sum()
            support += int(mask.sum())
        # Report raw action-position support, not repeated diffusion draws.
        denominator = support * self.train_diffusion_n_samples
        loss = numerator / denominator if denominator else numerator
        self._report = dict(control='bpp_history_matched', action_target_count=support,
            diffusion_draw_count=denominator, query_rows=size, unroll=len(steps),
            loss=float(loss.detach()), semantic_labels_consumed=0)
        return loss

    def get_training_report(self):
        if self._report is None:
            raise ValueError('No completed control loss forward')
        return dict(self._report)

    @torch.no_grad()
    def prompt_canonical(self, prompt, *, model_version, normalizer_version, prompt_uid):
        if self.training or any(not isinstance(value, str) or not value for value in
                                (model_version, normalizer_version, prompt_uid)):
            raise ValueError('Inference prompt requires eval mode and explicit versions')
        self._prompt_encoding = self.encode_training_prompt(prompt)
        self._prompt_version = (model_version, normalizer_version, prompt_uid)

    @torch.no_grad()
    def predict_history_action(self, obs, history, *, prompt_version, generator=None):
        if self.training or self._prompt_encoding is None or prompt_version != self._prompt_version:
            raise ValueError('Require the exact current eval prompt/model/normalizer version')
        history = self.normalized_history(history)
        with self.obs_encoder.condition(self._prompt_encoding, history):
            condition, metadata = self.obs_encoder(self.normalizer.normalize(obs))
        size = len(condition)
        data = torch.zeros(size, self.action_horizon, self.action_dim, device=self.device, dtype=self.dtype)
        sampled = self.conditional_sample(data, torch.zeros_like(data, dtype=torch.bool),
                                         global_cond=condition, generator=generator, **self.kwargs)
        prediction = self.normalizer['action'].unnormalize(sampled)
        return dict(action=prediction, action_pred=prediction, obs_encoder_metadata=metadata)

    def prompt(self, prompt_dict):
        raise ValueError('Native prompt API lacks complete physical terminal/time metadata')

    def set_normalizer(self, normalizer):
        self.reset()
        super().set_normalizer(normalizer)

    def reset(self, action_exec_horizon=None):
        self._prompt_encoding, self._prompt_version, self._report = None, None, None
        super().reset(action_exec_horizon=action_exec_horizon)

    def train(self, mode=True):
        self.reset()
        return super().train(mode)

    def _apply(self, fn, recurse=True):
        self.reset()
        return super()._apply(fn, recurse=recurse)

    def load_state_dict(self, *args, **kwargs):
        self.reset()
        return super().load_state_dict(*args, **kwargs)
