"""KSP policy: BPP's DiffusionUnetPolicy with (i) per-key gate pricing, (ii) optional
per-step feasibility masking of the action loss, (iii) a step counter driving the
encoder's schedules, (iv) lightweight JSONL diagnostics and (v, KSP v5) the synthetic
training key belief `batch['ksp_belief']` handed to the encoder as an INPUT (the loss is
unchanged). The UNet is unchanged."""

from __future__ import annotations

import json
import os
import time
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from behavior_prompting.train_network.policy.diffusion_unet_policy import DiffusionUnetPolicy
from behavior_prompting.train_network.utils.prompt_util import normalize_obs_with_optional_prompt

DEFAULT_TRAIN = dict(
    lambda_star=1e-3,         # per-key price; sweep {1e-4, 3e-4, 1e-3, 3e-3}
    lambda_start=0.1,         # lambda = 0 before this progress fraction
    lambda_end=0.4,           # linear ramp to lambda_star
    total_train_steps=None,   # per-rank optimizer steps; set by the KSP workspace if None
    feasibility_key='action_feasible',
    log_every=50,
    log_path=None,            # default: $KSP_LOG_DIR/ksp_train_log.rank{r}.jsonl or cwd
)


def _rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return int(os.environ.get('RANK', '0'))


class KeyStateDiffusionUnetPolicy(DiffusionUnetPolicy):
    def __init__(self, *args, ksp_train: Optional[dict] = None, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = dict(DEFAULT_TRAIN)
        cfg.update(dict(ksp_train or {}))
        self.ksp_train_cfg = cfg
        self.register_buffer('ksp_step', torch.zeros((), dtype=torch.long))
        self.ksp_total_train_steps: Optional[int] = cfg['total_train_steps']

    # ---------------------------------------------------------------- utils
    def ksp_progress(self) -> float:
        total = self.ksp_total_train_steps
        if not total:
            return 1.0
        return min(1.0, float(self.ksp_step.item()) / float(total))

    def ksp_lambda(self, progress: float) -> float:
        c = self.ksp_train_cfg
        if progress <= c['lambda_start']:
            return 0.0
        if progress >= c['lambda_end']:
            return float(c['lambda_star'])
        return float(c['lambda_star']) * (progress - c['lambda_start']) / (c['lambda_end'] - c['lambda_start'])

    def _log(self, record: Dict) -> None:
        c = self.ksp_train_cfg
        path = c['log_path'] or os.path.join(os.environ.get('KSP_LOG_DIR', os.getcwd()),
                                            f'ksp_train_log.rank{_rank()}.jsonl')
        try:
            with open(path, 'a') as stream:
                stream.write(json.dumps(record) + '\n')
        except OSError:
            pass

    def _attach_normalizer(self) -> None:
        # plain attribute (not a registered submodule): state_dict / EMA keys unchanged
        try:
            self.obs_encoder.__dict__['_ksp_action_normalizer'] = self.normalizer['action']
        except (KeyError, AttributeError):
            pass

    def prompt(self, prompt_dict):
        self._attach_normalizer()
        return super().prompt(prompt_dict)

    def predict_action(self, obs_dict, *args, **kwargs):
        self._attach_normalizer()
        return super().predict_action(obs_dict, *args, **kwargs)

    # ----------------------------------------------------------------- loss
    def compute_loss(self, batch):
        if self.training and self.ksp_total_train_steps is None:
            raise RuntimeError('KSP needs ksp_total_train_steps (set by KSPTrainPolicyWorkspace or ksp_train.total_train_steps)')
        progress = self.ksp_progress() if self.training else 1.0
        self.obs_encoder.ksp_progress = progress

        self._attach_normalizer()
        nobs = normalize_obs_with_optional_prompt(batch['obs'], self.normalizer)
        nactions = self.normalizer['action'].normalize(batch['action'])
        belief = batch.get('ksp_belief') if (isinstance(batch, dict) and self.training) else None
        log_step = self.training and (int(self.ksp_step.item()) + 1) % int(self.ksp_train_cfg['log_every']) == 1
        rng0 = None
        if log_step and belief is not None:
            rng0 = (torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        self.obs_encoder.__dict__['_ksp_belief_batch'] = belief
        self.obs_encoder.__dict__['_ksp_diag'] = bool(log_step)
        try:
            global_cond, meta = self.obs_encoder(nobs)
        finally:
            self.obs_encoder.__dict__['_ksp_belief_batch'] = None
            self.obs_encoder.__dict__['_ksp_diag'] = False

        feas = batch.get(self.ksp_train_cfg['feasibility_key'], None) if isinstance(batch, dict) else None
        if feas is not None:
            feas = feas.to(device=nactions.device, dtype=nactions.dtype)
            if feas.shape != nactions.shape[:2]:
                raise ValueError(f'feasibility mask {tuple(feas.shape)} != action horizon {tuple(nactions.shape[:2])}')
        if self.train_diffusion_n_samples != 1:
            r = self.train_diffusion_n_samples
            global_cond = torch.repeat_interleave(global_cond, repeats=r, dim=0)
            nactions = torch.repeat_interleave(nactions, repeats=r, dim=0)
            if feas is not None:
                feas = torch.repeat_interleave(feas, repeats=r, dim=0)

        trajectory = nactions
        noise = torch.randn(trajectory.shape, device=trajectory.device)
        noise_new = noise + self.input_pertub * torch.randn(trajectory.shape, device=trajectory.device)
        timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps,
                                  (nactions.shape[0],), device=trajectory.device).long()
        noisy = self.noise_scheduler.add_noise(trajectory, noise_new, timesteps)
        pred = self.model(noisy, timesteps, local_cond=None, global_cond=global_cond)
        pred_type = self.noise_scheduler.config.prediction_type
        if pred_type == 'epsilon':
            target = noise
        elif pred_type == 'sample':
            target = trajectory
        else:
            raise ValueError(f'Unsupported prediction type {pred_type}')

        per_step = F.mse_loss(pred, target, reduction='none').float().mean(dim=-1)   # (B, H)
        if feas is None:
            loss_act = per_step.mean()
        else:
            per_sample = (per_step * feas).sum(dim=1) / feas.sum(dim=1).clamp_min(1.0)
            weight = (feas.sum(dim=1) > 0).to(per_sample.dtype)
            loss_act = (per_sample * weight).sum() / weight.sum().clamp_min(1.0)

        loss_act_flat = None
        if (rng0 is not None and getattr(self.obs_encoder, 'ksp_cfg', {}).get('use_belief')
                and feas is None and self.train_diffusion_n_samples == 1):
            # direct evidence that the belief is used (v5 review S5): same encoder randomness (RNG replayed),
            # same noise / timesteps, flat belief
            flat = dict(belief)
            flat['mode'] = torch.ones_like(belief['mode'])
            state = torch.get_rng_state()
            cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            torch.set_rng_state(rng0[0])
            if rng0[1] is not None:
                torch.cuda.set_rng_state_all(rng0[1])
            self.obs_encoder.__dict__['_ksp_belief_batch'] = flat
            try:
                with torch.no_grad():
                    gc_flat, _ = self.obs_encoder(nobs)
                    pred_flat = self.model(noisy, timesteps, local_cond=None, global_cond=gc_flat)
                    loss_act_flat = float(F.mse_loss(pred_flat, target).float())
            finally:
                self.obs_encoder.__dict__['_ksp_belief_batch'] = None
                torch.set_rng_state(state)
                if cuda_state is not None:
                    torch.cuda.set_rng_state_all(cuda_state)

        loss = loss_act
        gate = meta.get('ksp_gate_penalty') if isinstance(meta, dict) else None
        lam = 0.0
        if self.training and gate is not None:
            lam = self.ksp_lambda(progress)
            loss = loss + lam * gate
            # zero-weighted term keeps the scorer in the graph even when lambda == 0
            if lam == 0.0:
                loss = loss + gate * 0.0

        if self.training:
            with torch.no_grad():
                self.ksp_step += 1
            step = int(self.ksp_step.item())
            if step % int(self.ksp_train_cfg['log_every']) == 1 or step == 1:
                stats = dict(meta.get('ksp_stats', {})) if isinstance(meta, dict) else {}
                stats.update(step=step, time=time.time(), loss=float(loss.detach()),
                             loss_act=float(loss_act.detach()), lambda_=lam,
                             gate_penalty=float(gate.detach()) if gate is not None else None,
                             feasible_fraction=float(feas.mean()) if feas is not None else 1.0,
                             b_det=float(self.obs_encoder.b_det.detach()) if hasattr(self.obs_encoder, 'b_det') else None,
                             b_q=float(self.obs_encoder.b_q.detach()) if hasattr(self.obs_encoder, 'b_q') else None,
                             belief_w=(self.obs_encoder.belief_w.detach().float().cpu().tolist()
                                       if hasattr(self.obs_encoder, 'belief_w') else None),
                             belief_modes=(torch.bincount(belief['mode'].long().reshape(-1).cpu(), minlength=4).tolist()
                                           if belief is not None else None),
                             belief_rules=(torch.bincount(belief['rule'].long().reshape(-1).cpu(), minlength=4).tolist()
                                           if belief is not None and 'rule' in belief else None),
                             belief_diag=meta.get('ksp_belief_diag') if isinstance(meta, dict) else None,
                             loss_act_flat_belief=loss_act_flat,
                             total_train_steps=self.ksp_total_train_steps)
                self._log(stats)
        return loss
