"""KSP v7.2 policy: BPP's DiffusionUnetPolicy (U-Net and sampler unchanged, global-cond width from the encoder) with
the latent-key-program objective (spec §4):
    L = L_diff + beta_KL [KL(sg q || p) + 0.05 KL(q || sg p)] + lambda sum_i pi_i + beta_cf L_cf
plus schedules, the counterfactual key-swap regulariser, transition statistics for the test-time filter, JSONL
diagnostics, and the inference loop (compile prompt once, filter progress per control cycle)."""

from __future__ import annotations

import json
import math
import os
import time
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from behavior_prompting.train_network.policy.diffusion_unet_policy import DiffusionUnetPolicy

DEFAULT_TRAIN7 = dict(
    lambda_star=3e-4, lambda_ramp=(0.2, 0.5),
    beta_kl=0.1, kl_ramp=(0.1, 0.4), kl_reverse=0.05,
    use_cf=True, beta_cf=0.1, cf_ramp=(0.2, 0.4), cf_fraction=0.5, cf_margin=0.1,
    total_train_steps=None, log_every=50, log_path=None, feasibility_key='action_feasible',
    trans_window=48, control_period=12, trans_start=0.7,
)


def _lin(progress, start, end, v0, v1):
    if progress <= start:
        return v0
    if progress >= end:
        return v1
    return v0 + (v1 - v0) * (progress - start) / (end - start)


def _rank():
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return int(os.environ.get('RANK', '0'))


def _detach(x):
    if isinstance(x, torch.Tensor):
        return x.detach()
    if isinstance(x, dict):
        return {k: _detach(v) for k, v in x.items()}
    return x


class KSP7Policy(DiffusionUnetPolicy):
    def __init__(self, *args, ksp7_train: Optional[dict] = None, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = dict(DEFAULT_TRAIN7)
        cfg.update(dict(ksp7_train or {}))
        self.ksp7_train_cfg = cfg
        self.register_buffer('ksp_step', torch.zeros((), dtype=torch.long))
        self.register_buffer('trans_sum', torch.zeros(2, dtype=torch.float64))   # [sum delta-rank, sum delta-t]
        self.ksp_total_train_steps: Optional[int] = cfg['total_train_steps']
        self._cf_cache: Optional[dict] = None
        if self.train_diffusion_n_samples != 1:
            raise ValueError('KSP7 assumes train_diffusion_n_samples == 1 (LIBERO config)')

    # ------------------------------------------------------------------------------------------------ utils
    def get_optimizer(self, lr, weight_decay, **kwargs):
        """BPP passes cfg.optimizer through, so betas arrive as an omegaconf ListConfig and are stored in the optimizer
        param_groups; Accelerate's load_state reads optimizer.bin with torch.load(weights_only=True) (torch >= 2.6),
        which rejects ListConfig, so --resume-state failed. Same values as plain floats."""
        if 'betas' in kwargs:
            kwargs['betas'] = tuple(float(b) for b in kwargs['betas'])
        return super().get_optimizer(lr=lr, weight_decay=weight_decay, **kwargs)

    def ksp_progress(self) -> float:
        total = self.ksp_total_train_steps
        if not total:
            return 1.0
        return min(1.0, float(self.ksp_step.item()) / float(total))

    def transition(self):
        """(stay, +1, >=+2) per control cycle from the hindsight posteriors (Poisson on the mean ordinal rate)."""
        dr, dt = (float(x) for x in self.trans_sum.tolist())
        if dt <= 0:
            return (0.6, 0.3, 0.1)
        mu = max(0.0, dr / dt) * float(self.ksp7_train_cfg['control_period'])
        p0 = math.exp(-mu)
        p1 = mu * math.exp(-mu)
        return (p0, p1, max(1e-3, 1.0 - p0 - p1))

    def _prep_prompt(self, prompt: dict) -> dict:
        return dict(obs=prompt['obs'], action=self.normalizer['action'].normalize(prompt['action']),
                    action_raw=prompt['action'], metadata=prompt['metadata'])

    def _log(self, record: Dict) -> None:
        c = self.ksp7_train_cfg
        path = c['log_path'] or os.path.join(os.environ.get('KSP_LOG_DIR', os.getcwd()), f'ksp7_train_log.rank{_rank()}.jsonl')
        try:
            with open(path, 'a') as stream:
                stream.write(json.dumps(record) + '\n')
        except OSError:
            pass

    @torch.no_grad()
    def _update_transitions(self, batch, aux, comp):
        meta = batch.get('ksp7_query') if isinstance(batch, dict) else None
        q = aux.get('q')
        if meta is None or q is None:
            return
        ep = meta['episode'].reshape(-1).to(q.device)
        t = meta['t'].reshape(-1).to(q.device).float()
        ranks = comp['ranks'].detach().float()
        r_all = torch.cat([ranks, ranks[-1:] + 1.0])
        r = r_all[q.argmax(dim=1)]
        same = (ep[:, None] == ep[None, :])
        dt = t[None, :] - t[:, None]
        ok = same & (dt > 0) & (dt <= float(self.ksp7_train_cfg['trans_window']))
        if ok.any():
            drk = (r[None, :] - r[:, None]).clamp_min(0.0)
            self.trans_sum[0] += float(drk[ok].sum())
            self.trans_sum[1] += float(dt[ok].sum())

    # ------------------------------------------------------------------------------------------------ loss
    def compute_loss(self, batch):
        c = self.ksp7_train_cfg
        enc = self.obs_encoder
        if self.training and self.ksp_total_train_steps is None:
            raise RuntimeError('KSP7 needs ksp_total_train_steps (set by the KSP7 workspace or ksp7_train.total_train_steps)')
        progress = self.ksp_progress() if self.training else 1.0
        enc.progress = progress
        obs = dict(batch['obs'])
        prompt = obs.pop('prompt')
        comp = enc.compile_prompt(self._prep_prompt(prompt))
        nactions = self.normalizer['action'].normalize(batch['action'])
        current = enc.encode_current(obs)
        cond, aux = enc.read(None, comp, actions=nactions, mode='train', current=current)

        feas = batch.get(c['feasibility_key']) if isinstance(batch, dict) else None
        noise = torch.randn(nactions.shape, device=nactions.device)
        noise_new = noise + self.input_pertub * torch.randn(nactions.shape, device=nactions.device)
        timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (nactions.shape[0],),
                                  device=nactions.device).long()
        noisy = self.noise_scheduler.add_noise(nactions, noise_new, timesteps)
        pred_type = self.noise_scheduler.config.prediction_type
        target = noise if pred_type == 'epsilon' else nactions

        def diff_loss(cond_):
            pred = self.model(noisy, timesteps, local_cond=None, global_cond=cond_)
            per_step = F.mse_loss(pred, target, reduction='none').float().mean(dim=-1)        # (B, H)
            if feas is None:
                return per_step.mean()
            f = feas.to(per_step)
            per_sample = (per_step * f).sum(1) / f.sum(1).clamp_min(1.0)
            wgt = (f.sum(1) > 0).to(per_sample)
            return (per_sample * wgt).sum() / wgt.sum().clamp_min(1.0)

        l_diff = diff_loss(cond)
        loss = l_diff
        logs = dict(l_diff=float(l_diff.detach()))
        if self.training:
            q, p = aux['q'], aux['p']
            beta_kl = _lin(progress, c['kl_ramp'][0], c['kl_ramp'][1], 0.0, c['beta_kl'])
            if q is not None:
                lq, lp = torch.log(q.clamp_min(1e-8)), torch.log(p.float().clamp_min(1e-8))
                kl_f = (q.detach() * (lq.detach() - lp)).sum(1).mean()
                kl_r = (q * (lq - lp.detach())).sum(1).mean()
                kl = kl_f + c['kl_reverse'] * kl_r
                loss = loss + beta_kl * kl
                logs.update(kl=float(kl.detach()), H_q=float(-(q * lq).sum(1).mean()),
                            H_p=float(-(p * lp).sum(1).mean()),
                            agree=float((q.argmax(1) == p.argmax(1)).float().mean()))
            lam = _lin(progress, c['lambda_ramp'][0], c['lambda_ramp'][1], 0.0, c['lambda_star'])
            loss = loss + lam * comp['gate_penalty']
            beta_cf = _lin(progress, c['cf_ramp'][0], c['cf_ramp'][1], 0.0, c['beta_cf'])
            cache = self._cf_cache
            if (c['use_cf'] and cache is not None and beta_cf > 0
                    and torch.rand(()) < c['cf_fraction']):
                cond_s, _ = enc.read(None, cache, actions=nactions, mode='swap', current=current)
                l_swap = diff_loss(cond_s)
                margin = c['cf_margin'] * l_diff.detach()
                l_cf = F.relu(l_diff + margin - l_swap)
                loss = loss + beta_cf * l_cf
                logs.update(l_swap=float(l_swap.detach()), l_cf=float(l_cf.detach()))
            self._cf_cache = _detach(comp)
            loss = loss + enc.touch()
            if progress >= float(c['trans_start']):     # sharp posteriors only (hard-gate phase); rank-0 buffer
                self._update_transitions(batch, aux, comp)
            with torch.no_grad():
                self.ksp_step += 1
            step = int(self.ksp_step.item())
            if step == 1 or step % int(c['log_every']) == 1:
                logs.update(step=step, time=time.time(), progress=progress, loss=float(loss.detach()),
                            beta_kl=beta_kl, lam=lam, beta_cf=beta_cf, n=comp['n'],
                            kept=int(comp['keep'].sum()), expected_keys=float(comp['pi'].sum()),
                            log_alpha_mean=float(comp['log_alpha'].mean()), gate_beta=comp['beta'],
                            tau=enc.tau(), prior_window=enc.prior_window_prob(), transition=list(self.transition()),
                            w_entropy=float(-(aux['wt'] * aux['wt'].clamp_min(1e-8).log()).sum(1).mean()))
                for k in ('e_ego', 'e_obj', 'conf'):
                    if k in aux:
                        logs[k] = aux[k].float().mean(dim=(0, 1)).tolist()
                if 'e_ego' in aux:
                    tot = (aux['e_ego'] + aux['e_obj']).float().mean(dim=(0, 1)).clamp_min(1e-8)
                    logs['ego_fraction'] = (aux['e_ego'].float().mean(dim=(0, 1)) / tot).tolist()
                if 'm' in aux:
                    logs['m_mean'] = float(aux['m'].mean())
                self._log(logs)
        return loss

    # ------------------------------------------------------------------------------------------------ inference
    @torch.inference_mode()
    def prompt(self, prompt_dict: Dict):
        enc = self.obs_encoder
        enc.progress = 1.0
        comp = enc.compile_prompt(self._prep_prompt(prompt_dict), compact=True)
        enc.compiled = comp
        enc.start_filter(self.transition())

    def reset(self, action_exec_horizon=None):
        self.obs_encoder.reset()

    def predict_action(self, obs_dict: Dict[str, torch.Tensor], fixed_action_prefix: torch.Tensor = None,
                       need_weights: bool = False, average_attn_weights: bool = False, **unused) -> Dict:
        enc = self.obs_encoder
        obs = dict(obs_dict)
        if 'prompt' in obs:
            self.prompt(obs.pop('prompt'))
        if enc.compiled is None:
            raise RuntimeError('call prompt() before predict_action()')
        cond, aux = enc.read(obs, enc.compiled, actions=None, mode='eval')
        B = cond.shape[0]
        cond_data = torch.zeros(size=(B, self.action_horizon, self.action_dim), device=self.device, dtype=self.dtype)
        cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
        nsample = self.conditional_sample(condition_data=cond_data, condition_mask=cond_mask, local_cond=None,
                                          global_cond=cond, **self.kwargs)
        action_pred = self.normalizer['action'].unnormalize(nsample)
        comp = enc.compiled
        trace = dict(prior=aux['p'].float().cpu().numpy(), belief=aux['w'].float().cpu().numpy(),
                     window=aux['wt'].float().cpu().numpy(),
                     kept_indices=comp['kept_indices'].cpu().numpy())
        if 'm' in aux:
            trace['match'] = aux['m'].float().cpu().numpy()
            trace['ego_fraction'] = (aux['e_ego'] / (aux['e_ego'] + aux['e_obj']).clamp_min(1e-8)).float().cpu().numpy()
        enc.trace = trace
        return dict(action=action_pred, action_pred=action_pred, obs_encoder_metadata=dict(ksp7_trace=trace))
