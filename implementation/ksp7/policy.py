"""KSP v7.3 policy: BPP's DiffusionUnetPolicy (U-Net and sampler unchanged, global-cond width from the encoder) with
the latent-key-program objective (v7.2 spec §4, v7.3 spec §3):
    L = L_diff + beta_fwd KL(sg q || p) + 0.05 beta_rev KL(q || sg p) + lambda sum_i pi_i + beta_cf L_cf
        + beta_flat [KL(q || pi_t) + 0.5 KL(p || pi_t)] + 0.1 (L_mono + L_rate) + 0.1 L_nec
plus schedules (compression ramps gated by the adaptive prompt-use signal S), the per-sample counterfactual key swap
with same-scene hard negatives, the prompt-necessity head, transition statistics for the test-time filter, JSONL
diagnostics, and the inference loop (compile prompt once, filter progress per control cycle)."""

from __future__ import annotations

import json
import math
import os
import random
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from behavior_prompting.train_network.policy.diffusion_unet_policy import DiffusionUnetPolicy

LEGACY_TRAIN_PRE_V77 = dict(budget_mode='dual', rec_weight=0.0, beta_cf=0.2, cf_every=2)      # runs prepared before v7.7 (no cfg_version)

DEFAULT_TRAIN7 = dict(
    cfg_version='v7.7',
    lambda_star=3e-4, lambda_ramp=(0.2, 0.5),
    beta_kl=0.1, kl_ramp=(0.1, 0.4), kl_reverse=0.05,
    # round 7 (§11 M2): the CF hinge had zero gradient (S_hard >> margin) at ~15-20 % wall time -> beta_cf 0; the swap
    # read stays as the necessity / S_hard meter every 8th step
    use_cf=True, beta_cf=0.0, cf_ramp=(0.1, 0.3), cf_fraction=0.5, cf_margin=0.1,
    total_train_steps=None, log_every=50, log_path=None, feasibility_key='action_feasible',
    trans_window=48, control_period=12, trans_start=0.7,
    # ---- v7.3 ----
    flat_start=True, beta_flat=0.5, flat_end=0.4, flat_prior_weight=0.5,          # F1 flat start
    mono_weight=0.1, rate_weight=0.1, rate_chunk=20,                               # F1 monotone + rate cap
    done_mask=True, done_margin=20,                                                # F3 DONE only in the last chunk
    necessity_weight=0.0,          # (iii) v7.5: OFF as a loss (it collapsed the correlation geometry); C-nec 0.1 + detach
    necessity_meter=True,          # v7.5: head trained on DETACHED features, accuracy logged (no gradient into the reader)
    cf_clock='compression',        # v7.5: the CF hinge ramps on the compression clock (0 until the S_hard unlock)
    # ---- v7.6 ----
    eq_weight_corr=0.1, eq_weight_fit=0.1, eq_weight_fine=0.05,     # association equivariance L_eq
    keep_budget=0.4,               # Lagrangian budget on the expected kept fraction (None = v7.5 fixed price lambda*)
    budget_ramp=(0.2, 0.5),        # rho*(pc): 1.0 -> keep_budget over this compression-clock interval
    budget_eta=1e-2, budget_lambda_max=10.0, budget_ema=100,      # r3 §7.4.1: 0.1 cap saturated before log alpha moved
    budget_mode='softtopk',        # v7.7: exact per-prompt soft top-k (encoder gate_mode='softtopk'); 'dual' / 'topk' = ablations
    rec_weight=0.5,                # v7.7 prompt self-reconstruction L_rec (the "which" signal; needs encoder rec_enable)
    eq_every=2,                    # r3 §7.4.3: L_eq on odd steps only (CF swap on even steps) -> +6 % step time
    q_entropy_beta=0.0,
    effect_weight=0.5,             # v8: BCE of the effect function g against the query demo's own effect timeline            # r3 §7.3.3 fallback: entropy price beta_H * H(q), ramped on the compression clock
    cf_every=8,                    # meter cadence (v7.3-v7.6: 2); deterministic steps, never step 0
    cf_late_phase=0.4, cf_low_t_frac=0.2, cf_low_t_share=0.5,                      # v7.3.1: weight where the goal is readable
    hard_negatives=None, hard_frac=0.7,                                            # F2 {task_name: [3 neighbours]}
    adaptive=True, use_threshold=0.10, use_ema=200, use_floor=0.1, use_deadline=0.4,   # (v); v7.4: on S_hard
    # ---- v7.4 ----
    prefill_bank=True,             # fill the raw-prompt bank with one prompt per task at the first training step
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
        user = dict(ksp7_train or {})
        cfg = dict(DEFAULT_TRAIN7)
        if 'cfg_version' not in user:
            cfg.update(LEGACY_TRAIN_PRE_V77)
        cfg.update(user)
        self.ksp7_train_cfg = cfg
        self.register_buffer('ksp_step', torch.zeros((), dtype=torch.long))
        self.register_buffer('trans_sum', torch.zeros(2, dtype=torch.float64))   # [sum delta-rank, sum delta-t]
        # v7.3 (v): EMA of the relative swap gap S and the progress at which compression was unlocked (-1 = locked)
        self.register_buffer('use_s', torch.zeros((), dtype=torch.float64))
        self.register_buffer('use_unlock', torch.full((), -1.0, dtype=torch.float64))
        # v7.6 budget dual variable and EMA of the expected kept fraction
        self.register_buffer('budget_lambda', torch.zeros((), dtype=torch.float64))
        self.register_buffer('budget_rho_ema', torch.ones((), dtype=torch.float64))
        self.ksp_total_train_steps: Optional[int] = cfg['total_train_steps']
        self._ksp_step_host: Optional[int] = None     # host copy of ksp_step (reading the buffer blocks on the GPU)
        self._cf_cache: Optional[dict] = None
        self._cf_bank: Dict[str, dict] = {}            # v7.4: task_name -> RAW prompt (uint8 images), compiled fresh
        self._prefilled = False
        self.probe_progress: Optional[float] = None    # eval / probes: schedule position of a mid-training checkpoint
        hn = cfg.get('hard_negatives') or {}
        self._hard_neg: Dict[str, List[str]] = {str(k): [str(x) for x in v] for k, v in dict(hn).items()}
        self._rng: Optional[random.Random] = None                                  # review L1: seeded per rank lazily
        self._cf_stats = dict(swaps=0, hard=0)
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

    def _load_from_state_dict(self, *args, **kwargs):
        self._ksp_step_host = None                    # resume / checkpoint load: re-read ksp_step once
        return super()._load_from_state_dict(*args, **kwargs)

    def _ksp_step_value(self) -> int:
        if getattr(self, '_ksp_step_host', None) is None:
            self._ksp_step_host = int(self.ksp_step.item())
        return self._ksp_step_host

    def ksp_progress(self) -> float:
        total = self.ksp_total_train_steps
        if not total:
            return 1.0
        return min(1.0, float(self._ksp_step_value()) / float(total))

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

    # ------------------------------------------------------------------------------------------------ v7.3 helpers
    def _compression(self, progress: float):
        """(v) -> (shift, unlocked). Compression ramps (reverse KL, lambda, prior-window) run on progress - shift."""
        c = self.ksp7_train_cfg
        if not c['adaptive']:
            return 0.0, True
        u = float(self.use_unlock.item())
        if u < 0 and progress >= float(c['use_deadline']):
            self.use_unlock.fill_(float(c['use_deadline']))
            u = float(c['use_deadline'])
        if u < 0:
            return 0.0, False
        return max(0.0, u - float(c['use_floor'])), True

    def _update_use(self, num: float, den: float, is_hard: bool, progress: float):
        """v7.4 S_hard: EMA of the ratio of sums (l_swap - l_true) / l_true over late & low-noise samples of FRESH
        same-scene swaps. Every rank calls this on every CF step (the all_reduce must not depend on the per-rank
        hard / random draw); ranks without a hard swap contribute zeros. Returns the step's pooled ratio or None."""
        c = self.ksp7_train_cfg
        h = 1.0 if is_hard else 0.0
        t = torch.tensor([num * h, den * h, h], device=self.use_s.device, dtype=torch.float64)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(t)
        n_, d_, k_ = (float(x) for x in t.tolist())
        if k_ <= 0 or d_ <= 0:
            return None
        ratio = n_ / d_
        alpha = min(1.0, float(c['cf_every']) / (float(c['use_ema']) * max(float(c['hard_frac']), 1e-3)))
        self.use_s.mul_(1.0 - alpha).add_(alpha * ratio)
        if (c['adaptive'] and float(self.use_unlock.item()) < 0 and float(self.use_s.item()) > float(c['use_threshold'])):
            self.use_unlock.fill_(max(progress, float(c['use_floor'])))
        return ratio

    def _rand(self) -> random.Random:
        if self._rng is None:
            self._rng = random.Random(int(torch.initial_seed()) + 1009 * _rank())
        return self._rng

    # ---- v7.4 raw-prompt bank (stale-bank fix): swaps are compiled fresh with the current weights ----
    @staticmethod
    def _bank_store(prompt: dict, rgb_keys) -> dict:
        """Raw prompt (batch dim 1) -> bank entry: rgb as uint8 (x * 255 rounded), everything else detached."""
        obs = {}
        for k, v in prompt['obs'].items():
            v = v.detach()
            obs[k] = (v.float().clamp(0, 1) * 255.0).round().to(torch.uint8) if k in rgb_keys else v.clone()
        return dict(obs=obs, action=prompt['action'].detach().clone(),
                    metadata={k: (v.detach().clone() if isinstance(v, torch.Tensor) else v)
                              for k, v in prompt['metadata'].items()})

    @staticmethod
    def _bank_load(entry: dict, rgb_keys) -> dict:
        obs = {k: (v.float() / 255.0 if k in rgb_keys else v) for k, v in entry['obs'].items()}
        return dict(obs=obs, action=entry['action'], metadata=entry['metadata'])

    def _bank_mb(self) -> float:
        tot = 0
        for e in self._cf_bank.values():
            tot += sum(x.numel() * x.element_size() for x in e['obs'].values() if isinstance(x, torch.Tensor))
        return tot / 2 ** 20

    def _prefill(self) -> None:
        """v7.4 §2.3: one prompt per training task (warp off) so hard negatives exist from step 0. Reads the live
        KSP7 batched dataset of this process (ksp7.data registers it); silently skipped if unavailable."""
        self._prefilled = True
        try:
            from .data import KSP7CrossEpisodeBatchedByTaskDataset as DS
            from behavior_prompting.common.pytorch_util import add_batch_dim
        except Exception:                                   # pragma: no cover - import guard
            return
        ds = DS.live()
        if ds is None:
            import warnings
            warnings.warn('KSP7 pre-fill: no live KSP7 batched dataset in this process; the bank fills lazily')
            return
        rgb = set(self.obs_encoder.rgb_keys)
        saved = ds.__dict__.get('warp_config', None)
        ds.warp_config = dict(DS.warp_config or {}, p_warp=0.0)
        try:
            for task in sorted(ds._plans):
                if str(task) in self._cf_bank:
                    continue
                prompt = add_batch_dim(ds._prompt_item(int(ds._plans[task][2][0])))
                def dev(v):
                    if isinstance(v, dict):
                        return {kk: dev(vv) for kk, vv in v.items()}
                    if isinstance(v, (torch.Tensor, np.ndarray)):
                        return torch.as_tensor(v).to(self.device)
                    return v
                prompt = dev(prompt)
                self._cf_bank[str(task)] = self._bank_store(prompt, rgb)
        finally:
            if saved is None:
                ds.__dict__.pop('warp_config', None)
            else:
                ds.warp_config = saved

    def _swap_prompt(self, task_name: Optional[str]):
        """F2: a same-scene hard negative from the raw bank with prob hard_frac, else a random other task.
        -> (raw prompt or None, is_hard). The fallback (first steps without pre-fill only) may be the same task:
        every rank must take the CF branch on the same steps (DDP), so it is not skipped."""
        c = self.ksp7_train_cfg
        rng = self._rand()
        rgb = self.obs_encoder.rgb_keys
        others = [k for k in self._cf_bank if k != task_name]
        hard = [k for k in self._hard_neg.get(str(task_name), []) if k in self._cf_bank and k != task_name]
        if hard and rng.random() < float(c['hard_frac']):
            return self._bank_load(self._cf_bank[rng.choice(hard)], rgb), True
        if others:
            return self._bank_load(self._cf_bank[rng.choice(others)], rgb), False
        return (self._bank_load(self._cf_cache, rgb) if self._cf_cache is not None else None), False

    @staticmethod
    def _max_kept_rank(ranks: torch.Tensor, valid0: torch.Tensor) -> torch.Tensor:
        """ranks[valid0].max() if any chunk is kept, else ranks.max(); same value, no host sync."""
        masked = ranks.masked_fill(~valid0, float('-inf')).max()
        return torch.where(valid0.any(), masked, ranks.max())

    @staticmethod
    def _expected_rank(probs: torch.Tensor, ranks: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
        n = ranks.shape[0]
        return (probs[:, :n].float() * ranks.float()).sum(1) + probs[:, n].float() * (K + 1.0)

    def _flat_start(self, q, p, ranks, valid0, t, T, progress):
        """F1: KL(q || pi_t) + w KL(p || pi_t), pi_t Gaussian on the ordinal index centred at 1 + (t/T)(K - 1)."""
        c = self.ksp7_train_cfg
        K = self._max_kept_rank(ranks, valid0)
        rho = 1.0 + (t / T.clamp_min(1.0)).clamp(0.0, 1.0) * (K - 1.0)                     # (B,)
        # max(1, 0.3 K) as a device op (float(K) blocked the host every step of the flat-start phase)
        sig = (0.3 * K.float()).clamp_min(1.0) * max(0.0, 1.0 - progress / float(c['flat_end'])) + 0.5
        r_all = torch.cat([ranks.float(), (K + 1.0).reshape(1)])                           # (n + 1,)
        logit = -(r_all.unsqueeze(0) - rho.unsqueeze(1)) ** 2 / (2.0 * sig ** 2)
        ok = torch.cat([valid0, valid0.new_ones(1)]).unsqueeze(0)
        logit = logit.masked_fill(~ok, -1e4)
        log_pi = torch.log_softmax(logit, dim=1)

        def kl(a):
            a = a.float().clamp_min(1e-8)
            return (a * (a.log() - log_pi)).sum(1).mean()
        return kl(q) + float(c['flat_prior_weight']) * kl(p)

    @staticmethod
    def _monotone(er: torch.Tensor, ep: torch.Tensor, t: torch.Tensor, chunk: float):
        pair = ((ep[:, None] == ep[None, :]) & (t[:, None] < t[None, :])).to(er.dtype)
        cnt = pair.sum().clamp_min(1.0)               # mean over the pairs; 0 (in the graph) when there are none
        di = er[:, None] - er[None, :]                                                     # E_i - E_j, i earlier
        mono = (F.relu(di) * pair).sum() / cnt
        cap = (t[None, :] - t[:, None]) / chunk + 1.0
        rate = (F.relu(-di - cap) * pair).sum() / cnt
        return mono, rate

    def _v82_labels(self, meta, comp):
        """v8.2: query targets are per TEACHER key of the prompt (data: ksp7.world.query_targets); the memory holds
        teacher keys or compiled keys, mapped to teacher keys by comp['v82_teacher_index'] (-1 = unmatched: no row).
        -> y (B, n), mask (B, n), valid (B,) rows with labels, label_j (NaN unless every key of the row is labelled)."""
        if meta is None or 'eff_y' not in meta or comp.get('v82_teacher_index') is None:
            return None
        n = int(comp['n'])
        y_t = meta['eff_y'].to(self.device).float()                                     # (B, MAX)
        m_q = meta['eff_m'].to(self.device).reshape(-1)                                 # (B,) number of teacher keys or 0
        ti = comp['v82_teacher_index'].to(self.device).long().reshape(-1)[:n]
        ok_key = (ti >= 0) & (ti < y_t.shape[1])
        y = y_t[:, ti.clamp(0, y_t.shape[1] - 1)]                                       # (B, n)
        row = m_q > 0
        mask = row.unsqueeze(1) & ok_key.unsqueeze(0) & (ti.unsqueeze(0) < m_q.unsqueeze(1))
        yt = y
        part = comp.get('partner')
        if part is not None:
            part = part.to(self.device).long().reshape(-1)[:n]
            yt = torch.where((part >= 0).unsqueeze(0), torch.maximum(y, y[:, part.clamp_min(0)]), y)
        label_j = torch.cumprod(yt, dim=1).sum(1)
        full = mask.all(1)
        label_j = torch.where(full, label_j, torch.full_like(label_j, float('nan')))
        return dict(y=y, valid=row, mask=mask, label_j=label_j)

    def _v8_labels(self, meta, prompt, comp):
        """v8 self-supervision: effect labels y (B, n) of every query row from its own demo, valid where the query
        demo has the same effect-key kinds as the prompt (same task -> normally all rows); label progress
        j = sum_k prod_{i<=k} y_i (NaN where invalid)."""
        if meta is None or 'eff_y' not in meta:
            return None
        n = int(comp['n'])
        pk = prompt['metadata'].get('ksp8_kinds') if isinstance(prompt.get('metadata'), dict) else None
        if pk is None:
            return None
        pk = torch.as_tensor(pk).reshape(-1)[:n].to(self.device)
        y = meta['eff_y'].to(self.device).float()
        kq = meta['eff_kinds'].to(self.device)
        mq = meta['eff_m'].to(self.device).reshape(-1)
        if y.shape[1] < n:
            return None
        y = y[:, :n]
        valid = (mq == n) & (kq[:, :n] == pk.unsqueeze(0)).all(1)
        yt = y
        part = prompt['metadata'].get('ksp8_partner')
        if part is not None:                                   # a release supersedes its grasp ('holding' labels)
            part = torch.as_tensor(part).reshape(-1)[:n].to(self.device).long()
            yt = torch.where((part >= 0).unsqueeze(0), torch.maximum(y, y[:, part.clamp_min(0)]), y)
        label_j = torch.cumprod(yt, dim=1).sum(1)
        label_j = torch.where(valid, label_j, torch.full_like(label_j, float('nan')))
        return dict(y=y, valid=valid, label_j=label_j)

    # ------------------------------------------------------------------------------------------------ loss
    def compute_loss(self, batch):
        c = self.ksp7_train_cfg
        enc = self.obs_encoder
        if self.training and self.ksp_total_train_steps is None:
            raise RuntimeError('KSP7 needs ksp_total_train_steps (set by the KSP7 workspace or ksp7_train.total_train_steps)')
        progress = self.ksp_progress() if self.training else (
            1.0 if self.probe_progress is None else float(self.probe_progress))
        enc.progress = progress
        shift, unlocked = self._compression(progress) if self.training else (0.0, True)
        enc.compress_shift = shift if unlocked else None
        pc = progress - shift                                                             # compression clock
        obs = dict(batch['obs'])
        prompt = obs.pop('prompt')
        task_name = None
        if isinstance(batch.get('metadata'), dict):
            task_name = batch['metadata'].get('task_name')
            if isinstance(task_name, (list, tuple)):
                task_name = task_name[0]
        meta = batch.get('ksp7_query') if isinstance(batch, dict) else None
        t_q = T_q = ep_q = done_ok = None
        if meta is not None:
            t_q = meta['t'].reshape(-1).to(self.device).float()
            ep_q = meta['episode'].reshape(-1).to(self.device)
            if 'T' in meta:
                T_q = meta['T'].reshape(-1).to(self.device).float()
                if c['done_mask']:
                    done_ok = t_q >= (T_q - float(c['done_margin']))
        if self.training and c['use_cf'] and c['prefill_bank'] and not self._prefilled:
            self._prefill()
        if self.training:
            s_ = self._ksp_step_value()
            ee = max(1, int(c['eq_every']))
            enc._eq_due = (ee == 1) or (s_ % ee == ee - 1)
            enc._topk_rho = (getattr(self, '_topk_rho_host', None) if c['budget_mode'] in ('topk', 'softtopk')
                             else None)
        comp = enc.compile_prompt(self._prep_prompt(prompt))
        nactions = self.normalizer['action'].normalize(batch['action'])
        current = enc.encode_current(obs)
        if enc.cfg.get('v8') and enc.cfg.get('v82'):
            eff = self._v82_labels(meta, comp)
        else:
            eff = self._v8_labels(meta, prompt, comp) if enc.cfg.get('v8') else None
        enc._v8_label_j = eff['label_j'] if eff is not None else None
        cond, aux = enc.read(None, comp, actions=nactions, mode='train', current=current, done_ok=done_ok)
        enc._v8_label_j = None

        # CF step decided up front (deterministic across ranks): on CF steps half of the samples get a LOW diffusion
        # timestep, where the goal is readable (P1b: BPP's prompt effect is +45 % at low t vs +13.5 % at high t)
        step0 = self._ksp_step_value() if self.training else 0      # host copy of ksp_step (no per-step sync)
        swap, is_hard = (None, False)
        # never on step 0 of a run / resume: every rank has at least its own previous prompt from step 1 on, so all
        # ranks take the CF branch (and its all_reduce) on the same steps even if a pre-fill failed on one of them
        if self.training and c['use_cf'] and step0 > 0 and step0 % int(c['cf_every']) == 0 and \
                (self._cf_bank or self._cf_cache is not None):
            raw, is_hard = self._swap_prompt(task_name)
            if raw is not None:
                # v7.4: compile the negative NOW with the current weights (no grad; no M_c statistics)
                with torch.no_grad():
                    swap = enc.compile_prompt(self._prep_prompt(raw), update_stats=False)
        feas = batch.get(c['feasibility_key']) if isinstance(batch, dict) else None
        noise = torch.randn(nactions.shape, device=nactions.device)
        noise_new = noise + self.input_pertub * torch.randn(nactions.shape, device=nactions.device)
        n_t = int(self.noise_scheduler.config.num_train_timesteps)
        low_t = max(1, int(round(float(c['cf_low_t_frac']) * n_t)))
        timesteps = torch.randint(0, n_t, (nactions.shape[0],), device=nactions.device).long()
        if swap is not None:
            k = int(round(float(c['cf_low_t_share']) * nactions.shape[0]))
            timesteps[:k] = torch.randint(0, low_t, (k,), device=nactions.device)
        noisy = self.noise_scheduler.add_noise(nactions, noise_new, timesteps)
        pred_type = self.noise_scheduler.config.prediction_type
        target = noise if pred_type == 'epsilon' else nactions

        def diff_loss(cond_):
            """-> (scalar, per-sample (B,), sample weights (B,))"""
            pred = self.model(noisy, timesteps, local_cond=None, global_cond=cond_)
            per_step = F.mse_loss(pred, target, reduction='none').float().mean(dim=-1)        # (B, H)
            if feas is None:
                per_sample = per_step.mean(1)
                wgt = torch.ones_like(per_sample)
            else:
                f = feas.to(per_step)
                per_sample = (per_step * f).sum(1) / f.sum(1).clamp_min(1.0)
                wgt = (f.sum(1) > 0).to(per_sample)
            return (per_sample * wgt).sum() / wgt.sum().clamp_min(1.0), per_sample, wgt

        l_diff, ls_true, wgt = diff_loss(cond)
        loss = l_diff
        # diagnostics stay on the device and are read back only on logging steps (a float() per step blocks the host)
        logs = dict(l_diff=l_diff.detach())
        if self.training:
            step0 = self._ksp_step_value()                   # ksp_step before this step's increment
            log_now = step0 + 1 == 1 or (step0 + 1) % int(c['log_every']) == 1
            q, p = aux['q'], aux['p']
            ranks = aux['ranks'].detach().float()
            valid0 = comp['keep'].bool()
            K = self._max_kept_rank(ranks, valid0)
            beta_fwd = _lin(progress, c['kl_ramp'][0], c['kl_ramp'][1], 0.0, c['beta_kl'])
            beta_rev = _lin(pc, c['kl_ramp'][0], c['kl_ramp'][1], 0.0, c['beta_kl']) if unlocked else 0.0
            if q is not None:
                lq, lp = torch.log(q.clamp_min(1e-8)), torch.log(p.float().clamp_min(1e-8))
                kl_f = (q.detach() * (lq.detach() - lp)).sum(1).mean()
                kl_r = (q * (lq - lp.detach())).sum(1).mean()
                loss = loss + beta_fwd * kl_f + c['kl_reverse'] * beta_rev * kl_r
                if log_now:
                    logs.update(kl=float(kl_f.detach()), kl_r=float(kl_r.detach()),
                                H_q=float(-(q * lq).sum(1).mean()), H_p=float(-(p * lp).sum(1).mean()),
                                agree=float((q.argmax(1) == p.argmax(1)).float().mean()))
                # F1 flat start + monotone consistency (query episode's own clock; no cross-demo alignment)
                beta_flat = _lin(progress, 0.0, c['flat_end'], c['beta_flat'], 0.0) if c['flat_start'] else 0.0
                if beta_flat > 0 and T_q is not None:
                    l_flat = self._flat_start(q, p, ranks, valid0, t_q, T_q, progress)
                    loss = loss + beta_flat * l_flat
                    logs['l_flat'] = l_flat.detach()
                if t_q is not None and (c['mono_weight'] > 0 or c['rate_weight'] > 0):
                    eq = self._expected_rank(q, ranks, K)
                    epr = self._expected_rank(p, ranks, K)
                    mq, rq = self._monotone(eq, ep_q, t_q, float(c['rate_chunk']))
                    mp, rp = self._monotone(epr, ep_q, t_q, float(c['rate_chunk']))
                    loss = loss + c['mono_weight'] * (mq + mp) + c['rate_weight'] * (rq + rp)
                    logs.update(l_mono=(mq + mp).detach(), l_rate=(rq + rp).detach())
                    if log_now and T_q is not None:
                        ph = (t_q / T_q.clamp_min(1.0))
                        if ph.numel() > 2 and float(ph.std()) > 0:
                            for name, e in (('rank_phase_corr', eq), ('rank_phase_corr_p', epr)):
                                if float(e.detach().std()) > 0:
                                    logs[name] = float(torch.corrcoef(torch.stack([e.detach(), ph]))[0, 1])
            if c['keep_budget'] is None:
                if enc.cfg.get('gate_mode', 'hc') == 'softtopk':
                    raise ValueError("keep_budget=None (fixed price) needs the encoder gate_mode='hc'")
                lam = _lin(pc, c['lambda_ramp'][0], c['lambda_ramp'][1], 0.0, c['lambda_star']) if unlocked else 0.0
                loss = loss + lam * comp['gate_penalty']
            elif c['budget_mode'] in ('topk', 'softtopk'):
                if c['budget_mode'] == 'topk' and not enc.cfg.get('gate_topk', False):
                    raise ValueError("budget_mode='topk' needs the encoder flag gate_topk=True")
                if c['budget_mode'] == 'softtopk' and enc.cfg.get('gate_mode') != 'softtopk':
                    raise ValueError("budget_mode='softtopk' needs the encoder flag gate_mode='softtopk'")
                if abs(float(enc.cfg.get('gate_topk_rho', -1)) - float(c['keep_budget'])) > 1e-6:
                    raise ValueError('encoder gate_topk_rho (the evaluation kept fraction) must equal keep_budget')
                lam = 0.0
                rho_target = (_lin(pc, c['budget_ramp'][0], c['budget_ramp'][1], 1.0, float(c['keep_budget']))
                              if unlocked else 1.0)
                self._topk_rho_host = rho_target                              # used by the next compile
                logs.update(rho_hat=comp['pi'].sum().detach() / max(1, int(comp['n'])), rho_target=rho_target)
            else:
                # v7.6 §2.2: "how many" is a budget (dual ascent), "which" is learned by the gate
                lam = float(self.budget_lambda.item())
                rho_target = (_lin(pc, c['budget_ramp'][0], c['budget_ramp'][1], 1.0, float(c['keep_budget']))
                              if unlocked else 1.0)
                rho_hat = comp['pi'].sum() / max(1, int(comp['n']))
                loss = loss + lam * (rho_hat - rho_target)
                with torch.no_grad():
                    a_ = 1.0 / float(c['budget_ema'])
                    self.budget_rho_ema.mul_(1.0 - a_).add_(a_ * rho_hat.detach().double())
                    new = float(self.budget_lambda.item()) + float(c['budget_eta']) * (
                        float(self.budget_rho_ema.item()) - rho_target)
                    self.budget_lambda.fill_(min(max(new, 0.0), float(c['budget_lambda_max'])))
                logs.update(rho_hat=rho_hat.detach(), rho_target=rho_target, budget_lambda=self.budget_lambda.detach().float())
            if float(c['rec_weight']) > 0 and getattr(enc, 'key_rec', None) is not None and 'acts' in comp:
                pf = prompt.get(c['feasibility_key']) if isinstance(prompt, dict) else None
                rec_err, l_rec = enc.rec_loss(comp, feas=pf)
                loss = loss + float(c['rec_weight']) * l_rec
                logs['l_rec'] = l_rec.detach()
                if log_now:
                    with torch.no_grad():
                        _, l_all = enc.rec_loss(comp, feas=pf, z=torch.ones_like(comp['z']))
                        _, l_kept = enc.rec_loss(comp, feas=pf, z=comp['keep'].reshape(-1).float())   # deterministic set
                        # round 5 (§9.2 G-b' (4)): equal-count random subsets (+ last chunk), 5 draws
                        nk, kk = int(comp['z'].numel()), int(comp['keep'].sum())
                        l_rand = []
                        for _ in range(5):
                            zr = torch.zeros(nk, device=comp['z'].device)
                            zr[-1] = 1.0
                            if kk > 1 and nk > 1:
                                zr[torch.randperm(nk - 1, device=zr.device)[:kk - 1]] = 1.0
                            l_rand.append(float(enc.rec_loss(comp, feas=pf, z=zr)[1]))
                    logs.update(l_rec_all=float(l_all), l_rec_kept=float(l_kept),
                                rec_fidelity=float(l_kept) / max(1e-8, float(l_all)),
                                l_rec_random=float(np.mean(l_rand)),
                                rec_vs_random=float(l_kept) / max(1e-8, float(np.mean(l_rand))))
            if enc.cfg.get('v82') and aux.get('g_logit') is not None:
                # v8.2 (§M.7): one effect function, three row types (query / self / change), equal weights
                pm = prompt['metadata']
                gl = aux['g_logit'].float()
                l_q = gl.sum() * 0.0
                if eff is not None:
                    mk = eff['mask'].float()
                    bce = F.binary_cross_entropy_with_logits(gl, eff['y'], reduction='none')
                    l_q = (bce * mk).sum() / mk.sum().clamp_min(1.0)
                sl = comp['v82_self_logit'].float()
                sy = torch.as_tensor(pm['ksp8_self_y']).to(self.device).float().reshape(sl.shape)
                sm = torch.as_tensor(pm['ksp8_self_m']).to(self.device).float().reshape(sl.shape)
                l_s = (F.binary_cross_entropy_with_logits(sl, sy, reduction='none') * sm).sum() / sm.sum().clamp_min(1.0)
                hl = comp['v82_h_logit'].float()
                hy = torch.as_tensor(pm['ksp8_change']).to(self.device).float().reshape(hl.shape)
                hm = torch.as_tensor(pm['ksp8_change_m']).to(self.device).float().reshape(hl.shape)
                # class-balanced: most candidates are transit / pauses (no change)
                pos_w = ((hm * (1 - hy)).sum() / (hm * hy).sum().clamp_min(1.0)).clamp(1.0, 20.0).detach()
                l_c = (F.binary_cross_entropy_with_logits(hl, hy, reduction='none', pos_weight=pos_w) * hm).sum() \
                    / hm.sum().clamp_min(1.0)
                l_g = (l_q + l_s + l_c) / 3.0
                loss = loss + float(c['effect_weight']) * l_g
                logs.update(l_g=l_g.detach(), l_gq=l_q.detach(), l_gs=l_s.detach(), l_gc=l_c.detach())
                if log_now:
                    with torch.no_grad():
                        if eff is not None and bool(eff['mask'].any()):
                            mkb = eff['mask']
                            logs['g_acc'] = float(((gl > 0) == (eff['y'] > 0.5))[mkb].float().mean())
                            fj = torch.isfinite(eff['label_j'])
                            if bool(fj.any()):
                                logs['j_mae'] = float((aux['j'].float() - eff['label_j'])[fj].abs().mean())
                            logs['eff_valid'] = float(eff['valid'].float().mean())
                        smb = sm > 0
                        if bool(smb.any()):
                            logs['self_acc'] = float(((sl > 0) == (sy > 0.5))[smb].float().mean())
                        hp_, hn_ = (hm * hy) > 0, (hm * (1 - hy)) > 0
                        accs = [float(((hl > 0) == (hy > 0.5))[mm].float().mean()) for mm in (hp_, hn_) if bool(mm.any())]
                        if accs:
                            logs['change_bacc'] = float(np.mean(accs))
                        pr = comp.get('v82_pr')
                        if pr is not None:
                            logs.update(key_precision=pr['precision'], key_recall=pr['recall'])
                        logs.update(n_keys=int(comp['n']), n_cand=int(comp.get('n_candidates', 0)),
                                    used_teacher=float(bool(comp.get('v82_used_teacher'))),
                                    p_teacher=float(enc.v82_teacher_p()))
            elif eff is not None and aux.get('g_logit') is not None:
                gl = aux['g_logit'].float()
                ok = eff['valid'].float()
                bce = F.binary_cross_entropy_with_logits(gl, eff['y'], reduction='none').mean(1)
                l_g = (bce * ok).sum() / ok.sum().clamp_min(1.0)
                loss = loss + float(c['effect_weight']) * l_g
                logs['l_g'] = l_g.detach()
                if log_now:
                    with torch.no_grad():
                        okb = eff['valid']
                        acc = ((gl > 0).float() == (eff['y'] > 0.5).float()).float().mean(1)
                        logs.update(g_acc=float(acc[okb].mean()) if bool(okb.any()) else None,
                                    j_mae=float((aux['j'].float() - eff['label_j'].nan_to_num(0.0)).abs()[okb].mean())
                                    if bool(okb.any()) else None,
                                    eff_valid=float(okb.float().mean()), n_keys=int(comp['n']))
            if float(c['q_entropy_beta']) > 0 and q is not None:
                beta_h = (_lin(pc, c['budget_ramp'][0], c['budget_ramp'][1], 0.0, float(c['q_entropy_beta']))
                          if unlocked else 0.0)
                if beta_h > 0:
                    h_q = -(q * torch.log(q.clamp_min(1e-8))).sum(1).mean()
                    loss = loss + beta_h * h_q
                    logs['beta_h'] = beta_h
            if 'l_eq_corr' in comp:
                l_eq = (c['eq_weight_corr'] * comp['l_eq_corr'] + c['eq_weight_fit'] * comp['l_eq_fit']
                        + c['eq_weight_fine'] * comp['l_eq_fine'])
                loss = loss + l_eq
                self._last_eq_logs = dict(l_eq_corr=comp['l_eq_corr'].detach(), l_eq_fit=comp['l_eq_fit'].detach(),
                                          l_eq_fine=comp['l_eq_fine'].detach())
                logs.update(self._last_eq_logs)
            elif getattr(self, '_last_eq_logs', None) is not None:
                # L_eq runs on odd steps (eq_every=2) but logs are written on even steps: log the last computed values
                logs.update(self._last_eq_logs)
            if c['cf_clock'] == 'compression':
                beta_cf = _lin(pc, c['cf_ramp'][0], c['cf_ramp'][1], 0.0, c['beta_cf']) if unlocked else 0.0
            else:
                beta_cf = _lin(progress, c['cf_ramp'][0], c['cf_ramp'][1], 0.0, c['beta_cf'])
            # M2: hindsight-leak meter = loss on prior-window samples vs posterior-window samples
            draw = getattr(enc, '_win_draw', None)
            if draw is not None and draw['use_prior'].shape[0] == ls_true.shape[0]:
                up = draw['use_prior'].reshape(-1)
                if log_now and up.any() and (~up).any():
                    logs.update(l_diff_pw=float(ls_true[up].mean()), l_diff_qw=float(ls_true[~up].mean()))
            if swap is not None:
                cond_s, aux_s = enc.read(None, swap, actions=nactions, mode='swap', current=current, done_ok=done_ok,
                                         scaffold_tokens=aux.get('scaf'))
                self._cf_stats['swaps'] += 1
                self._cf_stats['hard'] += int(is_hard)
                l_swap, ls_swap, _ = diff_loss(cond_s)
                # v7.3.1 weighting (critique §5): same-scene negatives share the approach phase, so early samples must
                # NOT be pushed apart (margin 0 there: the hinge only forbids the swap from being better);
                # weight late-phase and low-noise samples, where the goal is readable
                late = torch.ones_like(ls_true, dtype=torch.bool)
                if t_q is not None and T_q is not None:
                    late = (t_q / T_q.clamp_min(1.0)) >= float(c['cf_late_phase'])
                low = timesteps < low_t
                if is_hard:
                    omega = 1.0 + late.float() + low.float()
                    margin = c['cf_margin'] * ls_true.detach() * late.float()
                else:
                    omega = torch.ones_like(ls_true)
                    margin = c['cf_margin'] * ls_true.detach()
                hinge = F.relu(ls_true + margin - ls_swap)
                l_cf = (omega * wgt * hinge).sum() / (omega * wgt).sum().clamp_min(1e-6)
                if beta_cf > 0:
                    loss = loss + beta_cf * l_cf
                ratio = float(((l_swap - l_diff) / l_diff.clamp_min(1e-8)).detach())
                sel_ll = (late & low).float() * wgt                                   # late & low-noise samples
                num = float(((ls_swap.detach() - ls_true.detach()) * sel_ll).sum())
                den = float((ls_true.detach() * sel_ll).sum())
                s_step = self._update_use(num, den, is_hard, progress)   # unlock on S_hard (fresh, late & low-t)
                logs.update(l_swap=float(l_swap.detach()), l_cf=float(l_cf.detach()), swap_ratio=ratio)
                logs['swap_ratio_ll_hard' if is_hard else 'swap_ratio_ll_rand'] = num / max(den, 1e-8)
                if s_step is not None:
                    logs['s_hard_step'] = s_step
                use_nec = c['necessity_weight'] > 0 or c['necessity_meter']
                if use_nec and 'nec_feat' in aux and 'nec_feat' in aux_s:
                    meter = c['necessity_weight'] <= 0
                    ft, fs = aux['nec_feat'], aux_s['nec_feat']
                    if meter:                       # v7.5: trains only the head; the reader gets no gradient
                        ft, fs = ft.detach(), fs.detach()
                    d_true = enc.necessity_logit(ft)
                    d_swap = enc.necessity_logit(fs)
                    l_nec = 0.5 * (F.binary_cross_entropy_with_logits(d_true, torch.ones_like(d_true))
                                   + F.binary_cross_entropy_with_logits(d_swap, torch.zeros_like(d_swap)))
                    loss = loss + (0.1 if meter else c['necessity_weight']) * l_nec
                    acc = 0.5 * ((d_true > 0).float().mean() + (d_swap < 0).float().mean())
                    logs.update(l_nec=l_nec.detach(), nec_acc=acc)
                    logs['nec_acc_hard' if is_hard else 'nec_acc_rand'] = acc
            raw_now = self._bank_store(prompt, set(enc.rgb_keys))                # refresh with this batch's demo
            self._cf_cache = raw_now
            if task_name is not None:
                self._cf_bank[str(task_name)] = raw_now
            loss = loss + enc.touch()
            if progress >= float(c['trans_start']):     # sharp posteriors only (hard-gate phase); rank-0 buffer
                self._update_transitions(batch, aux, comp)
            with torch.no_grad():
                self.ksp_step += 1
            step = step0 + 1
            self._ksp_step_host = step
            if log_now:
                logs = {k: float(v) if isinstance(v, torch.Tensor) else v for k, v in logs.items()}
                logs.update(step=step, time=time.time(), progress=progress, loss=float(loss.detach()),
                            beta_kl=beta_fwd, beta_rev=beta_rev, lam=lam, beta_cf=beta_cf, n=comp['n'],
                            kept=int(comp['keep'].sum()), expected_keys=float(comp['pi'].sum()),
                            log_alpha_mean=float(comp['log_alpha'].mean()), gate_beta=comp['beta'],
                            tau=enc.tau(), prior_window=enc.prior_window_prob(), transition=list(self.transition()),
                            w_entropy=float(-(aux['wt'] * aux['wt'].clamp_min(1e-8).log()).sum(1).mean()),
                            use_s=float(self.use_s.item()), s_hard=float(self.use_s.item()), use_unlock=float(self.use_unlock.item()),
                            compress_shift=(shift if unlocked else None), bank=len(self._cf_bank),
                            bank_mb=round(self._bank_mb(), 1), gate_clock=enc.gate_clock() if hasattr(enc, 'gate_clock') else None,
                            hard_used=(self._cf_stats['hard'] / max(1, self._cf_stats['swaps'])))
                if hasattr(enc, 'log_scale') and hasattr(enc, 'proj_c'):
                    # r3 §7.4.7: collapse pathway diagnostics (correspondence temperature, projection norm)
                    with torch.no_grad():
                        for ci_, k_ in enumerate(enc.rgb_keys):
                            logs[f'log_scale_{ci_}'] = float(enc.log_scale[ci_])
                            logs[f'proj_c_norm_{ci_}'] = float(enc.proj_c[k_].weight.norm())
                        logs['log_scale_f'] = float(enc.log_scale_f)
                try:
                    from .prompt_plan import bend_mask
                    if enc.cfg.get('v82'):
                        raise KeyError('v8.2 prompts hold candidates, not chunks')
                    nb = int(comp['keep'].numel())
                    bm = torch.as_tensor(bend_mask(prompt['action'][0].float().cpu().numpy().reshape(nb, -1, 10)))
                    kp_ = comp['keep'].reshape(-1).bool().cpu()
                    if int(bm.sum()) > 0:
                        logs.update(kept_bend_recall=float((kp_ & bm).sum()) / float(bm.sum()),
                                    bend_share=float(bm.float().mean()))
                except (KeyError, ValueError, RuntimeError):
                    pass
                ev = comp.get('is_event')
                if ev is not None and int(ev.sum()) > 0:
                    kp = comp['keep'].reshape(-1).bool()
                    logs.update(kept_event_recall=float((kp & ev).sum()) / float(ev.sum()),
                                kept_event_share=float((kp & ev).sum()) / max(1.0, float(kp.sum())),
                                event_share=float(ev.float().mean()))
                if hasattr(enc, 'composer_tau'):
                    logs.update(composer_tau=enc.composer_tau(), scaffold_drop=enc.scaffold_drop())
                for k in ('e_att', 'e_ego', 'e_obj', 'conf'):
                    if k in aux:
                        logs[k] = aux[k].float().mean(dim=(0, 1)).tolist()
                if 'e_ego' in aux:
                    tot = (aux['e_ego'] + aux['e_obj']).float().mean(dim=(0, 1)).clamp_min(1e-8)
                    logs['ego_fraction'] = (aux['e_ego'].float().mean(dim=(0, 1)) / tot).tolist()
                if 'r_att_map' in aux:
                    logs['r_att_mean'] = aux['r_att_map'].float().mean(1).tolist()
                if hasattr(enc, 'static_map'):
                    logs['static_map'] = [[round(float(x), 3) for x in row] for row in enc.static_map.tolist()]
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
        if aux.get('g_logit') is not None:
            # v8: effect probabilities and progress per step (re-localisation metrics read these)
            trace['effect'] = torch.sigmoid(aux['g_logit'].float()).cpu().numpy()
            trace['progress'] = aux['j'].float().cpu().numpy()
        if 'm' in aux:
            trace['match'] = aux['m'].float().cpu().numpy()
            trace['ego_fraction'] = (aux['e_ego'] / (aux['e_ego'] + aux['e_obj']).clamp_min(1e-8)).float().cpu().numpy()
        enc.trace = trace
        return dict(action=action_pred, action_pred=action_pred, obs_encoder_metadata=dict(ksp7_trace=trace))
