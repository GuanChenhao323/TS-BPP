"""Key-State Prompting (KSP v5 = v4 compiler + key-belief reader): a redesigned prompt
representation (a) and prompt reader (b) on top of BPP's PairPromptObsEncoder. BPP's
diffusion decoder (c) and the 15360-d global condition are unchanged.

v5 (design/v5_FINAL_key_belief_prompting.md): detail tokens / symmetric reader are OFF by
default (R = 0; kept only as ablation switches). New: a key belief enters every decoder
layer as an extra additive cross-attention bias w_l * clamp(log g_i, -3, 0) (w_l init 0,
so step 0 == KSP == BPP). Training beliefs are synthetic, label-free inputs supplied by the
data pipeline (chunk c*, corruption mode, shift); at inference a forward filter over the
kept keys (prior-free likelihood pass + stay/+1/+2/back-jump transitions) produces them.

New (a) "Key-State Compiler"
    * 1 Hz candidate chunks with BPP's pooled base token p_i (unchanged pooling).
    * detail tokens: R learned-query pooled summaries of the PENULTIMATE ViT block's
      patch tokens of both cameras (spatial detail allocated only to kept keys).
    * a PE-free, context-aware Key-State Scorer -> hard-concrete gate z_i, priced per
      key (lambda * E[#keys]) by the policy loss.
    * time measured in key ordinal: soft rank r_i = sum_{j<=i} z_j, interpolated PE.
New (b) "Key-State Reader"
    * BPP's 10 current tokens + R current detail tokens (same DetailPool) read the gated
      key groups through BPP's own 6-layer decoder; the gate enters as an additive
      log z bias on cross-attention logits; only the 10 BPP tokens are output.

Everything starts from BPP: with all gates open and the scheduled biases at -inf the
output equals BPP exactly; at -6 it is within ~e^-6 attention mass.
Design spec: docs/collaboration/design/v4_FINAL_key_state_prompting.md.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers.attention_pool import AttentionPoolLatent
from torch.nn.modules.transformer import _detect_is_causal_mask, _get_seq_len

from behavior_prompting.train_network.model.prompt.prompt_obs_encoder import PairPromptObsEncoder

DEFAULT_KSP: Dict = dict(
    use_gate=True,             # False => no selection (dense ablation, gate fixed open)
    ordinal_pe=True,           # False => BPP absolute PE (ablation A1-absPE)
    use_detail=False,          # v5: off (ablation switch; v4 stage A2)
    symmetric_reader=False,    # v5: off (ablation switch; v4 stage B)
    detail_tokens=4,           # R
    detail_heads=8,
    detail_mlp_ratio=2.0,
    gamma=-0.1, zeta=1.1,      # hard-concrete stretch
    beta_start=2.0 / 3.0, beta_end=1.0 / 3.0,
    beta_anneal_start=0.4, beta_anneal_end=0.7,
    hard_phase_start=0.7,      # deterministic hard gates + straight-through afterwards
    scorer_hidden=256, scorer_layers=2, scorer_heads=4, scorer_ffn=512,
    scorer_conv_kernel=5, scorer_conv_groups=8, scorer_dropout=0.1, scorer_bias_init=4.0,
    bias_start=-6.0, bias_ramp_end=0.2,   # beta_det(t), beta_q(t): -6 -> 0 over [0, 0.2T]
    pose_dropout_p=0.3, pose_dropout_keys=('ee_pos', 'ee_ori'),
    # heuristic selection controls (replace the learned gate; scorer unused):
    # None | 'uniform' | 'random' | 'gripper' | 'arclength' | 'changepoint' (PACE-style cues)
    fixed_keep_method=None, fixed_keep_fraction=0.35, gripper_key='gripper_states',
    gripper_event_threshold=0.5,   # in normalized units of the gripper proprio
    gate_pricing='per_key',        # 'per_key' (v4) | 'ratio' (ablation: length-normalized)
    new_lr_scale=4.0, table_lr_scale=1.0,
    eps=1e-6,
    # ---- v5 key belief
    use_belief=False,          # per-layer belief bias (w_l, init 0) + inference filter
    belief_sigma=0.75,         # final kernel width in keys (also used at inference)
    belief_sigma_start=1.5,    # wider while the gate is still dense (v5 review S4) ...
    belief_sigma_ramp=(0.1, 0.4),   # ... annealed linearly to belief_sigma over this progress window
    belief_center_offset=0.0,  # keys added to rho* (set from the W2 q0-vs-rho* offset diagnostic, v5 review S3)
    belief_clip=3.0,           # bias floor: belief is a soft prior, never a mask
    belief_w_max=2.0,          # clamp w_l <= 2 so the bias stays a soft prior
    belief_inject='kernel',    # inference: 'kernel' = training kernel around the filter mean (v5 review S1)
                               #            'logratio' = clamp(log(b / max b)) (ablation)
    belief_eval_mode='filter', # 'filter' | 'off' (w forced 0 = state-only) | 'history' (kappa = 0)
    belief_filter=None,        # dict overriding ksp.model.key_belief.DEFAULT_FILTER (p_stay, p_1, p_2, eps, kappa)
)


def _linear(progress: float, start: float, end: float, v0: float, v1: float) -> float:
    if progress <= start:
        return v0
    if progress >= end:
        return v1
    return v0 + (v1 - v0) * (progress - start) / (end - start)


def hard_concrete(log_alpha: torch.Tensor, beta: float, gamma: float, zeta: float, stochastic: bool) -> torch.Tensor:
    if stochastic:
        u = torch.rand_like(log_alpha).clamp(1e-6, 1.0 - 1e-6)
        s = torch.sigmoid((torch.log(u) - torch.log1p(-u) + log_alpha) / beta)
    else:
        s = torch.sigmoid(log_alpha)
    return (s * (zeta - gamma) + gamma).clamp(0.0, 1.0)


def expected_l0(log_alpha: torch.Tensor, beta: float, gamma: float, zeta: float) -> torch.Tensor:
    return torch.sigmoid(log_alpha - beta * math.log(-gamma / zeta))


# ----------------------------------------------------------------------------
# penultimate-block capture without hooks (deepcopy/EMA safe; keeps state_dict keys)
# ----------------------------------------------------------------------------

_CAPTURE_CLASSES: Dict[type, type] = {}


def _capture_forward(self, *args, **kwargs):
    out = self._ksp_base_forward(*args, **kwargs)
    if getattr(self, '_ksp_capture', False):
        self._ksp_buffer.append(out)
    return out


def _make_capture_class(base: type) -> type:
    if base in _CAPTURE_CLASSES:
        return _CAPTURE_CLASSES[base]
    name = 'KSPCapture' + base.__name__
    cls = type(name, (base,), {'forward': _capture_forward,
                                '_ksp_base_forward': base.forward,
                                '__module__': __name__})
    globals()[name] = cls  # picklable by reference
    _CAPTURE_CLASSES[base] = cls
    return cls


def install_capture(block: nn.Module) -> nn.Module:
    if not getattr(block, '_ksp_is_capture', False):
        block.__class__ = _make_capture_class(block.__class__)
        block._ksp_is_capture = True
    block._ksp_capture = False
    block._ksp_buffer = []
    return block


# ----------------------------------------------------------------------------
# modules
# ----------------------------------------------------------------------------


class KeyStateScorer(nn.Module):
    """PE-free, context-aware scorer: log alpha_i from content and its changes only."""

    def __init__(self, d_model: int, hidden: int, n_layers: int, n_heads: int, ffn: int,
                 conv_kernel: int, conv_groups: int, dropout: float, bias_init: float):
        super().__init__()
        self.conv = nn.Conv1d(d_model, d_model, conv_kernel, padding=conv_kernel // 2, groups=conv_groups)
        self.conv_norm = nn.LayerNorm(d_model)
        self.inp = nn.Linear(3 * d_model, hidden)
        layer = nn.TransformerEncoderLayer(hidden, n_heads, ffn, dropout=dropout, activation='gelu',
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 1)
        with torch.no_grad():
            self.head.weight.mul_(0.1)
            self.head.bias.fill_(bias_init)

    def forward(self, p: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        # p: (B, n, D) WITHOUT positional embedding; pad: (B, n) bool, True = padding
        valid = (~pad).unsqueeze(-1).to(p.dtype)
        x = p * valid
        x = self.conv_norm(x + self.conv(x.transpose(1, 2)).transpose(1, 2)) * valid
        prev = torch.cat([x[:, :1], x[:, :-1]], dim=1)
        nxt = torch.cat([x[:, 1:], x[:, -1:]], dim=1)
        nxt_valid = torch.cat([valid[:, 1:], torch.zeros_like(valid[:, :1])], dim=1)
        feats = torch.cat([x, (x - prev) * valid, (nxt - x) * nxt_valid * valid], dim=-1)
        h = F.gelu(self.inp(feats))
        h = self.encoder(h, src_key_padding_mask=pad)
        return self.head(self.out_norm(h)).squeeze(-1)


class KeyStatePromptObsEncoder(PairPromptObsEncoder):
    """Drop-in replacement for BPP's PairPromptObsEncoder (same constructor + `ksp` dict)."""

    def __init__(self, shape_meta: dict, obs_encoder, ksp: Optional[dict] = None, **kwargs):
        super().__init__(shape_meta=shape_meta, obs_encoder=obs_encoder, **kwargs)
        cfg = dict(DEFAULT_KSP)
        cfg.update(dict(ksp or {}))
        cfg['pose_dropout_keys'] = tuple(cfg['pose_dropout_keys'])
        self.ksp_cfg = cfg
        tok = self.obs_encoder
        if not self.prompt_with_obs_decoder_enabled or self.prompt_encoder_enabled:
            raise ValueError('KSP requires prompt_with_obs_decoder_enabled=True and prompt_encoder_enabled=False')
        if (tok.merge_prompt_tokens != 'obs_and_action' or tok.ignore_prompt_action or tok.prompt_has_no_obs_or_proprio
                or tok.concat_prompt_and_receding or tok.only_use_last_step_of_prompt
                or tok.cut_first_n_steps_of_prompt != 0 or tok.num_output_modalities_prompt != 1):
            raise ValueError('KSP requires the BPP LIBERO/UMI prompt tokenizer setting (merge_prompt_tokens=obs_and_action)')
        if not self.attention_sink_enabled:
            raise ValueError('KSP requires attention sinks (use_attention_sink=true)')
        if tok.separate_prompt_and_receding_obs_encoders:
            raise ValueError('KSP shares the ViT between prompt and current observations')
        if self.ignore_prompt or self.p_drop_prompt_tokens > 0:
            raise ValueError('ignore_prompt / prompt token dropout are not supported with KSP')

        D = self.prompt_pos_emb.shape[-1]
        self.n_emb_ksp = D
        self.max_chunks = int(self.prompt_pos_emb.shape[1])
        self.R = int(cfg['detail_tokens']) if (cfg['use_detail'] or cfg['symmetric_reader']) else 0
        self.use_memory_detail = bool(cfg['use_detail']) and self.R > 0
        self.use_query_detail = bool(cfg['symmetric_reader']) and self.R > 0

        vit_encoder = tok.prompt_obs_encoder
        self.rgb_keys: List[str] = list(vit_encoder.get_present_ordered_keys(tok.prompt_rgb_keys, [])[0])
        current_rgb = list(vit_encoder.get_present_ordered_keys(tok.current_obs_rgb_keys, [])[0])
        if self.R > 0 and current_rgb != self.rgb_keys:
            raise ValueError('Detail tokens require the same cameras in prompt and current observations')

        # scorer, ordinal table, type embeddings
        self.scorer = KeyStateScorer(D, cfg['scorer_hidden'], cfg['scorer_layers'], cfg['scorer_heads'],
                                     cfg['scorer_ffn'], cfg['scorer_conv_kernel'], cfg['scorer_conv_groups'],
                                     cfg['scorer_dropout'], cfg['scorer_bias_init'])
        self.ordinal_table = nn.Parameter(torch.zeros(self.max_chunks + 1, D))
        self.type_base = nn.Parameter(torch.zeros(1, D))

        names = vit_encoder.get_obs_names(rgb_keys=tok.prompt_rgb_keys, low_dim_keys=tok.prompt_low_dim_keys)
        self.pose_idx = [names.index(k) for k in cfg['pose_dropout_keys'] if k in names]
        self.pose_missing = nn.Parameter(torch.zeros(max(len(self.pose_idx), 1), D))

        self._capture_blocks: Dict[str, nn.Module] = {}
        if self.R > 0:
            models = [vit_encoder.key_model_map[k] for k in self.rgb_keys]
            if len({id(m) for m in models}) != len(models):
                raise ValueError('Detail tokens require one ViT per camera (share_rgb_model=False)')
            for key, vit in zip(self.rgb_keys, models):
                if not hasattr(vit, 'blocks') or len(vit.blocks) < 2:
                    raise ValueError('Detail tokens require a timm ViT backbone')
                self._capture_blocks[key] = install_capture(vit.blocks[-2])
            self.num_prefix = {k: int(getattr(m, 'num_prefix_tokens', 1)) for k, m in zip(self.rgb_keys, models)}
            self.ln_pen = nn.ModuleDict({k: nn.LayerNorm(D) for k in self.rgb_keys})
            self.cam_embed = nn.Parameter(torch.zeros(len(self.rgb_keys), D))
            self.detail_pool = AttentionPoolLatent(D, num_heads=cfg['detail_heads'], mlp_ratio=cfg['detail_mlp_ratio'],
                                                   latent_len=self.R, pool_type='')
            self.slot_embed = nn.Parameter(torch.randn(self.R, D) * 0.02)
            self.type_detail = nn.Parameter(torch.zeros(1, D))
            self.type_qdetail = nn.Parameter(torch.zeros(1, D))
            self.b_det = nn.Parameter(torch.zeros(()))
            self.b_q = nn.Parameter(torch.zeros(()))

        self.n_decoder_layers = len(self.prompt_with_obs_decoder.layers)
        if cfg['use_belief']:
            self.belief_w = nn.Parameter(torch.zeros(self.n_decoder_layers))

        # runtime state (not parameters)
        self.belief_filters: Dict[int, object] = {}
        self.belief_trace: Optional[dict] = None
        self.ksp_progress: float = 1.0
        self.keep_override: Optional[np.ndarray] = None
        self.compiled_info: Optional[dict] = None
        self._compiled_cache: Optional[dict] = None
        self.reinit_from_pretrained()

    # ------------------------------------------------------------------ init
    @torch.no_grad()
    def reinit_from_pretrained(self) -> None:
        """Copy BPP's absolute PE into the ordinal table and vit.norm into LN_pen.

        Must be called again after loading pretrained BPP weights (warm start), so that
        open gates reproduce BPP exactly.
        """
        pos = self.prompt_pos_emb[0]  # (max_chunks, D)
        self.ordinal_table[1:] = pos
        self.ordinal_table[0] = pos[0]
        if self.R > 0:
            vit_encoder = self.obs_encoder.prompt_obs_encoder
            for key in self.rgb_keys:
                norm = getattr(vit_encoder.key_model_map[key], 'norm', None)
                if isinstance(norm, nn.LayerNorm):
                    self.ln_pen[key].weight.copy_(norm.weight)
                    self.ln_pen[key].bias.copy_(norm.bias)

    def ksp_parameter_names(self) -> List[str]:
        base = set(n for n, _ in PairPromptObsEncoder.named_parameters(self))  # includes new params too
        new_prefixes = ('scorer.', 'ordinal_table', 'type_base', 'pose_missing', 'ln_pen.', 'cam_embed',
                        'detail_pool.', 'slot_embed', 'type_detail', 'type_qdetail', 'b_det', 'b_q', 'belief_w')
        return sorted(n for n in base if n.startswith(new_prefixes))

    # -------------------------------------------------------------- schedule
    def _progress(self) -> float:
        return float(self.ksp_progress) if self.training else 1.0

    def _beta(self, progress: float) -> float:
        c = self.ksp_cfg
        return _linear(progress, c['beta_anneal_start'], c['beta_anneal_end'], c['beta_start'], c['beta_end'])

    def _ramp_bias(self, progress: float) -> float:
        c = self.ksp_cfg
        return _linear(progress, 0.0, c['bias_ramp_end'], c['bias_start'], 0.0)

    # --------------------------------------------------------------- capture
    def _start_capture(self) -> None:
        for blk in self._capture_blocks.values():
            blk._ksp_buffer = []
            blk._ksp_capture = True

    def _stop_capture(self) -> Dict[str, List[torch.Tensor]]:
        out = {}
        for key, blk in self._capture_blocks.items():
            blk._ksp_capture = False
            out[key] = blk._ksp_buffer
            blk._ksp_buffer = []
        return out

    def _detail_from_capture(self, captured: Dict[str, List[torch.Tensor]], B: int, T: int, last_only: bool) -> torch.Tensor:
        """Penultimate patch tokens (B*T, P+prefix, D) per camera -> DetailPool -> (B, T', R, D)."""
        cams = []
        for c, key in enumerate(self.rgb_keys):
            if len(captured[key]) != 1:
                raise RuntimeError(f'expected exactly one ViT pass for {key}, got {len(captured[key])}')
            x = captured[key][0]
            x = x[:, self.num_prefix[key]:]                       # drop CLS/prefix
            x = x.reshape(B, T, x.shape[-2], x.shape[-1])
            if last_only:
                x = x[:, -1:]
            x = self.ln_pen[key](x) + self.cam_embed[c]
            cams.append(x)
        x = torch.cat(cams, dim=-2)                               # (B, T', P*cams, D)
        Bt, Tt, P, D = x.shape
        pooled = self.detail_pool(x.reshape(Bt * Tt, P, D))       # (B*T', R, D)
        return pooled.reshape(Bt, Tt, self.R, D)

    # --------------------------------------------------------------- compile
    def _encode_prompt(self, prompt: dict):
        tok = self.obs_encoder
        enc = tok.prompt_obs_encoder
        self._start_capture()
        try:
            obs_tokens, _ = enc(prompt['obs'], rgb_keys=tok.prompt_rgb_keys, low_dim_keys=tok.prompt_low_dim_keys,
                                is_prompt=True)                   # (Bp, n, M, D)
        finally:
            captured = self._stop_capture()
        Bp, n, M, D = obs_tokens.shape
        actions = prompt['action'].reshape(Bp, n, -1)
        act = tok.action_proj(actions).unsqueeze(2)
        tokens = torch.cat([obs_tokens, act], dim=2)              # (Bp, n, M+1, D)
        p = self.ksp_cfg['pose_dropout_p']
        if self.training and self.pose_idx and p > 0:
            drop = (torch.rand(Bp, 1, 1, 1, device=tokens.device) < p)
            replaced = tokens.clone()
            replaced[:, :, self.pose_idx] = self.pose_missing[:len(self.pose_idx)].to(tokens.dtype)
            tokens = torch.where(drop, replaced, tokens)
        flat = tokens.reshape(Bp * n, M + 1, D)
        if tok.pool_modality_pos_embed is not None:
            flat = flat + tok.pool_modality_pos_embed
        base = tok.prompt_attention_pool(flat).reshape(Bp, n, D)
        meta = prompt.get('metadata', {})
        if 'mask' in meta and meta['mask'] is not None:
            pad = meta['mask'].to(torch.bool).reshape(Bp, n)
        else:
            pad = torch.zeros(Bp, n, dtype=torch.bool, device=base.device)
        detail = None
        if self.use_memory_detail:
            detail = self._detail_from_capture(captured, Bp, n, last_only=False)   # (Bp, n, R, D)
        gripper = prompt['obs'].get(self.ksp_cfg['gripper_key']) if isinstance(prompt.get('obs'), dict) else None
        return base, pad, detail, gripper, actions

    def _raw_chunk_actions(self, actions: torch.Tensor) -> np.ndarray:
        """Normalized prompt actions (Bp, n, chunk*A) -> raw numpy (Bp, n, chunk, A) via the policy's
        action normalizer (attached by KeyStateDiffusionUnetPolicy; not a registered submodule)."""
        norm = self.__dict__.get('_ksp_action_normalizer')
        if norm is None:
            raise RuntimeError('arclength/changepoint controls need the action normalizer '
                               '(use KeyStateDiffusionUnetPolicy)')
        Bp, n, flat = actions.shape
        A = 10
        raw = norm.unnormalize(actions.reshape(Bp, n, flat // A, A).float())
        return raw.detach().cpu().numpy()

    @torch.no_grad()
    def _fixed_keep(self, pad: torch.Tensor, gripper: Optional[torch.Tensor],
                    actions: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Token-matched heuristic selections used as controls (no learned gate)."""
        cfg = self.ksp_cfg
        method = cfg['fixed_keep_method']
        Bp, n = pad.shape
        keep = torch.zeros(Bp, n, dtype=torch.bool, device=pad.device)
        raw = self._raw_chunk_actions(actions) if method in ('arclength', 'changepoint') else None
        for b in range(Bp):
            valid_idx = (~pad[b]).nonzero(as_tuple=False).squeeze(-1)
            nv = int(valid_idx.numel())
            if nv == 0:
                continue
            k = max(1, min(nv, int(round(float(cfg['fixed_keep_fraction']) * nv))))
            if method == 'uniform':
                pos = torch.linspace(0, nv - 1, k, device=pad.device).round().long()
            elif method == 'random':
                if self.training:
                    pos = torch.randperm(nv, device=pad.device)[:k]
                else:
                    gen = torch.Generator(device='cpu').manual_seed(1000003 * nv + k)
                    pos = torch.randperm(nv, generator=gen)[:k].to(pad.device)
            elif method == 'gripper':
                if gripper is None:
                    raise ValueError('gripper heuristic needs prompt obs ' + cfg['gripper_key'])
                g = gripper[b, valid_idx].float().reshape(nv, -1)
                change = torch.zeros(nv, device=pad.device)
                if nv > 1:
                    change[1:] = (g[1:] - g[:-1]).abs().sum(-1)
                score = (change > float(cfg['gripper_event_threshold'])).float() * (1.0 + change)
                dil = score.clone()          # dilate events by +-1 chunk
                dil[1:] = torch.maximum(dil[1:], score[:-1])
                dil[:-1] = torch.maximum(dil[:-1], score[1:])
                dil[0] = dil[-1] = float('inf')      # always keep first/last frame
                order = torch.argsort(dil, descending=True, stable=True)
                pos = order[:k]
            elif method in ('arclength', 'changepoint'):
                from ksp.heuristics import heuristic_keep
                vi = valid_idx.detach().cpu().numpy()
                pos = torch.as_tensor(heuristic_keep(method, raw[b, vi], k), device=pad.device)
            else:
                raise ValueError(f'unknown fixed_keep_method {method}')
            keep[b, valid_idx[pos]] = True
        return keep

    def _ordinal_pe(self, rank: torch.Tensor) -> torch.Tensor:
        r = rank.clamp(0.0, float(self.max_chunks))
        lo = r.floor().long().clamp(0, self.max_chunks)
        hi = (lo + 1).clamp(max=self.max_chunks)
        f = (r - lo.to(r.dtype)).unsqueeze(-1)
        table = self.ordinal_table
        return table[lo] * (1.0 - f) + table[hi] * f

    def _compile(self, prompt: dict) -> dict:
        cfg = self.ksp_cfg
        base, pad, detail, gripper, prompt_actions = self._encode_prompt(prompt)
        Bp, n, D = base.shape
        gated = bool(cfg['use_gate'] or cfg['fixed_keep_method'])
        limit = self.max_chunks if not gated else 4 * self.max_chunks   # gated: ranks stay <= K
        if n > limit:
            raise ValueError(f'prompt has {n} chunks > max {limit}')
        progress = self._progress()
        beta = self._beta(progress)
        gamma, zeta, eps = cfg['gamma'], cfg['zeta'], cfg['eps']
        valid = ~pad

        log_alpha = self.scorer(base, pad).float()                                  # (Bp, n)
        pi = expected_l0(log_alpha, beta, gamma, zeta) * valid
        z_det = hard_concrete(log_alpha, beta, gamma, zeta, stochastic=False)
        keep = (z_det > 0.5) & valid
        fixed = cfg['fixed_keep_method'] is not None
        if fixed:
            keep = self._fixed_keep(pad, gripper, prompt_actions)
        elif not cfg['use_gate']:
            keep = valid.clone()
        if self.keep_override is not None and not self.training:
            override = torch.as_tensor(np.asarray(self.keep_override, dtype=bool), device=base.device)
            if override.numel() != n:
                raise ValueError(f'keep_override has {override.numel()} entries, prompt has {n} chunks')
            keep = override.reshape(1, n).expand(Bp, n) & valid

        hard_phase = self.training and progress >= cfg['hard_phase_start']
        if fixed or not cfg['use_gate']:
            z = keep.float()
            rank_z = z
        elif self.training and not hard_phase:
            z = hard_concrete(log_alpha, beta, gamma, zeta, stochastic=True) * valid
            rank_z = z
        elif self.training:  # hard phase: deterministic forward, smooth straight-through backward
            z = keep.float()
            rank_z = z
        else:
            z = keep.float()
            rank_z = z

        ranks = torch.cumsum(rank_z, dim=1)                                          # (Bp, n)
        if cfg['ordinal_pe']:
            pe = self._ordinal_pe(ranks).to(base.dtype)                              # (Bp, n, D)
        else:
            pe = self.prompt_pos_emb[:, :n].expand(Bp, n, D)
        logz = torch.log(torch.clamp(z, min=eps))                                    # (Bp, n)
        if hard_phase and cfg['use_gate'] and not fixed:
            # every valid chunk (kept or dropped) receives dL/dbias * sigmoid(-log alpha), so
            # dropped chunks can re-open (no one-way ratchet in the final 30%)
            surrogate = F.logsigmoid(log_alpha)
            logz = logz.detach() + (surrogate - surrogate.detach())

        parts = [(base + pe + self.type_base).unsqueeze(2)]
        bias_parts = [logz.unsqueeze(2)]
        kinds = [0]
        if self.use_memory_detail:
            det = detail + pe.unsqueeze(2) + self.type_detail + self.slot_embed
            parts.append(det)
            det_bias = logz + self._ramp_bias(progress) + self.b_det
            bias_parts.append(det_bias.unsqueeze(2).expand(Bp, n, self.R))
            kinds += list(range(1, self.R + 1))
        group = len(kinds)
        memory = torch.cat(parts, dim=2).reshape(Bp, n * group, D)
        bias = torch.cat(bias_parts, dim=2).reshape(Bp, n * group).float()
        pad_cols = pad.unsqueeze(2).expand(Bp, n, group).reshape(Bp, n * group)
        bias = bias.masked_fill(pad_cols, -1e4)
        chunk_index = torch.arange(n, device=base.device).repeat_interleave(group)
        kind_index = torch.tensor(kinds, device=base.device).repeat(n)

        if not self.training:
            keep_cols = keep.unsqueeze(2).expand(Bp, n, group).reshape(Bp, n * group)
            if Bp == 1:
                idx = keep_cols[0].nonzero(as_tuple=False).squeeze(-1)
                memory, bias = memory[:, idx], bias[:, idx]
                chunk_index, kind_index = chunk_index[idx], kind_index[idx]
            else:
                bias = bias.masked_fill(~keep_cols, -1e4)

        # keep every new parameter in the autograd graph (DDP without find_unused_parameters)
        touch = self.pose_missing.sum() * 0.0
        if cfg['ordinal_pe']:
            touch = touch + self.prompt_pos_emb.sum() * 0.0
        else:
            touch = touch + self.ordinal_table.sum() * 0.0
        if self.R > 0 and not self.use_memory_detail:
            touch = touch + (self.type_detail.sum() + self.b_det) * 0.0
        if self.R > 0 and not self.use_query_detail:
            touch = touch + (self.type_qdetail.sum() + self.b_q) * 0.0
        memory = memory + touch

        stats = dict(progress=progress, beta=beta, ramp_bias=self._ramp_bias(progress),
                     n_chunks=int(valid.sum().item()), kept=int(keep.sum().item()),
                     expected_keys=float(pi.sum().item()), hard_phase=bool(hard_phase),
                     log_alpha_mean=float(log_alpha[valid].mean().item()) if valid.any() else 0.0)
        if fixed or not cfg['use_gate']:
            gate_penalty = pi.sum() * 0.0             # scorer kept in graph, no pricing
        elif cfg['gate_pricing'] == 'ratio':
            gate_penalty = (pi.sum(dim=1) / valid.sum(dim=1).clamp_min(1)).mean()
        elif cfg['gate_pricing'] == 'per_key':
            gate_penalty = pi.sum(dim=1).mean()
        else:
            raise ValueError(f"unknown gate_pricing {cfg['gate_pricing']}")
        return dict(memory=memory, bias=bias, chunk_index=chunk_index, kind_index=kind_index,
                    gate_penalty=gate_penalty, keep=keep, log_alpha=log_alpha, stats=stats,
                    ranks=ranks.detach().float(), n_chunks=n)

    # --------------------------------------------------------------- forward
    def forward(self, obs_dict: Dict[str, torch.Tensor], need_weights: bool = False,
                average_attn_weights: bool = False, *args, **kwargs):
        prompt_present = 'prompt' in obs_dict
        receding_present = any(key in obs_dict for key in self.current_obs_keys)
        if self.is_prompted and prompt_present:
            raise AssertionError('prompt should not be provided after `prompt` is called; call `reset` first')
        if prompt_present:
            compiled = self._compile(obs_dict['prompt'])
            if not receding_present:
                return compiled
        else:
            if not self.is_prompted or self._compiled_cache is None:
                raise AssertionError('call prompt() before predicting without a prompt')
            compiled = self._compiled_cache

        receding_obs = {k: v for k, v in obs_dict.items() if k != 'prompt'}
        self._start_capture()
        try:
            prompt_receding_tokens, receding_tokens = self.obs_encoder(receding_obs)
        finally:
            captured = self._stop_capture()
        B = receding_tokens.shape[0]
        n_bpp = prompt_receding_tokens.shape[1]

        memory, bias = compiled['memory'], compiled['bias']
        Bp = memory.shape[0]
        sinks = self.attention_sink_tokens.expand(Bp, self.num_attention_sink_tokens, -1).to(memory.dtype)
        memory = torch.cat([sinks, memory], dim=1)
        bias = torch.cat([torch.zeros(Bp, self.num_attention_sink_tokens, device=bias.device, dtype=bias.dtype), bias], dim=1)
        if Bp == 1 and B != 1:
            memory = memory.expand(B, -1, -1)
            bias = bias.expand(B, -1)

        tgt = prompt_receding_tokens + self.prompt_current_obs_pos_emb
        tgt_mask = None
        if self.use_query_detail:
            T_obs = prompt_receding_tokens.shape[1] // max(self.obs_encoder.num_modalities_prompt_current_obs, 1)
            qd = self._detail_from_capture(captured, B, T_obs, last_only=True)[:, 0]   # (B, R, D)
            qd = qd + self.type_qdetail + self.slot_embed
            tgt = torch.cat([tgt, qd.to(tgt.dtype)], dim=1)
            L = n_bpp + self.R
            tgt_mask = torch.zeros(L, L, device=tgt.device, dtype=torch.float32)
            q_bias = self._ramp_bias(self._progress()) + self.b_q
            tgt_mask = tgt_mask.index_put((torch.arange(n_bpp, device=tgt.device).unsqueeze(1),
                                           torch.arange(n_bpp, L, device=tgt.device).unsqueeze(0)),
                                          q_bias.float().expand(n_bpp, self.R))

        encoded, attn, belief_meta = self._read(tgt, memory, tgt_mask, bias, compiled, B, Bp, n_bpp,
                                                 cached=not prompt_present, need_weights=need_weights,
                                                 average_attn_weights=average_attn_weights)
        encoded = encoded[:, :n_bpp]
        out = torch.cat([receding_tokens, encoded], dim=1)
        if self.flatten_output:
            out = out.reshape(out.shape[0], -1)

        metadata = {}
        if not self.flatten_output:
            metadata['token_mask'] = None
        if self.training:
            metadata['ksp_gate_penalty'] = compiled['gate_penalty']
            metadata['ksp_stats'] = compiled['stats']
        if need_weights:
            attn = attn[..., self.num_attention_sink_tokens:]
            # (layers, B, heads, Lq, Lmem) or, if averaged over heads, (layers, B, Lq, Lmem)
            attn = attn[..., :n_bpp, :]
            metadata['prompt_with_obs_transfomer_attention_weights'] = attn
            metadata['ksp_memory_chunk_index'] = compiled['chunk_index']
            metadata['ksp_memory_kind_index'] = compiled['kind_index']
            metadata['ksp_readout_q'] = self.readout(attn, compiled['chunk_index'])
        metadata.update(belief_meta)
        return out, metadata

    # ---------------------------------------------------------------- reader
    def _decode(self, tgt, memory, tgt_mask, biases, need_weights: bool, average_attn_weights: bool):
        """BPP's TransformerDecoderWithAttn loop with one float memory bias PER LAYER (identical
        ops to the native forward; equal biases => identical output)."""
        dec = self.prompt_with_obs_decoder
        seq_len = _get_seq_len(tgt, dec.layers[0].self_attn.batch_first)
        tgt_is_causal = _detect_is_causal_mask(tgt_mask, None, seq_len)
        output, weights = tgt, []
        for mod, b in zip(dec.layers, biases):
            ret = mod(output, memory, tgt_mask=tgt_mask, memory_mask=None, tgt_key_padding_mask=None,
                      memory_key_padding_mask=b, tgt_is_causal=tgt_is_causal, memory_is_causal=False,
                      need_weights=need_weights, average_attn_weights=average_attn_weights)
            if need_weights:
                output, w = ret
                weights.append(w)
            else:
                output = ret
        if dec.norm is not None:
            output = dec.norm(output)
        return output, (torch.stack(weights, dim=0) if need_weights else None)

    def _belief_sigma(self, progress: float) -> float:
        c = self.ksp_cfg
        lo, hi = c['belief_sigma_ramp']
        return _linear(progress, float(lo), float(hi), float(c['belief_sigma_start']), float(c['belief_sigma']))

    def _kernel(self, r: torch.Tensor, rho: torch.Tensor, sigma: float) -> torch.Tensor:
        lg = -(r - rho.unsqueeze(1)) ** 2 / (2.0 * float(sigma) ** 2)
        return lg.clamp(-float(self.ksp_cfg['belief_clip']), 0.0)

    def _train_belief_kernel(self, compiled: dict, B: int) -> Optional[torch.Tensor]:
        """Synthetic training belief (from the batch) -> (B, L_mem) kernel bias clamp(log g, -clip, 0)
        on prompt columns. None when no belief was supplied (validation / eval-mode loss)."""
        belief = self.__dict__.get('_ksp_belief_batch')
        if belief is None:
            if self.training and self.ksp_cfg['use_belief']:
                raise RuntimeError('use_belief training batch without ksp_belief (belief data disabled, or a '
                                   'spawned DataLoader worker lost KSPCrossEpisodeBatchedByTaskDataset.belief_config)')
            return None
        cfg = self.ksp_cfg
        r = compiled['ranks']                                     # (Bp, n), detached
        n = r.shape[1]
        if r.shape[0] == 1 and B != 1:
            r = r.expand(B, n)
        if r.shape[0] != B:
            raise ValueError(f'belief batch {B} vs prompt batch {r.shape[0]}')
        c = belief['chunk'].to(r.device).long().reshape(B).clamp(0, n - 1)
        mode = belief['mode'].to(r.device).long().reshape(B)
        shift = belief['shift'].to(r.device).float().reshape(B)
        rho = r.gather(1, c.unsqueeze(1)).squeeze(1) + float(cfg['belief_center_offset'])
        rho = rho + torch.where(mode == 2, -shift, torch.where(mode == 3, shift, torch.zeros_like(shift)))
        lg = self._kernel(r, rho, self._belief_sigma(self._progress()))
        lg = torch.where((mode == 1).unsqueeze(1), torch.zeros_like(lg), lg)
        return lg[:, compiled['chunk_index']]

    def _filter_belief_kernel(self, attn0: torch.Tensor, compiled: dict, B: int, Bp: int, n_bpp: int):
        """Inference: prior-free attention -> q0 over kept keys -> forward filter -> (B, L_mem) bias."""
        from ksp.model.key_belief import KeyBeliefFilter
        cfg = self.ksp_cfg
        a = attn0[-1][..., self.num_attention_sink_tokens:]       # (B, heads, Lq, L) or (B, Lq, L)
        if a.dim() == 4:
            a = a.mean(dim=1)
        a = a[:, :n_bpp].mean(dim=1).float()                      # (B, L)
        n = int(compiled['n_chunks'])
        cidx = compiled['chunk_index']
        mass = torch.zeros(B, n, device=a.device)
        mass.index_add_(1, cidx, a)
        mass = mass.cpu().numpy()
        keep = compiled['keep'].detach().cpu().numpy().astype(bool)          # (Bp, n)
        params = dict(cfg['belief_filter'] or {})
        if cfg['belief_eval_mode'] == 'history':
            params['kappa'] = 0.0
        kb_chunks = np.zeros((B, n), dtype=np.float32)
        q0_all, b_all = [], []
        for row in range(B):
            kept = np.nonzero(keep[row if Bp == B else 0])[0]
            K = len(kept)
            filt = self.belief_filters.get(row)
            if filt is None or filt.K != K:
                filt = KeyBeliefFilter(K, params)
                filt.reset(1)
                self.belief_filters[row] = filt
            q0 = mass[row, kept][None]
            b = filt.step(q0)
            if cfg['belief_inject'] == 'kernel':
                # same kernel family as training: centre = filter mean over integer key ranks 1..K
                ranks = np.arange(1, K + 1, dtype=np.float64)
                rho_hat = float((b[0] * ranks).sum())
                kb = -(ranks - rho_hat) ** 2 / (2.0 * float(cfg['belief_sigma']) ** 2)
                kb_chunks[row, kept] = np.clip(kb, -float(cfg['belief_clip']), 0.0)
            elif cfg['belief_inject'] == 'logratio':
                kb_chunks[row, kept] = filt.bias()[0]
            else:
                raise ValueError(f"unknown belief_inject {cfg['belief_inject']}")
            q0_all.append(q0[0] / max(q0[0].sum(), 1e-12))
            b_all.append(b[0])
        kb = torch.as_tensor(kb_chunks, device=attn0.device)[:, cidx]
        self.belief_trace = dict(q0=q0_all, b=b_all, steps=self.belief_filters[0].steps if self.belief_filters else 0)
        return kb, dict(ksp_belief_q0=q0_all, ksp_belief_b=b_all)

    def _read(self, tgt, memory, tgt_mask, bias, compiled, B, Bp, n_bpp, *, cached: bool,
              need_weights: bool, average_attn_weights: bool):
        cfg = self.ksp_cfg
        L = self.n_decoder_layers
        diag = {}
        if self.training and self.__dict__.get('_ksp_diag') and self.__dict__.get('_ksp_belief_batch') is not None:
            diag = self._offset_diag(tgt, memory, tgt_mask, bias, compiled, B, n_bpp)
        if not cfg['use_belief']:
            ret = self.prompt_with_obs_decoder(tgt=tgt, memory=memory, tgt_mask=tgt_mask,
                                               memory_key_padding_mask=bias, need_weights=need_weights,
                                               average_attn_weights=average_attn_weights)
            encoded, attn = ret if need_weights else (ret, None)
            return encoded, attn, diag
        S = self.num_attention_sink_tokens
        kb, meta = None, {}
        if self.training or not cached:
            kb = self._train_belief_kernel(compiled, B) if self.training else None
        elif cfg['belief_eval_mode'] != 'off':
            _, attn0 = self._decode(tgt, memory, tgt_mask, [bias] * L, True, False)   # prior-free pass
            kb, meta = self._filter_belief_kernel(attn0, compiled, B, Bp, n_bpp)
        w = self.belief_w.clamp(max=float(cfg['belief_w_max'])).to(bias.dtype)
        if kb is None:
            biases = [bias + w[l] * 0.0 for l in range(L)]        # w stays in the graph (DDP)
        else:
            kb = torch.cat([torch.zeros(B, S, device=kb.device, dtype=kb.dtype), kb.to(bias.device)], dim=1)
            kb = kb.to(bias.dtype)
            biases = [bias + w[l] * kb for l in range(L)]
        encoded, attn = self._decode(tgt, memory, tgt_mask, biases, need_weights, average_attn_weights)
        meta.update(diag)
        return encoded, attn, meta

    @torch.no_grad()
    def _offset_diag(self, tgt, memory, tgt_mask, bias, compiled, B, n_bpp) -> dict:
        """W2 diagnostic (v5 review S3): teacher-forced prior-free q0 argmax rank minus the aligned
        clean belief rank r[c*] per query (histogram over offsets -5..5, clipped), logged on log steps."""
        belief = self.__dict__['_ksp_belief_batch']
        _, attn = self._decode(tgt.detach(), memory.detach(), tgt_mask, [bias.detach()] * self.n_decoder_layers,
                               True, False)
        a = attn[-1][..., self.num_attention_sink_tokens:]
        if a.dim() == 4:
            a = a.mean(dim=1)
        a = a[:, :n_bpp].mean(dim=1).float()
        n = int(compiled['n_chunks'])
        mass = torch.zeros(B, n, device=a.device)
        mass.index_add_(1, compiled['chunk_index'], a)
        r = compiled['ranks']
        if r.shape[0] == 1 and B != 1:
            r = r.expand(B, n)
        c = belief['chunk'].to(r.device).long().reshape(B).clamp(0, n - 1)
        top = mass.argmax(dim=1)
        off = (r.gather(1, top.unsqueeze(1)) - r.gather(1, c.unsqueeze(1))).squeeze(1)
        hist = torch.bincount((off.round().clamp(-5, 5) + 5).long(), minlength=11)
        return dict(ksp_belief_diag=dict(offset_hist=hist.cpu().tolist(), offset_mean=float(off.mean()),
                                         offset_median=float(off.median())))

    @torch.no_grad()
    def readout(self, attn: torch.Tensor, chunk_index: torch.Tensor) -> torch.Tensor:
        """K-way progress readout q_t (analysis only): last layer, mean over heads and the
        10 BPP query rows, mass summed per kept key (base + detail columns), renormalized."""
        a = attn[-1]                    # last layer: (B, heads, Lq, L) or (B, Lq, L)
        if a.dim() == 4:
            a = a.mean(dim=1)          # heads
        a = a.mean(dim=1).float()       # query rows -> (B, Lmem)
        uniq, inverse = torch.unique(chunk_index, return_inverse=True)
        q = torch.zeros(a.shape[0], len(uniq), device=a.device)
        q.index_add_(1, inverse, a)
        return q / q.sum(dim=1, keepdim=True).clamp_min(1e-12)

    # --------------------------------------------------------- BPP interface
    def prompt(self, prompt_dict: dict):
        compiled = self._compile(prompt_dict)
        self._compiled_cache = compiled
        self.belief_filters = {}
        self.belief_trace = None
        keep = compiled['keep'][0].detach().cpu().numpy().astype(bool)
        self.compiled_info = dict(keep=keep, log_alpha=compiled['log_alpha'][0].detach().cpu().numpy().astype(np.float32),
                                  n_chunks=int(keep.shape[0]), kept_indices=np.nonzero(keep)[0].astype(np.int64),
                                  stats=compiled['stats'])
        self.is_prompted = True

    def set_keep_override(self, mask: Optional[np.ndarray]) -> None:
        self.keep_override = None if mask is None else np.asarray(mask, dtype=bool)

    def reset(self) -> None:
        super().reset()
        self._compiled_cache = None
        self.compiled_info = None
        self.belief_filters = {}
        self.belief_trace = None

    def set_belief_filter(self, mode: Optional[str] = None, **params) -> None:
        """Inference-time belief settings: mode in {'filter', 'off', 'history'}; params override
        DEFAULT_FILTER (p_stay, p_1, p_2, eps, kappa, q_floor, clip). Resets running filters."""
        if mode is not None:
            if mode not in ('filter', 'off', 'history'):
                raise ValueError(f'unknown belief mode {mode}')
            self.ksp_cfg['belief_eval_mode'] = mode
        if params:
            merged = dict(self.ksp_cfg['belief_filter'] or {})
            merged.update(params)
            self.ksp_cfg['belief_filter'] = merged
        self.belief_filters = {}

    def get_optim_groups(self, lr: float, weight_decay: float) -> List[Dict]:
        groups = super().get_optim_groups(lr=lr, weight_decay=weight_decay)
        cfg = self.ksp_cfg
        named = dict(self.named_parameters())
        table = [named['ordinal_table']]
        new_decay, new_no_decay = [], []
        for name in self.ksp_parameter_names():
            if name == 'ordinal_table':
                continue
            param = named[name]
            (new_decay if (param.dim() >= 2 and not name.endswith(('embed', 'table', 'missing'))
                           and not name.startswith(('type_', 'slot_', 'cam_')))
             else new_no_decay).append(param)
        groups.append({'params': table, 'weight_decay': 0.0, 'lr': lr * cfg['table_lr_scale']})
        if new_decay:
            groups.append({'params': new_decay, 'weight_decay': weight_decay, 'lr': lr * cfg['new_lr_scale']})
        if new_no_decay:
            groups.append({'params': new_no_decay, 'weight_decay': 0.0, 'lr': lr * cfg['new_lr_scale']})
        return groups
