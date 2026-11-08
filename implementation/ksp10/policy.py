"""KSP v10 (WIBM) encoder + policy on top of the frozen v9 code (server only: torch, timm, behavior_prompting).

KSP10ObsEncoder(ksp9.policy.KSP9ObsEncoder)
    Inherited unchanged (v9 §15.6-§15.16): the world branch (own frozen ViT copy, fixed projection, robot-invisible
    images, deterministic transform), the frozen Stage 0 HSMM events(), the parameter-free geometric localiser with
    the online phase (plateau_localize / online_static / _eval_static), the eval p_t controls (oracle / noise).
    compile_prompt (A, spec §4): the content tokens of every chunk (BPP's ViTs / projections) -> state token s_i (new
        attention pool, no action) and motion token m_i (Mlp on [actions ; dq]); event tokens e_k from the frozen pooled
        world features; type embeddings; u_i ordinal PE; n_dup -> logit bias; optional prompt self-encoder; the entry
        builder (4 sinks + n + K - 1, padded). mem_split: pooled = BPP's single attention-pooled token (key = value).
        Compiled ONCE per rollout in prompt() and cached.
    read (B, spec §5): 10 BPP query tokens + c_t = world_mlp(w_t) + psi_t = coord_mlp([Fourier_p(p_t); static_t; frac_t])
        + query_pos_emb (BPP's 10 slots + 2 new) -> KSP10Decoder (task-coordinate RoPE, paired cross-attention) ->
        concat(10 receding, 12 encoded) -> flatten (22 x 768). The v9 bias path is kept behind bias: on.
    coord_scheme (v10.1, spec §15): 'world' p = k + rho, frac_t = rho_t (v10 unchanged); 'ego_world' adds the ego layer:
        inside each plateau the arc-length fraction eta of the FROZEN wrist features (ksp9_world_vit copy, the wrist
        key's eval transform, no masks, always online) -> plateau p = 2k + eta, transit p = 2k + 1 + rho, events at
        2k - 0.5; the live row's eta_t = nearest point of its wrist feature on plateau k*'s wrist polyline (still rows);
        frac_t = eta_t (still) or rho_t (changing). No parameters, no clock, no proprioception, no history.
    ksp10_bpp_regression (every switch off, BPP's slots): pooled key = value + prompt_pos_emb, sinks, no RoPE, no bias,
        10 query tokens + prompt_current_obs_pos_emb, and the decoder takes nn.MultiheadAttention's exact path ->
        the BPP R1 computation (same ops, same RNG draws).
KSP10Policy(ksp9.policy.KSP9Policy)
    compute_loss = L_diff only (BPP's epsilon MSE, KSP9Policy.diffusion_loss); logging / profiler from KSP9Policy;
    the prompt's own un-normalised actions are handed to the encoder (u_i / n_dup) in the prompt metadata.
Spec: docs/collaboration/design/v10_spec.md. Ambiguities resolved by Opus are marked FABLE-REVIEW.
"""

from __future__ import annotations

import contextlib
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers.mlp import Mlp

from behavior_prompting.train_network.model.prompt.prompt_obs_encoder import PairPromptObsEncoder
from behavior_prompting.train_network.utils.model_util import get_optim_groups as bpp_optim_groups
from behavior_prompting.train_network.utils.prompt_util import normalize_obs_with_optional_prompt

from ksp9 import config as C9
from ksp9 import locate as L
from ksp9.policy import (MASK_META, WORLD_META, CachedWorld, KSP9ObsEncoder, KSP9Policy, cat_world,
                         strip_ksp9)

from . import config as C
from . import layout as LY
from .attention import KSP10Decoder, PairedCrossAttention, PromptSelfEncoder, TaskCoordRoPE
from .memory import StateMotionTokenizer, build_entries, fourier

KSP10_PREFIX = 'ksp10_'
RAW_ACTION_META = 'ksp10_raw_action'          # the prompt's own un-normalised actions (n, 20, 10) -> u_i / n_dup
NO_DECAY_SUFFIXES = ('type_emb', 'state_pos', 'ksp10_query_pos')


class KSP10ObsEncoder(KSP9ObsEncoder):
    """Drop-in replacement of BPP's PairPromptObsEncoder (same constructor + a `ksp10` dict)."""

    def __init__(self, shape_meta: dict, obs_encoder, ksp10: Optional[dict] = None, **kwargs):
        cfg = C.resolve(ksp10)
        super().__init__(shape_meta=shape_meta, obs_encoder=obs_encoder, ksp9=C.ksp9_view(cfg), **kwargs)
        self.ksp10_cfg = cfg
        self.degenerate = False                    # always the ksp10 path (the regression config reduces to BPP)
        self.world_branch = C.world_branch_needed(cfg)
        if self.world_branch != bool(self.use_events):
            raise RuntimeError('ksp10 / ksp9 world-branch flags disagree')
        # v10.1 (spec §15.1): wrist-view within-plateau coordinate; a frozen measurement on top of the world layer
        self.ego = cfg['coord_scheme'] == 'ego_world'
        self.ego_key = cfg['ego_key']
        if self.ego:
            if not self.world_branch:
                raise ValueError('coord_scheme ego_world needs the world branch')
            if self.ego_key not in self.rgb_keys:
                raise ValueError(f'ego_key {self.ego_key!r} is not a prompt camera {self.rgb_keys}')
            if self.ego_key == self.world_key:
                raise ValueError('ego_key must be the wrist camera, not the world camera')
            if not self.world_vit_frozen_copy:
                raise ValueError('coord_scheme ego_world needs the frozen world ViT copy (world_vit: frozen_copy)')
            if not self.phase_aware:
                raise ValueError('coord_scheme ego_world needs the phase-aware localiser (localizer_phase != off)')
        if not self.flatten_output:
            raise ValueError('KSP10 needs flatten_output=True (U-Net global cond)')
        tok = self.obs_encoder
        D = self.n_emb_ksp9
        layer0 = self.prompt_with_obs_decoder.layers[0]
        H = int(layer0.self_attn.num_heads)
        if D % H:
            raise ValueError(f'n_emb {D} not divisible by {H} heads')
        self.head_dim = D // H
        self.p_drop = float(layer0.dropout.p)
        self.n_modalities = len(self.rgb_keys) + len(self.low_keys)
        if self.n_modalities != int(tok.num_input_modalities_prompt_obs):
            raise ValueError('prompt modality count differs from the BPP tokenizer')
        self.proprio_dim = int(sum(int(np.prod(shape_meta['obs'][k]['shape'])) for k in self.low_keys))
        self.chunk_n = int(shape_meta['prompt_chunk_n_actions'])
        self.action_dim = int(shape_meta['action']['shape'][0])
        self.d_world = int(self.ksp9_world.dv) if self.world_branch else D      # pooled 768-d part of the world head
        paired, events, u_pe = cfg['mem_split'] == 'paired', cfg['events'] == 'on', cfg['u_pe'] == 'on'
        self.ksp10_tok = None
        if paired or events or u_pe:
            pool_heads = int(getattr(tok.prompt_attention_pool, 'num_heads', H))
            self.ksp10_tok = StateMotionTokenizer(
                D, self.n_modalities, self.chunk_n * self.action_dim, self.proprio_dim, self.d_world, paired=paired,
                events=events, u_pe=u_pe, type_emb=C.type_embeddings_needed(cfg),
                modality_pos=tok.pool_modality_pos_embed is not None, n_heads=pool_heads,
                u_freqs=LY.fourier_freqs(int(cfg['u_freqs']), float(cfg['u_freq_min']), float(cfg['u_freq_max'])))
        rope = (TaskCoordRoPE(self.head_dim, int(cfg['d_rope']), float(cfg['rope_period_min']),
                              float(cfg['rope_period_max'])) if cfg['rope'] == 'task' else None)
        # B: same widths and the SAME initial weights as BPP's decoder; state-dict names unchanged
        self.prompt_with_obs_decoder = KSP10Decoder.from_bpp(self.prompt_with_obs_decoder, rope=rope)
        if cfg['query_world_token'] == 'on':
            self.ksp10_world_mlp = Mlp(in_features=self.d_world, hidden_features=D, out_features=D, act_layer=nn.GELU)
        if cfg['query_coord_token'] == 'on':
            self.coord_freqs = LY.coord_freqs(int(cfg['coord_freqs']), float(cfg['coord_period_min']),
                                              float(cfg['coord_period_max']))
            self.ksp10_coord_mlp = Mlp(in_features=2 * len(self.coord_freqs) + 2, hidden_features=D, out_features=D,
                                       act_layer=nn.GELU)
        self.n_extra_query = C.n_extra_query_tokens(cfg)
        if self.n_extra_query:
            # spec §5.1 query_pos_emb (12 x D) = BPP's prompt_current_obs_pos_emb (10) + these 2 new slots  # FABLE-REVIEW
            self.ksp10_query_pos = nn.Parameter(torch.zeros(1, self.n_extra_query, D))
            nn.init.normal_(self.ksp10_query_pos, mean=0.0, std=0.02)
        self.ksp10_prompt_self = None
        if int(cfg['prompt_self_layers']) > 0:
            rope_s = (TaskCoordRoPE(self.head_dim, int(cfg['d_rope']), float(cfg['rope_period_min']),
                                    float(cfg['rope_period_max'])) if cfg['rope'] == 'task' else None)
            self.ksp10_prompt_self = PromptSelfEncoder(int(cfg['prompt_self_layers']), D, H, 4 * D, self.p_drop,
                                                       rope_s)
        self.prompt_raw_action = None              # eval fallback when the prompt metadata has no raw actions
        # v10 is Stage 1 only: HSMM, comparator and world ViT copy frozen from construction (the Stage 0 -> 1 warm
        # start calls set_stage(1) again after turning the trainable parameters on)
        self.set_stage(1)

    # ------------------------------------------------------------------------------------------- helpers
    def ksp10_parameter_names(self):
        return sorted(n for n, _ in self.named_parameters() if n.startswith(KSP10_PREFIX))

    def _unused_touch(self, ref: torch.Tensor) -> torch.Tensor:
        """0 x (sum of the trainable parameters this configuration never uses), so DDP sees a gradient (zero) for
        every parameter (ksp9 does the same for beta / comparator)."""
        cfg = self.ksp10_cfg
        tok = self.obs_encoder
        mods = []
        if cfg['mem_split'] == 'paired':
            mods += [tok.prompt_attention_pool, tok.action_proj]
        params = [p for m in mods for p in m.parameters()]
        if cfg['mem_split'] == 'paired' and tok.pool_modality_pos_embed is not None:
            params.append(tok.pool_modality_pos_embed)
        if not C.uses_absolute_slots(cfg):
            params.append(self.prompt_pos_emb)
        if self.world_branch and cfg['bias'] != 'on':
            params.append(self.ksp9_beta.theta)
        params = [p for p in params if p.requires_grad]
        if not params:
            return ref.new_zeros(())
        return sum(p.sum() for p in params).to(ref.dtype) * 0.0

    def _raw_actions(self, prompt: dict, n: int) -> Optional[np.ndarray]:
        meta = prompt.get('metadata', {}) or {}
        raw = meta.get(RAW_ACTION_META) if isinstance(meta, dict) else None
        if raw is None:
            raw = self.prompt_raw_action
        if raw is None:
            return None
        a = np.asarray(torch.as_tensor(raw).detach().float().cpu().numpy(), np.float64)
        return a.reshape(n, self.chunk_n, self.action_dim)

    def _chunk_padding(self, prompt: dict, n: int):
        """BPP's prompt padding mask (metadata 'mask', (1, n) bool, True = padded) when the batch carries one."""
        meta = prompt.get('metadata', {}) or {}
        m = meta.get('mask') if isinstance(meta, dict) else None
        if m is None:
            return None
        m = torch.as_tensor(m).reshape(-1)
        if m.numel() != n:
            raise ValueError(f'prompt mask has {m.numel()} entries for {n} chunks')
        return m.bool().cpu().numpy()

    # ------------------------------------------------------------------------------------------- v10.1 ego layer
    def _ego_tokens(self, img: torch.Tensor):
        """Wrist frames (N, 3, H, W) policy-normalised -> (pooled (N, C) f32, patches (N, P, C) f32), both LayerNormed,
        from the FROZEN ViT copy through the wrist key's deterministic eval transform (spec §15.1). No grad."""
        with torch.no_grad():
            x = self._transform(self.ego_key, [img], augment=False)[0]
            out = self._world_vit_forward(x)              # CLIP normalisation + frozen copy, eval, no grad
            if out.dim() != 3:
                raise ValueError('ego_world needs ViT token outputs (N, prefix + P, C)')
            pooled = F.layer_norm(out[:, 0].float(), (out.shape[-1],))
            patches = F.layer_norm(out[:, self.world_prefix:].float(), (out.shape[-1],))
        return pooled, patches

    def _ego_embed(self, patches, pooled, R, weights, metric: Optional[str] = None) -> np.ndarray:
        """Rows in the ego metric (float64 numpy): task_weighted -> concat_p(w_p R^T x_p) (N, P r), computed ON THE
        DEVICE exactly like the torch branch of KSP9ObsEncoder.loc_embed; pooled -> pooled (N, C). `metric` defaults
        to the config's ego_metric (k10_eta_check passes the other one for its second column)."""
        metric = self.ksp10_cfg['ego_metric'] if metric is None else metric
        with torch.no_grad():
            if metric == 'pooled':
                return pooled.detach().float().cpu().double().numpy()
            Rt = torch.as_tensor(R, device=patches.device, dtype=torch.float32)
            wts = torch.as_tensor(weights, device=patches.device, dtype=torch.float32)
            e = torch.einsum('npc,cr->npr', patches.detach().float(), Rt) * wts[None, :, None]
        return e.reshape(e.shape[0], -1).cpu().double().numpy()

    def _ego_lines(self, wrist: torch.Tensor, phase, kk, K: int, metric: Optional[str] = None) -> dict:
        """Prompt side of the ego layer (spec §15.1): wrist frames (n, 3, H, W) of the prompt chunks -> per plateau j
        the wrist polyline (its plateau chunks in time order, in the ego metric with plateau j's own change weights),
        its vertex values eta (arc fraction) and eta (n,) (0 on transit chunks). -> dict(R, lines, eta_lines,
        weights, eta, metric)."""
        metric = self.ksp10_cfg['ego_metric'] if metric is None else metric
        floor = float(self.ksp10_cfg['localizer_weight_floor'])
        pooled_w, patches_w = self._ego_tokens(wrist)                     # (n, C), (n, P, C)
        R = self._loc_R(int(patches_w.shape[-1]))
        n = int(patches_w.shape[0])
        eta = np.zeros(n)
        lines, eta_lines, weights = {}, {}, {}
        for j, idx in enumerate(LY.plateau_chunk_sets(phase, kk, K)):
            if len(idx) == 0:                                              # cannot happen (Viterbi: >= 1 chunk)
                continue
            ti = torch.as_tensor(idx, device=patches_w.device)
            w_j = (L.patch_change_weights(patches_w[ti].detach(), floor) if metric == 'task_weighted' else None)
            E_j = self._ego_embed(patches_w[ti], pooled_w[ti], R, w_j, metric)   # (n_j, d_e) float64
            rel = float(self.ksp10_cfg.get('ego_simplify_rel', 0.0))
            eps = rel * float(np.sqrt(((E_j - E_j.mean(0)) ** 2).sum(-1).mean())) if (rel > 0 and len(E_j) > 2) else 0.0
            eta[idx] = LY.arc_fraction(E_j, eps)
            keep = LY.simplify_vertices(E_j, eps)                            # the live projection sees the kept vertices
            lines[j], eta_lines[j], weights[j] = E_j[keep], eta[idx][keep].copy(), w_j
        return dict(R=R, lines=lines, eta_lines=eta_lines, weights=weights, eta=eta, metric=metric,
                    simplify_rel=float(self.ksp10_cfg.get('ego_simplify_rel', 0.0)))

    def _ego_project(self, wrist: torch.Tensor, k_rows, ego: dict):
        """Query side (spec §15.2.2): wrist frames (N, 3, H, W) of rows whose plateau is k_rows (N,) -> (eta (N,),
        d (N,)) = value / distance of the nearest point on plateau k's wrist polyline, in the metric (and with the
        weights) of the prompt's ego dict. A plateau without a polyline (cannot happen) leaves eta 0, d NaN.
                                                                                                    # FABLE-REVIEW"""
        k_rows = np.asarray(k_rows, np.int64).reshape(-1)
        N = len(k_rows)
        eta, d = np.zeros(N), np.full(N, np.nan)
        if N == 0:
            return eta, d
        pooled_q, patches_q = self._ego_tokens(wrist)
        for j in np.unique(k_rows):
            j = int(j)
            if j not in ego['lines']:
                continue
            loc_sel = np.flatnonzero(k_rows == j)
            ti = torch.as_tensor(loc_sel, device=patches_q.device)
            q = self._ego_embed(patches_q[ti], pooled_q[ti], ego['R'], ego['weights'][j], ego['metric'])  # 2-D
            dj, vj = L._nearest_on_polyline(q, ego['lines'][j], ego['eta_lines'][j])
            eta[loc_sel], d[loc_sel] = vj, dj
        return eta, d

    # ------------------------------------------------------------------------------------------- A: compile
    def compile_prompt(self, prompt: dict, *, stochastic: bool, content: bool = True) -> dict:
        """prompt (normalised): obs {key: (1, n, ...)}, action (1, n, 20, 10) or (1, n*20, 10), metadata
        [ksp9_world / ksp9_mask, ksp10_raw_action, mask]. -> comp (ksp9 keys W, Wp, ev, k, rho, K when the world
        branch is on) + comp['mem'] (ksp10.memory.build_entries) + comp['ksp10'] (u, n_dup, p, events)."""
        cfg = self.ksp10_cfg
        obs = prompt['obs']
        if int(obs[self.rgb_keys[0]].shape[0]) != 1:
            raise ValueError('KSP10 compiles one prompt at a time (shared-prompt batches / by-prompt evaluation)')
        n = int(obs[self.rgb_keys[0]].shape[1])
        if self.world_branch:
            # world branch + frozen HSMM + localiser space (ksp9, content=False: no content ViT pass there)
            comp = KSP9ObsEncoder.compile_prompt(self, prompt, stochastic=stochastic, content=False)
        else:
            comp = dict(n=n)
        if not content:
            return comp
        tok = self.obs_encoder
        vit = tok.prompt_obs_encoder
        tokens = [self._cls_token(key, self._vit_tokens(key, obs[key][0], augment=True)) for key in self.rgb_keys]
        tokens += [vit.key_projection_map[key](obs[key][0].reshape(n, -1)) for key in self.low_keys]
        modal = torch.stack(tokens, dim=1)                                            # (n, 5, D) BPP order
        actions = prompt['action'].reshape(1, n, -1)
        # ---- prompt-side coordinates (Stage 0) and the robot-static bookkeeping (the prompt's own actions)
        info = dict(n=n)
        p_i = p_e = layout = None
        u = n_dup = None
        if self.world_branch:
            ev = comp['ev']
            phase, kk = np.asarray(ev['phase'], np.int64), np.asarray(ev['k'], np.int64)
            rho = np.asarray(ev['rho'].detach().float().cpu().numpy(), np.float64)
            p_i = kk + rho
            K = int(ev['K_hard'])
            info.update(K=K, phase=phase, k=kk, rho=rho, p=p_i)
            if cfg['u_pe'] == 'on' or cfg['dup_norm'] == 'on':
                raw = self._raw_actions(prompt, n)
                if raw is None:
                    raise ValueError('ksp10 u_pe / dup_norm need the prompt\'s own un-normalised actions '
                                     f'(prompt metadata {RAW_ACTION_META}; KSP10Policy supplies them)')
                st = LY.robot_static_chunks(raw, float(cfg['dup_pos_tol_m']), float(cfg['dup_grip_tol']),
                                            self.chunk_n, grip_index=self.action_dim - 1)
                so = LY.segment_ordinals(phase, kk, rho, st)
                u, n_dup = so['u'], so['n_dup']
                info.update(robot_static=st, u=u, n_dup=n_dup)
            if cfg['events'] == 'on':
                layout = LY.event_layout(phase, kk, K)
                p_e = np.asarray([e['p'] for e in layout], np.float64)
                info.update(p_e=p_e)
            if self.ego:                              # v10.1 §15.1: the ego layer inside the plateaus
                ego = self._ego_lines(obs[self.ego_key][0], phase, kk, K)
                eta = ego['eta']
                p_i = LY.ego_world_coords(phase, kk, rho, eta)
                if u is not None:                     # §15.1: u = eta on plateau chunks, rho on transit; n_dup unchanged
                    u = np.where(phase == 0, eta, np.clip(rho, 0.0, 1.0))
                if layout is not None:
                    for e, pe in zip(layout, LY.ego_world_event_p(K)):
                        e['p'] = float(pe)
                    p_e = np.asarray([e['p'] for e in layout], np.float64)
                comp['ego'] = ego
                info.update(p=p_i, eta=eta, u=u, p_e=p_e, coord_scheme='ego_world')
        tk = self.ksp10_tok
        touch = self._unused_touch(modal)
        ue = tk.u_embed(u).to(modal.dtype) if (tk is not None and tk.use_u) else None
        slot = None
        if C.uses_absolute_slots(cfg):
            if n > self.max_chunks:
                raise ValueError(f'prompt has {n} chunks > {self.max_chunks} absolute slots')
            slot = self.prompt_pos_emb[0, :n]
        ev_tok = None
        if layout is not None:
            ev_tok = tk.events(comp['W'][:, :self.d_world], layout)
            ev_tok = ev_tok + tk.type_vec(LY.TYPE_EVENT, ev_tok.dtype)
        if cfg['mem_split'] == 'paired':
            S = tk.state(modal) + tk.type_vec(LY.TYPE_STATE, modal.dtype)
            Mo = tk.motion(actions.reshape(n, self.chunk_n, self.action_dim),
                           torch.cat([obs[k][0].reshape(n, -1) for k in self.low_keys], -1))
            Mo = Mo + tk.type_vec(LY.TYPE_MOTION, Mo.dtype)
            if ue is not None:
                S, Mo = S + ue, Mo + ue
            if slot is not None:                     # BPP's slots on keys and values (value = S + M carries it once)
                S = S + slot                         # FABLE-REVIEW (before the optional self-encoder)
            if touch.requires_grad:
                S = S + touch
            if self.ksp10_prompt_self is not None:
                S, Mo, ev_tok = self._self_encode([S, Mo], [p_i, p_i], ev_tok, p_e)
            chunk_k, chunk_v = S, S + Mo
        else:
            act = tok.action_proj(actions)[0].unsqueeze(1)                          # (n, 1, D)
            flat = torch.cat([modal, act.to(modal.dtype)], dim=1)
            if tok.pool_modality_pos_embed is not None:
                flat = flat + tok.pool_modality_pos_embed
            P = tok.prompt_attention_pool(flat)                                      # (n, D) BPP's chunk token
            if tk is not None and tk.type_emb is not None:
                P = P + tk.type_vec(LY.TYPE_STATE, P.dtype)                          # FABLE-REVIEW (events on only)
            if ue is not None:
                P = P + ue
            if slot is not None:
                P = P + slot                                                         # BPP: prompt_tokens + pos_emb
            if touch.requires_grad:                  # (regression: nothing unused -> the BPP ops exactly)
                P = P + touch
            if self.ksp10_prompt_self is not None:
                P, ev_tok = self._self_encode([P], [p_i], ev_tok, p_e)
            chunk_k = chunk_v = P                                                    # key = value (BPP)
        bias = (LY.dup_logit_bias(n_dup) if cfg['dup_norm'] == 'on' else None)
        sinks = self.attention_sink_tokens[0]
        mem = build_entries(sinks, [chunk_k], [chunk_v], chunk_p=[p_i] if p_i is not None else None,
                            chunk_bias=[bias], event_tokens=[ev_tok] if ev_tok is not None else None,
                            event_p=[p_e] if p_e is not None else None,
                            chunk_padding=[self._chunk_padding(prompt, n)])
        comp['mem'] = mem
        if getattr(self, '_export_chunk_tokens', False):
            comp['chunk_tokens'] = chunk_k
        comp['ksp10'] = info
        comp['n'] = n
        return comp

    def _self_encode(self, chunk_tokens, chunk_ps, ev_tok, p_e):
        """§4.7 self-encoder over {S_i} u {M_i} u {e_k}; returns (S', M', e') re-split."""
        n = int(chunk_tokens[0].shape[0])
        toks = list(chunk_tokens) + ([ev_tok] if ev_tok is not None and ev_tok.shape[0] else [])
        x = torch.cat([t.to(chunk_tokens[0].dtype) for t in toks], 0).unsqueeze(0)
        p = None
        if chunk_ps[0] is not None:
            pp = [np.asarray(q, np.float32) for q in chunk_ps]
            if ev_tok is not None and ev_tok.shape[0]:
                pp.append(np.asarray(p_e, np.float32))
            p = torch.as_tensor(np.concatenate(pp), device=x.device).unsqueeze(0)
        y = self.ksp10_prompt_self(x, p)[0]
        out = [y[j * n:(j + 1) * n] for j in range(len(chunk_tokens))]
        e = y[len(chunk_tokens) * n:] if ev_tok is not None and ev_tok.shape[0] else ev_tok
        return (*out, e)

    # ------------------------------------------------------------------------------------------- B: read
    def _localize(self, receding: dict, comp: dict, mask, world, world_prev, has_prev, use_ema: bool) -> dict:
        """p_t / k* / rho_t / static_t / w_t of the current rows (ksp9 read(), plateau branch): the online phase
        from the last-chunk world change, then the geometric localiser on the prompt's path. Training with
        world_prev: ONE batched no-grad forward of (current, previous) through the deterministic transform, whose
        first half is w_t (ksp9 runs the current frames twice; the values are identical)."""
        ev = comp['ev']
        img = receding[self.world_key][:, -1]
        B = int(img.shape[0])
        static = None
        if self.training and world_prev is not None and world is not None:
            with torch.no_grad():
                both = cat_world(world, world_prev)
                wq, wpq = self.world_vectors(torch.cat([img, img], 0), None, augment=False, world=both)
            wt, wpt = wq[:B], wpq[:B]
            if self.phase_aware:
                static = self.online_static(wt, wpt, wq[B:], wpq[B:], ev)
                if has_prev is not None:
                    static = static | ~np.asarray(has_prev, bool).reshape(-1)
        else:
            wt, wpt = self.current_world(receding, mask, world, with_patches=True)
            if self.phase_aware:
                static = np.ones(B, bool) if self.training else self._eval_static(wt, wpt, ev)
        loc = self.plateau_localize(wt, ev, use_ema, static=static, wpt=wpt)
        loc['static'] = static
        if self.ego:                                  # v10.1 §15.2: eta_t of the still rows, p_t in ego_world units
            if getattr(self, 'pt_override', None) is not None or float(getattr(self, 'pt_noise_sigma', 0.0) or 0.0) > 0:
                raise ValueError('pt_override / pt_noise_sigma are world-coordinate eval controls (ksp9 §16.2.3); '
                                 'not supported with coord_scheme ego_world')
            if static is None:
                raise RuntimeError('ego_world needs the phase-aware localiser (static_t)')
            static = np.asarray(static, bool).reshape(-1)
            k_star = np.asarray(loc['k_star'], np.int64).reshape(-1)
            rho_t = np.asarray(torch.as_tensor(loc['rho_t']).float().cpu(), np.float64).reshape(-1)
            eta_t, d_ego = np.zeros(B), np.full(B, np.nan)
            rows = np.flatnonzero(static)
            if len(rows):
                wrist = receding[self.ego_key][:, -1]                     # last current wrist frame
                wrist = wrist[torch.as_tensor(rows, device=wrist.device)]
                eta_t[rows], d_ego[rows] = self._ego_project(wrist, k_star[rows], comp['ego'])
            p_new = np.where(static, 2.0 * k_star + eta_t, 2.0 * k_star + 1.0 + rho_t)
            loc.update(p_t=p_new, eta_t=eta_t, d_ego=d_ego, frac_t=np.where(static, eta_t, rho_t))
        loc['w_t'] = wt
        return loc

    def read(self, receding: dict, comp: dict, *, mask: Optional[torch.Tensor] = None, need_weights: bool = False,
             average_attn_weights: bool = False, use_ema: bool = False, world=None, world_prev=None, has_prev=None):
        cfg = self.ksp10_cfg
        prompt_receding_tokens, receding_tokens = self.obs_encoder(receding)
        B = int(receding_tokens.shape[0])
        mem = comp['mem']
        loc = None
        want_loc = C.query_localisation_needed(cfg) or (self.world_branch and not self.training)
        p_t = None
        if want_loc:
            loc = self._localize(receding, comp, mask, world, world_prev, has_prev, use_ema)
            p = np.asarray(loc['p_t'], np.float64).copy()
            if self.training and float(cfg['pt_jitter']) > 0:            # §6.2 optional, training only
                K = int(comp['K'])
                p = np.clip(p + float(cfg['pt_jitter']) * torch.randn(B).double().numpy(), 0.0,
                            LY.coord_max(K, cfg['coord_scheme']))
            loc['p_t_used'] = p
            p_t = torch.as_tensor(p, device=receding_tokens.device, dtype=torch.float32)
        tgt = prompt_receding_tokens + self.prompt_current_obs_pos_emb
        extras = []
        if cfg['query_world_token'] == 'on':
            w = F.normalize(loc['w_t'][:, :self.d_world].float(), dim=-1, eps=1e-8)
            extras.append(self.ksp10_world_mlp(w.to(self.ksp10_world_mlp.fc1.weight.dtype)))
        if cfg['query_coord_token'] == 'on':
            st = torch.as_tensor(np.ones(B) if loc['static'] is None else np.asarray(loc['static'], np.float64),
                                 device=p_t.device, dtype=torch.float32)
            # last slot: frac_t (v10.1: eta_t on still rows, rho_t on changing rows); rho_t under coord_scheme world
            frac = torch.as_tensor(loc.get('frac_t', loc['rho_t']), device=p_t.device).float().reshape(B)
            x = torch.cat([fourier(p_t, self.coord_freqs), st[:, None], frac[:, None]], -1)
            extras.append(self.ksp10_coord_mlp(x.to(self.ksp10_coord_mlp.fc1.weight.dtype)))
        if extras:
            ex = torch.stack(extras, 1) + self.ksp10_query_pos
            tgt = torch.cat([tgt, ex.to(tgt.dtype)], 1)
        logit_bias = mem['logit_bias']
        beta = None
        if cfg['bias'] == 'on':                       # v9 path: -beta |p_key - p_t| on chunk and event columns
            beta = self.ksp9_beta.beta()
            et = mem['entry_type']
            d = (mem['p_keys'].to(p_t.device) - p_t[:, None]).abs()                    # (B, M)
            on = ((et == LY.CHUNK) | (et == LY.EVENT)).to(d.dtype)
            vb = -beta * d * on
            logit_bias = vb if logit_bias is None else logit_bias + vb
        rope = cfg['rope'] == 'task'
        ret = self.prompt_with_obs_decoder(tgt, keys=mem['keys'], values=mem['values'],
                                           p_q=p_t if rope else None, p_keys=mem['p_keys'] if rope else None,
                                           key_is_sink=mem['key_is_sink'] if rope else None, logit_bias=logit_bias,
                                           memory_key_padding_mask=mem['key_padding'], need_weights=need_weights,
                                           average_attn_weights=average_attn_weights)
        encoded, attn = ret if need_weights else (ret, None)
        out = torch.cat([receding_tokens, encoded], dim=1)
        out = out.reshape(out.shape[0], -1)
        meta = {}
        if need_weights:
            et = mem['entry_type'][0]
            cols = {t: torch.nonzero(et == t).reshape(-1) for t in (LY.SINK, LY.CHUNK, LY.EVENT)}
            meta['prompt_with_obs_transfomer_attention_weights'] = attn.index_select(-1, cols[LY.CHUNK])
            meta['attention_sink_weights'] = attn.index_select(-1, cols[LY.SINK])
            meta['ksp10_event_weights'] = attn.index_select(-1, cols[LY.EVENT])
            red = attn.float()
            while red.dim() > 3:                       # (L, B, [H,] Lq, M) -> (L, B, M)
                red = red.mean(2)
            meta['ksp10_attn_type'] = LY.type_mass(red.detach().cpu().numpy(),
                                                   et.cpu().numpy()).transpose(1, 0, 2)       # (B, L, 3)
        if loc is not None:
            loc['beta'] = beta
        return out, meta, loc

    # ------------------------------------------------------------------------------------------- training
    def forward_train(self, nobs: dict, *, train_cfg: Optional[dict] = None, partner_img=None, partner_mask=None,
                      partner_world=None, query_mask=None, query_world=None, query_world_prev=None,
                      query_has_prev=None, static_mask=None, partner_track=None, **_):
        """-> (global_cond, diag {name: float}). No auxiliary loss (spec §6.2, P5)."""
        tc = C.resolve_train(train_cfg)
        prompt = nobs['prompt']
        comp = self.compile_prompt(prompt, stochastic=self.training)
        mem = comp['mem']
        diag = dict(n=float(comp['n']), M=float(mem['M']), n_events=float(mem['E'][0]))
        if self.world_branch:
            info = comp['ksp10']
            if info.get('n_dup') is not None:
                diag['n_dup_max'] = float(np.max(info['n_dup']))
            # no-grad diagnostics of the frozen Stage 0 path (K, sigmas, partner localisation on 5 % of batches)
            with torch.no_grad():
                _, _, d9 = KSP9ObsEncoder._forward_train_plateau(
                    self, nobs, comp, tc, partner_img=partner_img, partner_mask=partner_mask,
                    partner_world=partner_world, query_mask=None, query_world=None, static_mask=static_mask,
                    diffusion=False, match_mode=None, partner_track=partner_track)
            diag.update(d9)
        receding = {k: v for k, v in nobs.items() if k != 'prompt'}
        cond, _, loc = self.read(receding, comp, mask=query_mask, world=query_world, world_prev=query_world_prev,
                                 has_prev=query_has_prev)
        if loc is not None:
            if loc.get('static') is not None:
                diag['query_static_frac'] = float(np.mean(loc['static']))
            diag.update(p_t_mean=float(np.mean(loc['p_t_used'])), k_star_mean=float(np.mean(loc['k_star'])),
                        rho_t_mean=float(torch.as_tensor(loc['rho_t']).float().mean()))
            if loc.get('beta') is not None:
                diag['beta'] = float(loc['beta'].detach())
            if loc.get('eta_t') is not None and loc.get('static') is not None and np.any(loc['static']):
                diag['eta_t_mean'] = float(np.mean(np.asarray(loc['eta_t'])[np.asarray(loc['static'], bool)]))
                                                      # FABLE-REVIEW: mean over the still rows (eta_t = 0 elsewhere)
        return cond, diag

    # ------------------------------------------------------------------------------------------- BPP interface
    def forward(self, obs_dict: Dict[str, torch.Tensor], need_weights: bool = False,
                average_attn_weights: bool = False, *args, **kwargs):
        if self.degenerate:                        # only output_shape() sets it (native layout dummy pass)
            return PairPromptObsEncoder.forward(self, obs_dict, need_weights, average_attn_weights, *args, **kwargs)
        if 'prompt' in obs_dict:
            if self.is_prompted:
                raise AssertionError('prompt should not be provided after `prompt` is called; call `reset` first')
            comp = self.compile_prompt(obs_dict['prompt'], stochastic=False)
            if not any(k in obs_dict for k in self.current_obs_keys):
                return comp
            cached = False
        else:
            if not self.is_prompted or self._cache is None:
                raise AssertionError('call prompt() before predicting without a prompt')
            comp, cached = self._cache, True
        receding = {k: v for k, v in obs_dict.items() if k != 'prompt'}
        out, meta, loc = self.read(receding, comp, mask=self.current_mask, need_weights=need_weights,
                                   average_attn_weights=average_attn_weights,
                                   use_ema=cached and self.use_ema and not self.training)
        if loc is not None and not self.training:
            self.trace = self._trace(loc, meta, comp)
        return out, meta

    def _trace(self, loc: dict, meta: dict, comp: dict) -> dict:
        """Per-call trace (ksp9.eval recorder; ksp9.eval.summarize_trace reads k_star / rho_t / p_t / static / beta,
        ksp10.eval.summarize_trace10 the ksp10_* keys)."""
        p = np.asarray(loc['p_t_used'], np.float64)
        st = None if loc.get('static') is None else np.asarray(loc['static'], bool)
        tr = dict(k_star=np.asarray(loc['k_star']), rho_t=torch.as_tensor(loc['rho_t']).detach().float().cpu().numpy(),
                  p_t=p, static=st, beta=0.0 if loc.get('beta') is None else float(loc['beta'].detach()),
                  ksp10_p_t=p, ksp10_static=st, ksp10_K=int(comp.get('K', 0)))
        if 'p_t_geometric' in loc.get('geo', {}):
            tr['ksp10_p_t_geometric'] = np.asarray(loc['geo']['p_t_geometric'], np.float64)
        if 'ksp10_attn_type' in meta:
            tr['ksp10_attn_type'] = np.asarray(meta['ksp10_attn_type'], np.float32)
        if loc.get('eta_t') is not None:              # v10.1 ego layer (d_ego: diagnostics only, never a network input)
            tr['ksp10_eta_t'] = np.asarray(loc['eta_t'], np.float64)
            tr['ksp10_d_ego'] = np.asarray(loc['d_ego'], np.float64)
        return tr

    def prompt(self, prompt_dict: dict):
        """Compile the memory ONCE per rollout (spec §7.3) and cache it; per step only the current side runs."""
        self.ema.reset()
        self._w_hist.clear()
        comp = self.compile_prompt(prompt_dict, stochastic=False)
        self._cache = comp
        mem = comp['mem']
        info = dict(n_chunks=int(comp['n']), M=int(mem['M']), n_events=int(mem['E'][0]))
        if self.world_branch:
            ev = comp['ev']
            k10 = comp['ksp10']
            info.update(K=int(ev['K_hard']), k=np.asarray(ev['k']).tolist(),
                        rho=[round(float(x), 4) for x in np.asarray(k10['rho'])],
                        boundaries=np.asarray(ev['edges']).tolist(), p=[round(float(x), 4) for x in k10['p']])
            if k10.get('n_dup') is not None:
                info.update(n_dup=np.asarray(k10['n_dup']).tolist(), u=[round(float(x), 4) for x in k10['u']])
            if k10.get('p_e') is not None:
                info['p_e'] = np.asarray(k10['p_e']).tolist()
            if k10.get('eta') is not None:
                info['eta'] = [round(float(x), 4) for x in np.asarray(k10['eta'])]
        info['coord_scheme'] = self.ksp10_cfg['coord_scheme']
        self.compiled_info = info
        self.is_prompted = True

    def _rope_attentions(self):
        """Every PairedCrossAttention carrying RoPE: the decoder's cross-attentions (+ the prompt self-encoder's)."""
        mods = [layer.multihead_attn for layer in self.prompt_with_obs_decoder.layers]
        if self.ksp10_prompt_self is not None:
            mods += [layer.self_attn for layer in self.ksp10_prompt_self.layers]
        return [m for m in mods if isinstance(m, PairedCrossAttention) and m.rope is not None]

    @contextlib.contextmanager
    def _shape_pass(self):
        """Shape-only RoPE bypass for BPP's output_shape() dummy forward, which calls the decoder BPP-style
        (memory=, no task coordinates). RoPE only rotates vectors, so shapes are unchanged. Previous values are
        restored in a finally; real training / eval forwards never run inside this context."""
        mods = self._rope_attentions()
        prev = [m.rope_bypass for m in mods]
        try:
            for m in mods:
                m.rope_bypass = True
            yield
        finally:
            for m, v in zip(mods, prev):
                m.rope_bypass = v

    def output_shape(self):
        """BPP's (10 receding + 10 encoded) x D, plus D per extra query token (c_t, psi_t) -> 22 x D flattened."""
        with self._shape_pass():                   # native dummy pass carries no task coordinates
            shape = KSP9ObsEncoder.output_shape(self)
        return torch.Size([int(shape[0]), int(shape[1]) + self.n_extra_query * self.n_emb_ksp9])

    def get_optim_groups(self, lr: float, weight_decay: float):
        """ksp9 groups (BPP's LR / decay rules + the ksp9 parameters) + the ksp10 parameters: the prompt
        self-encoder with BPP's transformer rules, embeddings without decay, the rest (pool, MLPs, pe_u) with decay
        (as BPP treats action_proj / prompt_attention_pool)."""
        groups = super().get_optim_groups(lr=lr, weight_decay=weight_decay)
        seen = {id(p) for g in groups for p in g['params']}
        if self.ksp10_prompt_self is not None:
            for g in bpp_optim_groups(self.ksp10_prompt_self, lr=lr, weight_decay=weight_decay):
                params = [p for p in g['params'] if id(p) not in seen]
                seen.update(id(p) for p in params)
                if params:
                    groups.append({**g, 'params': params})
        decay, no_decay = [], []
        for name, p in self.named_parameters():
            if not name.startswith(KSP10_PREFIX) or id(p) in seen:
                continue
            seen.add(id(p))
            (no_decay if name.endswith(NO_DECAY_SUFFIXES) else decay).append(p)
        if decay:
            groups.append(dict(params=decay, weight_decay=weight_decay, lr=lr))
        if no_decay:
            groups.append(dict(params=no_decay, weight_decay=0.0, lr=lr))
        return groups


class KSP10Policy(KSP9Policy):
    def __init__(self, *args, ksp10_train: Optional[dict] = None, **kwargs):
        super().__init__(*args, ksp9_train=C.resolve_train(ksp10_train), **kwargs)
        if not isinstance(self.obs_encoder, KSP10ObsEncoder):
            raise ValueError('KSP10Policy needs a KSP10ObsEncoder')

    def _log(self, record: Dict) -> None:
        import json
        import os
        from ksp9.policy import _rank
        c = self.ksp9_train_cfg
        path = c['log_path'] or os.path.join(os.environ.get('KSP_LOG_DIR', os.getcwd()),
                                            f'ksp10_train_log.rank{_rank()}.jsonl')
        try:
            with open(path, 'a') as stream:
                stream.write(json.dumps(record, default=float) + '\n')
        except OSError:
            pass

    @torch.inference_mode()
    def prompt(self, prompt_dict: Dict):
        """BPP's prompt() + the prompt's own un-normalised actions in the metadata (u_i / n_dup)."""
        pd = dict(prompt_dict)
        pd['metadata'] = dict(pd.get('metadata') or {}, **{RAW_ACTION_META: pd['action']})
        obs_dict = normalize_obs_with_optional_prompt({'prompt': pd}, self.normalizer)
        self.obs_encoder.prompt(obs_dict['prompt'])

    def compute_loss(self, batch):
        enc = self.obs_encoder
        c = self.ksp9_train_cfg
        if self.training and self.ksp_total_train_steps is None:
            raise RuntimeError('KSP10 needs ksp_total_train_steps (set by the workspace or ksp10_train)')
        prof = self._prof_begin()
        progress = self.ksp_progress() if self.training else 1.0
        sched = C9.curriculum(1, progress, c)                    # stage 1: w_diff 1, beta frozen for the first 10 %
        if enc.world_branch:
            enc.ksp9_beta.frozen = bool(sched['beta_frozen'])
        partner = batch.get('ksp9_partner')
        qmask = batch.get('ksp9_query_mask')
        prompt_meta = batch['obs']['prompt'].get('metadata', {}) or {}
        pmask = prompt_meta.get(MASK_META)

        def cached(src, stem):
            if src is None or src.get(stem + '_W') is None:
                return None
            return CachedWorld(src[stem + '_W'], src[stem + '_Wp'], src.get(stem + '_sig'))
        pworld = cached(prompt_meta, WORLD_META) or prompt_meta.get(WORLD_META)
        qworld = cached(batch, 'ksp9_query_world') or batch.get('ksp9_query_world')
        qworld_prev = cached(batch, 'ksp9_query_world_prev') or batch.get('ksp9_query_world_prev')
        qhas_prev = batch.get('ksp9_query_has_prev')
        static = prompt_meta.get('ksp9_static')
        if enc.world_branch and enc.ksp9_cfg['world_mask'] == 'on':
            need_q = C.query_localisation_needed(enc.ksp10_cfg)
            if (pmask is None and pworld is None) or (need_q and qmask is None and qworld is None):
                raise ValueError('ksp10 world branch needs world images (prompt metadata ksp9_world / batch '
                                 'ksp9_query_world) or robot masks (ksp9_mask / ksp9_query_mask) from ksp9.data')
        native = strip_ksp9(batch)
        raw_action = native['obs']['prompt']['action']               # un-normalised: the prompt's own actions
        nobs = dict(normalize_obs_with_optional_prompt(native['obs'], self.normalizer))
        nobs['prompt'] = dict(nobs['prompt'])
        nobs['prompt']['metadata'] = dict(nobs['prompt'].get('metadata', {}) or {},
                                          **{MASK_META: pmask, WORLD_META: self.normalize_world(pworld),
                                             RAW_ACTION_META: raw_action})
        pimg = pm = pw = None
        if partner is not None and enc.world_branch:
            key = enc.world_key
            pimg = self.normalizer.get_prompt_normalizer().normalize({key: partner[key]})[key]
            pimg = pimg.reshape(-1, *pimg.shape[-3:])
            pm = partner.get('mask')
            if pm is not None:
                pm = pm.reshape(-1, *pm.shape[-2:])
            pw = self.normalize_world(cached(partner, 'world') or partner.get('world'))
        if static is not None:
            static = np.asarray(torch.as_tensor(static).reshape(-1).cpu().numpy()).astype(bool)
        cond, diag = enc.forward_train(
            nobs, train_cfg=c, partner_img=pimg, partner_mask=pm, partner_world=pw,
            query_mask=None if qmask is None else qmask.reshape(-1, *qmask.shape[-2:]),
            query_world=self.normalize_world(qworld, prompt_side=False),
            query_world_prev=self.normalize_world(qworld_prev, prompt_side=False),
            query_has_prev=None if qhas_prev is None else np.asarray(torch.as_tensor(qhas_prev).cpu().numpy(), bool),
            static_mask=static)
        l_diff = self.diffusion_loss(cond, native)
        loss = l_diff                                              # spec §6.2: L_diff only
        if self.training:
            self._step_log(dict(progress=progress, stage=1, w_diff=1.0, beta_frozen=bool(sched['beta_frozen']),
                                loss=loss, l_diff=l_diff, **{k: v for k, v in diag.items() if k not in ('loss',)},
                                beta_value=enc.ksp9_beta.value() if enc.world_branch else None,
                                missing_mask_calls=enc.missing_mask_calls, **self._prof_end(prof, loss)))
        return loss


__all__ = ['KSP10ObsEncoder', 'KSP10Policy', 'RAW_ACTION_META', 'KSP10_PREFIX']
