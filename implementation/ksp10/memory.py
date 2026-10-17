"""KSP v10 A: behaviour memory construction (spec §4). Server only (torch, timm).

StateMotionTokenizer (all parameters live under the encoder attribute `ksp10_tok`)
    state_pool   NEW AttentionPoolLatent(768, 8 heads, mlp_ratio 4, pool_type token) over the chunk's 5 modality tokens
                 [CLS(agentview), CLS(wrist), Lin(ee_ori), Lin(ee_pos), Lin(gripper)] (BPP's ViTs / projections), no action
                 token -> s_i (§4.1); a NEW modality position embedding (5 x D) is added first when BPP's pool uses one
                 (use_pool_modality_pos_embed)                                                           # FABLE-REVIEW
    motion_mlp   Mlp(211 -> 768 -> 768, GELU) on [normalised actions (20 x 10 flattened) ; dq_i = q_{i+1} - q_i (11-d
                 normalised proprio, zeros for the last chunk)] -> m_i (§4.2)
    event_mlp    Mlp(3 x 768 -> 768 -> 768) on [w_pre ; w_post ; w_post - w_pre], plateau means of the FROZEN pooled world
                 features (each L2-normalised; no gradient into the world branch) -> e_k at p_e = k - 0.5 (§4.3)
    type_emb     E_type (3 x D): state / motion / event (§4.4)
    pe_u         Linear(16 -> 768) on Fourier(u) (8 frequencies geometric in [0.5, 8]) (§4.4)
build_entries -> dict(keys, values, p_keys, logit_bias, entry_type, key_padding, key_is_sink, ...) with
    M = 4 sinks + n chunks + (K - 1) events per prompt, padded per batch (ksp10.layout.entry_layout).
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from timm.layers import AttentionPoolLatent
from timm.layers.mlp import Mlp

from . import layout as LY


def fourier(x: torch.Tensor, freqs) -> torch.Tensor:
    """x (...,) -> (..., 2 F) [sin(2 pi f_j x) ; cos(2 pi f_j x)] in float32 (numpy twin: layout.fourier_np)."""
    f = torch.as_tensor(np.asarray(freqs, np.float32), device=x.device)
    ang = 2.0 * math.pi * x.float()[..., None] * f
    return torch.cat([torch.sin(ang), torch.cos(ang)], -1)


class StateMotionTokenizer(nn.Module):
    def __init__(self, n_emb: int, n_modalities: int, action_flat: int, proprio_dim: int, d_world: int, *,
                 paired: bool, events: bool, u_pe: bool, type_emb: bool, modality_pos: bool, n_heads: int = 8,
                 u_freqs=(), mlp_ratio: float = 4.0):
        super().__init__()
        self.n_emb, self.paired, self.use_events, self.use_u = int(n_emb), bool(paired), bool(events), bool(u_pe)
        self.d_world = int(d_world)
        if paired:
            self.state_pool = AttentionPoolLatent(n_emb, num_heads=n_heads, mlp_ratio=mlp_ratio, pool_type='token')
            self.state_pos = nn.Parameter(torch.randn(n_modalities, n_emb)) if modality_pos else None
            self.motion_mlp = Mlp(in_features=action_flat + proprio_dim, hidden_features=n_emb, out_features=n_emb,
                                  act_layer=nn.GELU)
        if events:
            self.event_mlp = Mlp(in_features=3 * d_world, hidden_features=n_emb, out_features=n_emb, act_layer=nn.GELU)
        if type_emb:
            self.type_emb = nn.Parameter(torch.zeros(3, n_emb))
            nn.init.normal_(self.type_emb, mean=0.0, std=0.02)
        else:
            self.type_emb = None
        if u_pe:
            self.u_freqs = np.asarray(u_freqs, np.float32)
            self.pe_u = nn.Linear(2 * len(self.u_freqs), n_emb)

    # ------------------------------------------------------------------------------------------- pieces
    def state(self, modal: torch.Tensor) -> torch.Tensor:
        """modal (n, 5, D) -> s_i (n, D)."""
        x = modal if self.state_pos is None else modal + self.state_pos.to(modal.dtype)
        return self.state_pool(x)

    def motion(self, actions: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        """actions (n, 20, 10) normalised, proprio (n, 11) normalised -> m_i (n, D) from [a_i ; q_{i+1} - q_i]."""
        n = actions.shape[0]
        dq = torch.zeros_like(proprio)
        if n > 1:
            dq[:-1] = proprio[1:] - proprio[:-1]
        x = torch.cat([actions.reshape(n, -1), dq.to(actions.dtype)], -1)
        return self.motion_mlp(x.to(self.motion_mlp.fc1.weight.dtype))

    def events(self, Wpool: torch.Tensor, layout: Sequence[dict]) -> torch.Tensor:
        """Wpool (n, d_world) frozen pooled world vectors, layout = ksp10.layout.event_layout -> (K - 1, D)."""
        if not len(layout):
            return Wpool.new_zeros(0, self.n_emb)
        W = Wpool.detach().float()
        rows = []
        for ev in layout:
            a = W[torch.as_tensor(ev['pre'], device=W.device, dtype=torch.long)].mean(0)
            b = W[torch.as_tensor(ev['post'], device=W.device, dtype=torch.long)].mean(0)
            a = torch.nn.functional.normalize(a, dim=-1, eps=1e-8)
            b = torch.nn.functional.normalize(b, dim=-1, eps=1e-8)
            rows.append(torch.cat([a, b, b - a]))
        x = torch.stack(rows, 0)
        return self.event_mlp(x.to(self.event_mlp.fc1.weight.dtype))

    def u_embed(self, u) -> torch.Tensor:
        """u (n,) in [0, 1] -> pe_u(Fourier(u)) (n, D)."""
        u = torch.as_tensor(u, device=self.pe_u.weight.device, dtype=torch.float32)
        return self.pe_u(fourier(u, self.u_freqs).to(self.pe_u.weight.dtype))

    def type_vec(self, kind: int, dtype=None) -> torch.Tensor:
        e = self.type_emb[int(kind)]
        return e if dtype is None else e.to(dtype)


def build_entries(sinks: torch.Tensor, chunk_keys: List[torch.Tensor], chunk_values: List[torch.Tensor],
                  chunk_p: Optional[List] = None, chunk_bias: Optional[List] = None,
                  event_tokens: Optional[List[torch.Tensor]] = None, event_p: Optional[List] = None,
                  chunk_padding: Optional[List] = None) -> dict:
    """Memory of B prompts (spec §4.6): [4 sinks | n_b chunks | E_b events], padded to M = max_b M_b.

    sinks (S, D) (key = value); chunk_keys / chunk_values [(n_b, D)]; chunk_p [(n_b,)] task coordinates p_i;
    chunk_bias [(n_b,)] logit bias (-log n_dup) or None; event_tokens [(E_b, D)] (key = value); event_p [(E_b,)];
    chunk_padding [(n_b,) bool] (BPP's prompt padding mask, True = padded) or None.
    -> dict(keys (B, M, D), values (B, M, D) (the SAME tensor object as keys when every key equals its value, so the
    decoder takes nn.MultiheadAttention's exact path), p_keys (B, M) float32 (sinks / padding 0), logit_bias (B, M)
    float32 or None, entry_type (B, M) long, key_padding (B, M) bool or None, key_is_sink (B, M) bool, n (B,), E (B,))."""
    B = len(chunk_keys)
    S, D = sinks.shape
    E = [0 if event_tokens is None or event_tokens[b] is None else int(event_tokens[b].shape[0]) for b in range(B)]
    n = [int(chunk_keys[b].shape[0]) for b in range(B)]
    lay = LY.entry_layout(n, E, S)
    M = lay['M']
    dev = sinks.device
    same = all(chunk_keys[b] is chunk_values[b] for b in range(B))
    keys, values = [], []
    for b in range(B):
        # no casts: torch.cat promotes mixed dtypes exactly like BPP's cat([sinks, prompt_tokens]) under autocast
        parts_k = [sinks, chunk_keys[b]]
        parts_v = [sinks, chunk_values[b]]
        if E[b]:
            parts_k.append(event_tokens[b])
            parts_v.append(event_tokens[b])
        pad = M - lay['M_b'][b]
        if pad:
            z = sinks.new_zeros(pad, D)
            parts_k.append(z)
            parts_v.append(z)
        kb = torch.cat(parts_k, 0)
        keys.append(kb)
        values.append(kb if same else torch.cat(parts_v, 0))
    keys_t = torch.stack(keys, 0)
    values_t = keys_t if same else torch.stack(values, 0)
    p = np.zeros((B, M), np.float32)
    bias = None
    for b in range(B):
        if chunk_p is not None and chunk_p[b] is not None:
            p[b, S:S + n[b]] = np.asarray(chunk_p[b], np.float32)
        if event_p is not None and E[b]:
            p[b, S + n[b]:S + n[b] + E[b]] = np.asarray(event_p[b], np.float32)
    if chunk_bias is not None and any(cb is not None for cb in chunk_bias):
        bias = np.zeros((B, M), np.float32)
        for b in range(B):
            if chunk_bias[b] is not None:
                bias[b, S:S + n[b]] = np.asarray(chunk_bias[b], np.float32)
    kp = lay['key_padding'].copy()
    has_pad = bool(kp.any())
    if chunk_padding is not None and any(cp is not None for cp in chunk_padding):
        for b in range(B):
            if chunk_padding[b] is not None:
                kp[b, S:S + n[b]] |= np.asarray(chunk_padding[b], bool).reshape(-1)
        has_pad = True                    # BPP passes its prompt mask even when it masks nothing (same numerics)
    et = torch.as_tensor(lay['entry_type'].astype(np.int64), device=dev)
    return dict(keys=keys_t, values=values_t, p_keys=torch.as_tensor(p, device=dev),
                logit_bias=None if bias is None else torch.as_tensor(bias, device=dev), entry_type=et,
                key_padding=torch.as_tensor(kp, device=dev) if has_pad else None, key_is_sink=et == LY.SINK,
                n=n, E=E, M=M, n_sinks=S)


__all__ = ['fourier', 'StateMotionTokenizer', 'build_entries']
