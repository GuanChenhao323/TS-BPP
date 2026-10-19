"""KSP v11 slow pathway modules (spec §2.2-§2.5; brief §4). Server only (torch, timm).

KeyFrameTokenizer   K_{c,j} = W_in X_{c,j} + PE2D(j) + E_type[e_c] + E_view[view] + MLP_fp(F_c[j]); the current-frame
                    tokens Q_{t,j} use the same W_in / PE2D / E_view with E_type = 'query' and no footprint term.
CandidateGate       g_c = sigmoid(MLP_g([one-hot(kind) 8; grip 1; dEp 1; proj(LN(mean_j X_c)) 64; frac(p_c) 1]) + b_g),
                    last layer zero-initialised with bias b_g = cand_gate_bias0, so g_c = sigmoid(-2) at init for every
                    candidate; also log g_c (log-sigmoid) for the cross-attention logit bias.
MatcherBlock        [self-attention of the current tokens (one view) | self-attention of the key-frame tokens within
                    their own frame (block-diagonal = frames as the batch)] -> current -> key-frame cross-attention with
                    world-coordinate RoPE (q by p_t, k by p_c; ksp10.attention.PairedCrossAttention + TaskCoordRoPE with
                    the matcher head dim) and logit bias log g_c -> FFN (one FFN, shared weights for both token sets,
                    LoFTR style). Pre-norm, dropout 0.1. The key side never reads the current tokens, so its states are
                    prompt-only (computed once per prompt / rollout: Matcher.encode_keys).
Matcher             matcher_layers blocks; returns Q' and the last block's cross-attention mass per key token.
DualSoftmaxReadout  S = <Q'_n, K'_n> / tau (L2-normalised, log tau learnable); P = softmax_u * softmax_v per candidate;
                    omega_c = softmax_v(alpha F^_c + beta a^_c); kappa_c = sum_uv P omega in [0, 1]; m_c = sum_uv P omega
                    x_u / kappa_c; r_c = MLP_r([Fourier_8(m_c) 32; kappa_c; one-hot(kind) 8; g_c]) -> D; explicit slots:
                    per kind (grasp, release, transit_start, transit_end) the candidate with the largest kappa g, plus
                    the kappa-weighted mean of the random candidates (select_explicit).
PerceiverReadout    K_s learned queries x perceiver_layers [cross-attention over the current tokens of both views
                    (D_m -> D), FFN] -> Z (B, K_s, D).
SlowPathway         owns the modules above and the gates gamma_1 = tanh(a_1), gamma_2 = tanh(a_2) (a = 0 at init; P7);
                    gate_init 'one' -> constants 1 and no candidate gate (g = 1); 'zero_weight' (default, Fable 2026-10-19) ->
                    constants 1 with the candidate gate, P7 via the zero-initialised U-Net cond columns.
Reference reading (structure only, no code copied): LoFTR `LoFTREncoderLayer` / dual-softmax coarse matching
(zju3dv/LoFTR src/loftr/loftr_module/transformer.py, src/loftr/utils/coarse_matching.py); open-flamingo
`PerceiverResampler` (open_flamingo/src/helpers.py); BLIP-2 Q-Former (salesforce/LAVIS lavis/models/blip2_models).
"""

from __future__ import annotations

import contextlib
import math
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers.mlp import Mlp

from ksp10 import layout as LY
from ksp10.attention import PairedCrossAttention, TaskCoordRoPE

from . import config as C
from . import keyframes as KF

N_KINDS = len(KF.KINDS)
QUERY_KIND = KF.type_index('query')
EXPLICIT_IDX = [KF.type_index(k) for k in KF.EXPLICIT_KINDS]
RANDOM_IDX = KF.type_index('random')
FOURIER_FREQS = LY.geometric(0.5, 8.0, 8)        # cycles per image side: periods 2 .. 1/8 (= ksp10's u_freqs)  # FABLE-REVIEW
FEAT_PROJ = 64                                   # brief §4 mean_feat projection width
GATE_HIDDEN = 64                                 # brief §4 MLP_g hidden width
TAU_MIN = 1e-2                                   # floor of the learnable dual-softmax temperature      # FABLE-REVIEW
EPS = 1e-8


def fourier2d(m: torch.Tensor, freqs=FOURIER_FREQS) -> torch.Tensor:
    """m (..., 2) in [0, 1]^2 -> (..., 4 F) [sin(2 pi f x); cos(2 pi f x); sin(2 pi f y); cos(2 pi f y)]."""
    f = torch.as_tensor(np.asarray(freqs, np.float32), device=m.device)
    a = 2.0 * math.pi * m.float()[..., None] * f                       # (..., 2, F)
    return torch.cat([torch.sin(a[..., 0, :]), torch.cos(a[..., 0, :]), torch.sin(a[..., 1, :]),
                      torch.cos(a[..., 1, :])], -1)


def max_normalise(x: torch.Tensor, dims) -> torch.Tensor:
    """x / max over `dims` (>= 0 inputs): footprints and attention masses on a common [0, 1] scale, so alpha / beta of
    order 1 are meaningful priors (a sum-normalised footprint is ~1/196 per patch).                     # FABLE-REVIEW"""
    return x / x.amax(dim=dims, keepdim=True).clamp_min(EPS)


# ------------------------------------------------------------------------------------------------ tokens
class KeyFrameTokenizer(nn.Module):
    def __init__(self, d_in: int, d_m: int, *, footprint: bool = True, n_kinds: int = N_KINDS, n_views: int = 2):
        super().__init__()
        self.d_m = int(d_m)
        self.W_in = nn.Linear(int(d_in), self.d_m)
        self.E_type = nn.Embedding(n_kinds, self.d_m)
        self.E_view = nn.Embedding(n_views, self.d_m)
        nn.init.normal_(self.E_type.weight, std=0.02)                   # as ksp10's E_type            # FABLE-REVIEW
        nn.init.normal_(self.E_view.weight, std=0.02)
        self.MLP_fp = None
        if footprint:
            self.MLP_fp = nn.Linear(1, self.d_m)
            nn.init.zeros_(self.MLP_fp.weight)                          # brief §4: uniform footprints add a constant
            nn.init.zeros_(self.MLP_fp.bias)                            # ... which is 0 at init          # FABLE-REVIEW
        self.register_buffer('pe_full', torch.as_tensor(KF.sinusoidal_2d_np(KF.GRID_FULL, self.d_m)), persistent=False)
        self.register_buffer('pe_pool', torch.as_tensor(KF.sinusoidal_2d_np(KF.GRID_POOL, self.d_m)), persistent=False)

    def pe(self, grid: int) -> torch.Tensor:
        if int(grid) == KF.GRID_FULL:
            return self.pe_full
        if int(grid) == KF.GRID_POOL:
            return self.pe_pool
        raise ValueError(f'no PE2D for a {grid} x {grid} grid')

    def forward(self, X: torch.Tensor, kinds: torch.Tensor, view: int, F_hat: Optional[torch.Tensor], grid: int):
        """X (C, N_p, d_in) frozen Phi tokens, kinds (C,) long, view 0 (agentview) / 1 (wrist), F_hat (C, N_p)
        max-normalised footprint (None -> uniform = 1), grid 14 | 7 -> (C, N_p, d_m)."""
        Cn, Np, _ = X.shape
        t = self.W_in(X.to(self.W_in.weight.dtype))
        t = t + self.pe(grid).to(t.dtype)[None] + self.E_type(kinds)[:, None].to(t.dtype)
        t = t + self.E_view.weight[int(view)].to(t.dtype)
        if self.MLP_fp is not None:
            f = (torch.ones(Cn, Np, device=X.device) if F_hat is None else F_hat.float())[..., None]
            t = t + self.MLP_fp(f.to(self.MLP_fp.weight.dtype)).to(t.dtype)
        return t

    def query(self, X: torch.Tensor, view: int) -> torch.Tensor:
        """Current-frame tokens: X (B, 196, d_in) -> (B, 196, d_m) (E_type = query, no footprint term)."""
        t = self.W_in(X.to(self.W_in.weight.dtype))
        q = self.E_type.weight[QUERY_KIND] + self.E_view.weight[int(view)]
        return t + self.pe_full.to(t.dtype)[None] + q.to(t.dtype)


class CandidateGate(nn.Module):
    def __init__(self, d_feat: int, *, bias0: float = -2.0, n_kinds: int = N_KINDS, hidden: int = GATE_HIDDEN,
                 feat_proj: int = FEAT_PROJ):
        super().__init__()
        self.n_kinds = int(n_kinds)
        self.feat_norm = nn.LayerNorm(int(d_feat))                      # FABLE-REVIEW (raw Phi means differ in scale)
        self.proj = nn.Linear(int(d_feat), int(feat_proj))
        self.mlp = nn.Sequential(nn.Linear(self.n_kinds + 3 + int(feat_proj), int(hidden)), nn.GELU(),
                                 nn.Linear(int(hidden), 1))
        nn.init.zeros_(self.mlp[-1].weight)                             # g = sigmoid(b_g) exactly at init  # FABLE-REVIEW
        nn.init.constant_(self.mlp[-1].bias, float(bias0))              # b_g (brief §4)

    def forward(self, kinds, grip, dEp, mean_feat, frac_p):
        """kinds (C,) long; grip / dEp / frac_p (C,) float; mean_feat (C, d_feat) -> (g (C,), log g (C,)) float32."""
        oh = F.one_hot(kinds, self.n_kinds).float()
        f = self.proj(self.feat_norm(mean_feat.float()).to(self.proj.weight.dtype))
        x = torch.cat([oh, grip.float()[:, None], dEp.float()[:, None], f.float(), frac_p.float()[:, None]], -1)
        logit = self.mlp(x.to(self.mlp[0].weight.dtype)).squeeze(-1).float()
        return torch.sigmoid(logit), F.logsigmoid(logit)


# ------------------------------------------------------------------------------------------------ matcher
@torch.no_grad()
def attention_mass(att: PairedCrossAttention, q_in: torch.Tensor, kv: torch.Tensor, p_q=None, p_k=None,
                   logit_bias=None, rows: int = 8) -> torch.Tensor:
    """Head- and query-averaged attention weights (B, M) of the PairedCrossAttention `att` for queries q_in (B, N_q, d)
    and keys = values kv (1, M, d), with the same RoPE / logit bias as its forward and no dropout; computed without
    gradient in chunks of `rows` rows, so a_{c,v} is a detached prior (spec §2.4) and the training forward keeps the
    SDPA path. float32 with autocast off.                                                           # FABLE-REVIEW"""
    with torch.autocast(device_type=q_in.device.type, enabled=False):
        return _attention_mass(att, q_in.float(), kv.float(), p_q, p_k, logit_bias, int(rows))


def _attention_mass(att, q_in, kv, p_q, p_k, logit_bias, rows):
    B, Lq, _ = q_in.shape
    M = int(kv.shape[1])
    H, dh = int(att.num_heads), int(att.head_dim)
    w_q, w_k, _ = (w.float() for w in att.in_proj_weight.chunk(3))
    b_q = b_k = None
    if att.in_proj_bias is not None:
        b_q, b_k, _ = (b.float() for b in att.in_proj_bias.chunk(3))
    k = F.linear(kv, w_k, b_k).view(1, M, H, dh).transpose(1, 2)            # (1, H, M, dh)
    rope = att.rope if (att.rope is not None and not att.rope_bypass) else None
    pq = None
    if rope is not None:
        if p_q is None or p_k is None:
            raise ValueError('RoPE needs p_q and p_keys')
        pk = torch.as_tensor(p_k, device=kv.device, dtype=torch.float32).reshape(1, -1)
        k = rope.rotate(k, rope.angles(pk)[:, None])
        pq = torch.as_tensor(p_q, device=kv.device, dtype=torch.float32).reshape(-1)
    bias = None
    if logit_bias is not None:
        bias = torch.as_tensor(logit_bias, device=kv.device, dtype=torch.float32).reshape(1, 1, 1, M)
    kt = k.float().transpose(-2, -1)
    out = []
    for s in range(0, B, int(rows)):
        q = F.linear(q_in[s:s + rows], w_q, b_q)
        n = int(q.shape[0])
        q = q.view(n, Lq, H, dh).transpose(1, 2)
        if rope is not None:
            q = rope.rotate(q, rope.angles(pq[s:s + n]).view(n, 1, 1, -1))
        logits = torch.matmul(q.float(), kt) * (1.0 / math.sqrt(dh))
        if bias is not None:
            logits = logits + bias
        out.append(torch.softmax(logits, -1).mean((1, 2)))
    return torch.cat(out, 0)


class MatcherBlock(nn.Module):
    def __init__(self, d_m: int, heads: int, rope: Optional[TaskCoordRoPE] = None, dropout: float = 0.1):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_m)
        self.self_q = nn.MultiheadAttention(d_m, heads, dropout=dropout, batch_first=True)
        self.norm_k = nn.LayerNorm(d_m)
        self.self_k = nn.MultiheadAttention(d_m, heads, dropout=dropout, batch_first=True)
        self.norm_c = nn.LayerNorm(d_m)
        self.norm_kv = nn.LayerNorm(d_m)                                # pre-norm of the (residual) key states
        self.cross = PairedCrossAttention(d_m, heads, dropout=dropout, rope=rope)
        self.norm_f = nn.LayerNorm(d_m)
        self.ffn = Mlp(in_features=d_m, hidden_features=4 * d_m, out_features=d_m, act_layer=nn.GELU, drop=dropout)
        self.drop = nn.Dropout(dropout)

    def encode_keys(self, K: torch.Tensor):
        """Key side of the block (prompt-only): K (C, N_p, d_m) -> (K_mid = after the per-frame self-attention, the
        keys of this block's cross-attention, K_out = after the FFN, the next block's input)."""
        h = self.norm_k(K)
        K_mid = K + self.drop(self.self_k(h, h, h, need_weights=False)[0])
        K_out = K_mid + self.drop(self.ffn(self.norm_f(K_mid)))
        return K_mid, K_out

    def forward(self, Q, K_mid=None, *, p_q=None, p_k=None, logit_bias=None, need_weights: bool = False):
        """Q (B, N_q, d_m); K_mid (C, N_p, d_m) or None (a view without key frames: no cross-attention);
        p_q (B,), p_k (C N_p,) world coordinates (RoPE; ignored without it); logit_bias (C N_p,) log g per key token.
        -> (Q', key mass (B, C N_p) = mean over heads and current tokens of the attention, or None)."""
        h = self.norm_q(Q)
        Q = Q + self.drop(self.self_q(h, h, h, need_weights=False)[0])
        mass = None
        if K_mid is not None and K_mid.shape[0] > 0:
            kv = self.norm_kv(K_mid).reshape(1, -1, K_mid.shape[-1])
            rope = self.cross.rope is not None
            bias = None if logit_bias is None else logit_bias.reshape(1, -1)
            qn = self.norm_c(Q)
            # output: torch SDPA (never materialises the (B, H, N_q, M) weights)
            ca, _ = self.cross(qn, kv, None, p_q=p_q if rope else None, p_keys=p_k if rope else None,
                               logit_bias=bias, need_weights=False, force_paired=True)
            Q = Q + self.drop(ca)
            if need_weights:                                            # a_{c,v} / trace: no grad, row chunks
                mass = attention_mass(self.cross, qn, kv, p_q if rope else None, p_k if rope else None, bias)
        Q = Q + self.drop(self.ffn(self.norm_f(Q)))
        return Q, mass


class Matcher(nn.Module):
    def __init__(self, n_layers: int, d_m: int, heads: int, rope: Optional[TaskCoordRoPE] = None,
                 dropout: float = 0.1):
        super().__init__()
        self.blocks = nn.ModuleList([MatcherBlock(d_m, heads, rope, dropout) for _ in range(int(n_layers))])

    def encode_keys(self, K: torch.Tensor) -> dict:
        """K (C, N_p, d_m) -> dict(mids [(C, N_p, d_m)] per block, final (C, N_p, d_m) = K' after the last block)."""
        mids = []
        for blk in self.blocks:
            mid, K = blk.encode_keys(K)
            mids.append(mid)
        return dict(mids=mids, final=K)

    def forward(self, Q, keys: Optional[dict], *, p_q=None, p_k=None, logit_bias=None, last_weights: bool = False):
        """-> (Q' (B, N_q, d_m), last-block key mass (B, C N_p) or None)."""
        mass = None
        n = len(self.blocks)
        for i, blk in enumerate(self.blocks):
            K_mid = None if keys is None else keys['mids'][i]
            Q, m = blk(Q, K_mid, p_q=p_q, p_k=p_k, logit_bias=logit_bias, need_weights=last_weights and i == n - 1)
            if m is not None:
                mass = m
        return Q, mass


# ------------------------------------------------------------------------------------------------ readouts
def select_explicit(kinds: torch.Tensor, kappa: torch.Tensor, g: torch.Tensor, r: torch.Tensor):
    """Spec §2.4 slot rule (numpy twin keyframes.select_explicit_np): kinds (C,), kappa (B, C), g (C,), r (B, C, D) ->
    (slots (B, 5, D), valid (B, 5) bool, chosen (B, 4) long, -1 = kind absent)."""
    B, Cn, D = r.shape
    rows = torch.arange(B, device=r.device)
    score = kappa * g[None].to(kappa.dtype)
    slots, valid, chosen = [], [], []
    for k in EXPLICIT_IDX:
        idx = torch.nonzero(kinds == k).reshape(-1)
        if idx.numel() == 0:
            slots.append(r.new_zeros(B, D))
            valid.append(torch.zeros(B, dtype=torch.bool, device=r.device))
            chosen.append(torch.full((B,), -1, dtype=torch.long, device=r.device))
            continue
        best = idx[score[:, idx].argmax(1)]
        slots.append(r[rows, best])
        valid.append(torch.ones(B, dtype=torch.bool, device=r.device))
        chosen.append(best)
    idx = torch.nonzero(kinds == RANDOM_IDX).reshape(-1)
    if idx.numel():
        w = kappa[:, idx].to(r.dtype)
        slots.append((w[..., None] * r[:, idx]).sum(1) / (w.sum(1, keepdim=True) + EPS))
        valid.append(torch.ones(B, dtype=torch.bool, device=r.device))
    else:
        slots.append(r.new_zeros(B, D))
        valid.append(torch.zeros(B, dtype=torch.bool, device=r.device))
    return torch.stack(slots, 1), torch.stack(valid, 1), torch.stack(chosen, 1)


class DualSoftmaxReadout(nn.Module):
    def __init__(self, d_out: int, *, tau0: float = 0.1, alpha0: float = 2.0, beta0: float = 0.0,
                 footprint: bool = True, n_kinds: int = N_KINDS):
        super().__init__()
        self.n_kinds = int(n_kinds)
        self.log_tau = nn.Parameter(torch.tensor(math.log(float(tau0))))
        if footprint:
            self.alpha = nn.Parameter(torch.tensor(float(alpha0)))
        else:                                                           # footprint_prior off: alpha frozen at 0
            self.register_buffer('alpha', torch.tensor(0.0))
        self.beta = nn.Parameter(torch.tensor(float(beta0)))
        n_in = 4 * len(FOURIER_FREQS) + 1 + self.n_kinds + 1
        self.mlp_r = Mlp(in_features=n_in, hidden_features=int(d_out), out_features=int(d_out), act_layer=nn.GELU)
        self.register_buffer('centres', torch.as_tensor(KF.patch_centres(KF.GRID_FULL), dtype=torch.float32),
                             persistent=False)

    def tau(self) -> torch.Tensor:
        return self.log_tau.exp().clamp_min(TAU_MIN)

    def correspond(self, Qp, Kp, F_hat, a_hat):
        """Qp (B, N_q, d) current tokens after the matcher, Kp (C, N_p, d) key tokens after the matcher, F_hat (C, N_p),
        a_hat (B, C, N_p) or None -> (kappa (B, C) in [0, 1], m (B, C, 2) in [0, 1]^2, omega (B, C, N_p)).
        Computed in float32 with autocast off (S / tau reaches +-1 / tau; bf16 would round the logits).  # FABLE-REVIEW"""
        with torch.autocast(device_type=Qp.device.type, enabled=False):
            return self._correspond(Qp, Kp, F_hat, a_hat)

    def _correspond(self, Qp, Kp, F_hat, a_hat):
        Qn = F.normalize(Qp.float(), dim=-1, eps=EPS)
        Kn = F.normalize(Kp.float(), dim=-1, eps=EPS)
        S = torch.einsum('bud,cvd->bucv', Qn, Kn) / self.tau()
        P = torch.softmax(S, dim=1) * torch.softmax(S, dim=3)           # dual softmax per candidate (LoFTR / IMOP)
        logit = self.alpha * F_hat.float()[None]
        if a_hat is not None:
            logit = logit + self.beta * a_hat.float()
        else:
            logit = logit + self.beta * 0.0
        omega = torch.softmax(logit, dim=-1)                            # (B, C, N_p)
        w = (P * omega[:, None]).sum(-1)                                # (B, N_q, C)
        kappa = w.sum(1)
        m = torch.einsum('buc,ud->bcd', w, self.centres.to(w.device)) / kappa.clamp_min(EPS)[..., None]
        return kappa.clamp(0.0, 1.0), m, omega

    def forward(self, Qp, Kp, F_hat, a_hat, kinds, g):
        """-> dict(r (B, C, D), kappa, m, omega)."""
        kappa, m, omega = self.correspond(Qp, Kp, F_hat, a_hat)
        B, Cn = kappa.shape
        oh = F.one_hot(kinds, self.n_kinds).float()[None].expand(B, -1, -1)
        x = torch.cat([fourier2d(m), kappa[..., None], oh, g.float()[None, :, None].expand(B, -1, 1)], -1)
        r = self.mlp_r(x.to(self.mlp_r.fc1.weight.dtype))
        return dict(r=r, kappa=kappa, m=m, omega=omega)


class PerceiverReadout(nn.Module):
    def __init__(self, n_queries: int, n_layers: int, d: int, d_ctx: int, heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.queries = nn.Parameter(torch.zeros(int(n_queries), int(d)))
        nn.init.normal_(self.queries, std=0.02)
        self.ctx_proj = nn.Linear(int(d_ctx), int(d))
        self.norm_ctx = nn.ModuleList([nn.LayerNorm(d) for _ in range(int(n_layers))])
        self.norm_q = nn.ModuleList([nn.LayerNorm(d) for _ in range(int(n_layers))])
        self.attn = nn.ModuleList([nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
                                   for _ in range(int(n_layers))])
        self.norm_f = nn.ModuleList([nn.LayerNorm(d) for _ in range(int(n_layers))])
        self.ffn = nn.ModuleList([Mlp(in_features=d, hidden_features=4 * d, out_features=d, act_layer=nn.GELU,
                                      drop=dropout) for _ in range(int(n_layers))])
        self.drop = nn.Dropout(dropout)

    def forward(self, ctx: torch.Tensor) -> torch.Tensor:
        """ctx (B, L, d_ctx) -> Z (B, n_queries, d)."""
        c = self.ctx_proj(ctx.to(self.ctx_proj.weight.dtype))
        z = self.queries[None].expand(c.shape[0], -1, -1).to(c.dtype)
        for nc, nq, at, nf, ff in zip(self.norm_ctx, self.norm_q, self.attn, self.norm_f, self.ffn):
            kv = nc(c)
            z = z + self.drop(at(nq(z), kv, kv, need_weights=False)[0])
            z = z + self.drop(ff(nf(z)))
        return z


# ------------------------------------------------------------------------------------------------ slow pathway
class SlowPathway(nn.Module):
    """Spec §2: prompt side (prompt_keys: tokens, candidate gates, key-side matcher states) once per prompt; current
    side (forward) per call. Output gated by gamma_1 (Perceiver Z) and gamma_2 (explicit slots R)."""

    def __init__(self, cfg: dict, d_feat: int, d_model: int, perceiver_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.cfg = dict(cfg)
        dm, H = int(cfg['matcher_dim']), int(cfg['matcher_heads'])
        self.d_model, self.d_m = int(d_model), dm
        self.footprint = cfg['footprint_prior'] == 'on'
        self.explicit = cfg['explicit_readout'] == 'on'
        self.wrist = C.wrist_view(cfg)
        self.n_slots = int(cfg['explicit_max'])
        self.tokenizer = KeyFrameTokenizer(d_feat, dm, footprint=self.footprint)
        self.gate = (CandidateGate(d_feat, bias0=float(cfg['cand_gate_bias0'])) if C.cand_gate_enabled(cfg)
                     else None)
        rope = (TaskCoordRoPE(dm // H, int(cfg['matcher_d_rope']), float(cfg['rope_period_min']),
                              float(cfg['rope_period_max'])) if cfg['matcher_rope'] == 'on' else None)
        self.matcher = Matcher(int(cfg['matcher_layers']), dm, H, rope, dropout)
        self.readout = (DualSoftmaxReadout(self.d_model, tau0=float(cfg['dual_softmax_tau']),
                                           alpha0=float(cfg['footprint_alpha0']), beta0=float(cfg['footprint_beta0']),
                                           footprint=self.footprint) if self.explicit else None)
        self.perceiver = PerceiverReadout(int(cfg['perceiver_queries']), int(cfg['perceiver_layers']), self.d_model,
                                          dm, heads=perceiver_heads, dropout=dropout)
        if C.gates_learnable(cfg):
            self.a_1 = nn.Parameter(torch.zeros(()))                    # spec §2.5: tanh(0) = 0 -> step 0 = L2
            if self.explicit:
                self.a_2 = nn.Parameter(torch.zeros(()))
            else:                                                       # no_explicit: a_2 frozen at 0
                self.register_buffer('a_2', torch.zeros(()))
            self.gated = True
        else:                                                           # gate_init one / zero_weight: gamma = 1
            self.register_buffer('a_1', torch.ones(()))
            self.register_buffer('a_2', torch.ones(()) if self.explicit else torch.zeros(()))
            self.gated = False

    # ------------------------------------------------------------------------------------------- gates
    def gammas(self):
        if self.gated:
            return torch.tanh(self.a_1), torch.tanh(self.a_2)
        return self.a_1, self.a_2

    def candidate_gates(self, kinds, grip, dEp, mean_feat, frac_p):
        if self.gate is None:
            one = torch.ones(kinds.shape[0], device=kinds.device)
            return one, torch.zeros_like(one)
        return self.gate(kinds, grip, dEp, mean_feat, frac_p)

    # ------------------------------------------------------------------------------------------- prompt side
    def prompt_view(self, X, kinds, view: int, F_hat, grid: int, p, log_g):
        """One view of the prompt: X (C_v, N_p, d_feat), kinds (C_v,), F_hat (C_v, N_p) or None, p (C_v,) world
        coordinates, log_g (C_v,) -> dict(tokens, keys (Matcher.encode_keys), p_tok (C_v N_p,), bias_tok (C_v N_p,),
        F_hat, kinds, C, N_p)."""
        Cv, Np = int(X.shape[0]), int(X.shape[1])
        out = dict(C=Cv, N_p=Np, kinds=kinds, F_hat=F_hat, view=int(view))
        if Cv == 0:
            out.update(keys=None, p_tok=None, bias_tok=None)
            return out
        tok = self.tokenizer(X, kinds, view, F_hat, grid)
        out['keys'] = self.matcher.encode_keys(tok)
        out['p_tok'] = torch.as_tensor(p, dtype=torch.float32, device=X.device).repeat_interleave(Np)
        out['bias_tok'] = log_g.float().repeat_interleave(Np)
        return out

    # ------------------------------------------------------------------------------------------- current side
    def forward(self, kf: dict, cur: Dict[str, Optional[torch.Tensor]], p_t, *, want_weights: bool = False,
                timer=None) -> dict:
        """kf = the compiled prompt side (KSP11ObsEncoder._compile_keyframes): views [agentview, wrist] of prompt_view
        dicts + g (C,), wrist_idx (C_W,) candidate index of every wrist frame; cur = dict(A=(B, 196, d_feat),
        W=(B, 196, d_feat) or None) frozen Phi tokens of the current frames; p_t (B,) or None.
        -> dict(Z (B, K_s, D) gated, R (B, 2 explicit_max, D) gated, per-view trace pieces). timer(name) = an optional
        context manager factory (the encoder's step-time profiler: 'matcher', 'readout')."""
        timed = timer if timer is not None else (lambda name: contextlib.nullcontext())
        g1, g2 = self.gammas()
        views = []
        ctx = []
        need = want_weights or self.explicit
        for v, key in ((0, 'A'), (1, 'W')):
            X = cur.get(key)
            if X is None:
                views.append(None)
                continue
            pv = kf['views'][v]
            pq = None if p_t is None else torch.as_tensor(p_t, dtype=torch.float32, device=X.device).reshape(-1)
            with timed('matcher'):
                Q = self.tokenizer.query(X, v)
                Qp, mass = self.matcher(Q, pv['keys'], p_q=pq, p_k=pv['p_tok'], logit_bias=pv['bias_tok'],
                                        last_weights=need and pv['C'] > 0)
            ctx.append(Qp)
            info = dict(C=pv['C'], N_p=pv['N_p'], mass=mass, kappa=None, m=None, valid=None, chosen=None)
            B = int(Qp.shape[0])
            if self.explicit and pv['C'] > 0:
                g_v = kf['g'] if v == 0 else kf['g'][kf['wrist_idx']]
                a_hat = None
                if mass is not None:     # one max per row over every candidate patch: the mass stays gate-weighted
                    a_hat = max_normalise(mass.reshape(B, pv['C'], pv['N_p']), (1, 2))          # FABLE-REVIEW
                F_hat = pv['F_hat'] if pv['F_hat'] is not None else torch.ones(pv['C'], pv['N_p'], device=X.device)
                with timed('readout'):
                    ro = self.readout(Qp, pv['keys']['final'], F_hat, a_hat, pv['kinds'], g_v)
                    slots, valid, chosen = select_explicit(pv['kinds'], ro['kappa'], g_v, ro['r'])
                    # every readout parameter stays in the graph even when no slot selects a candidate (DDP)
                    slots = slots + ro['r'].sum() * 0.0
                info.update(kappa=ro['kappa'], m=ro['m'], valid=valid, chosen=chosen)
            else:
                slots = Qp.new_zeros(B, self.n_slots, self.d_model)
            views.append(dict(info, slots=slots))
        with timed('readout'):
            Z = self.perceiver(torch.cat([c.to(ctx[0].dtype) for c in ctx], 1))
        B = int(Z.shape[0])
        R = torch.cat([(views[v]['slots'] if views[v] is not None else Z.new_zeros(B, self.n_slots, self.d_model)
                        ).to(Z.dtype) for v in (0, 1)], 1)
        return dict(Z=g1.to(Z.dtype) * Z, R=g2.to(Z.dtype) * R, views=views, gammas=(g1, g2))


__all__ = ['N_KINDS', 'fourier2d', 'max_normalise', 'KeyFrameTokenizer', 'CandidateGate', 'attention_mass',
           'MatcherBlock', 'Matcher',
           'select_explicit', 'DualSoftmaxReadout', 'PerceiverReadout', 'SlowPathway']
