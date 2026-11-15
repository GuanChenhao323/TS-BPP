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
Correspondence      (v11.1, spec §2.9; corr frozen | learned_aux, replaces DualSoftmaxReadout's inputs) on the FROZEN Phi
                    tokens of the explicit candidates (CORR_KINDS) at corr_input: L2-normalised tokens (no W_in / matcher /
                    PE / type terms), S = X_cur X_key^T / tau (fixed corr_tau, float32), P = softmax_u * softmax_v,
                    omega = softmax(alpha F^) (fixed corr_alpha) or the hard mask F^ >= corr_hard_thr, q_u = sum_v P_uv
                    omega_v, kappa = sum_u q_u, m_soft, m_hard (argmax patch centre), H = entropy(q / kappa) / log N,
                    heat49 = q / kappa sum-pooled to 7 x 7; r_c = MLP_r([Fourier_8(m_soft); Fourier_8(m_hard); kappa; H;
                    heat49; one-hot(kind)] (+ g with readout_gate_input on)). corr frozen: everything before MLP_r under
                    no_grad; learned_aux: + CorrAdapter A (one self-attention + FFN block on the frozen tokens, shared by
                    the key and current sides and both views, residual output projections zero-initialised -> A =
                    identity at init) trained by aux_loss (-log(q_u* / kappa + 1e-6), sim labels) and by L_diff through r.
                    The per-candidate dual softmax is checkpointed when it carries a gradient (no (B, N_c, C, N_k) graph).
                    v11.2 readout_offset (offset=True): MLP_r also reads offset_features = [Fourier_8(m_soft - e);
                    Fourier_8(m_hard - e); m_soft - e; e_valid] (e (B, 2) = the end effector in the same normalised corr
                    coordinates; all zeros for a row without a valid e and for the wrist view); offset=False = the v11.1b
                    module exactly (same MLP_r shapes and names).
SlowPathway         owns the modules above and the gates gamma_1 = tanh(a_1), gamma_2 = tanh(a_2) (a = 0 at init; P7);
                    gate_init 'one' -> constants 1 and no candidate gate (g = 1); 'zero_weight' (default, Fable 2026-10-19) ->
                    constants 1 with the candidate gate, P7 via the zero-initialised U-Net cond columns. corr: learned =
                    the v11.0 DualSoftmaxReadout path unchanged; corr frozen / learned_aux = Correspondence; matcher_init
                    zero_residual zero-initialises every MatcherBlock's residual output projections (the Perceiver path's
                    matcher = identity at init). v11.3 z_source (brief M4): 'current' = Z from the current tokens Qp (as
                    before); 'prompt' = Z from the prompt's key-frame tokens K' of both views (one Z per prompt, expanded to
                    the batch: blind to the current frame); 'off' = Z = 0. In both the matcher still runs (its key mass
                    feeds the trace) and its outputs stay graph-attached by 0 x (DDP); 'off' also attaches the Perceiver by
                    0 x (sum of its parameters), the trick _corr_touch already uses. No module / parameter / RNG draw added.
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
import torch.utils.checkpoint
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
HEAT_GRID = KF.HEAT_GRID                         # v11.1 heat49 = 7 x 7
CORR_LOSS_EPS = KF.CORR_LOSS_EPS                 # v11.1 aux loss -log(q_u* / kappa + 1e-6)
ADAPTER_DROPOUT = 0.0                            # v11.1 adapter A: no dropout (a supervised matching) # FABLE-REVIEW
OFFSET_DIM = KF.OFFSET_FEATURES                  # v11.2 readout_offset: 32 + 32 + 2 + 1 inputs of MLP_r


def fourier2d(m: torch.Tensor, freqs=FOURIER_FREQS) -> torch.Tensor:
    """m (..., 2) in [0, 1]^2 -> (..., 4 F) [sin(2 pi f x); cos(2 pi f x); sin(2 pi f y); cos(2 pi f y)]."""
    f = torch.as_tensor(np.asarray(freqs, np.float32), device=m.device)
    a = 2.0 * math.pi * m.float()[..., None] * f                       # (..., 2, F)
    return torch.cat([torch.sin(a[..., 0, :]), torch.cos(a[..., 0, :]), torch.sin(a[..., 1, :]),
                      torch.cos(a[..., 1, :])], -1)


def offset_features(m_soft: torch.Tensor, m_hard: torch.Tensor, e: Optional[torch.Tensor] = None,
                    e_valid: Optional[torch.Tensor] = None) -> torch.Tensor:
    """v11.2 readout_offset (spec §2.10 (a); numpy twin keyframes.offset_features_np): m_soft / m_hard (B, C, 2) in the
    normalised corr coordinates, e (B, 2) the end effector in the same coordinates (None: no end effector, e.g. the
    wrist view), e_valid (B,) bool or None (= every finite e) -> (B, C, OFFSET_DIM) float32 [Fourier_8(m_soft - e);
    Fourier_8(m_hard - e); m_soft - e; 1], all zeros (the flag too) for a row without a valid e. An invalid e is
    replaced by 0 BEFORE the difference, so no NaN reaches the features nor the gradient of m_soft (learned_aux)."""
    B, Cn = int(m_soft.shape[0]), int(m_soft.shape[1])
    if e is None:
        return torch.zeros(B, Cn, OFFSET_DIM, device=m_soft.device, dtype=torch.float32)
    with torch.autocast(device_type=m_soft.device.type, enabled=False):
        e = torch.as_tensor(e, device=m_soft.device).float().reshape(B, 2)
        ok = torch.isfinite(e).all(-1)
        if e_valid is not None:
            ok = ok & torch.as_tensor(e_valid, device=m_soft.device).bool().reshape(B)
        e0 = torch.where(ok[:, None], e, torch.zeros_like(e))
        d_soft = m_soft.float() - e0[:, None]
        d_hard = m_hard.float() - e0[:, None]
        x = torch.cat([fourier2d(d_soft), fourier2d(d_hard), d_soft, torch.ones_like(d_soft[..., :1])], -1)
        return x.masked_fill(~ok[:, None, None], 0.0)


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


def residual_outputs(block: MatcherBlock):
    """The output projections of a MatcherBlock's four residual branches: self_q / self_k / cross out_proj, ffn fc2."""
    return [block.self_q.out_proj, block.self_k.out_proj, block.cross.out_proj, block.ffn.fc2]


def zero_residual_(matcher: Matcher) -> int:
    """matcher_init zero_residual (spec §2.9): weight and bias of every residual output projection set to 0, so each
    block (and the matcher) is the identity at init on both the current and the key side (the inputs still reach the
    zeroed projections, which get a gradient). No random number is drawn. -> number of projections zeroed."""
    n = 0
    with torch.no_grad():
        for blk in matcher.blocks:
            for lin in residual_outputs(blk):
                lin.weight.zero_()
                if lin.bias is not None:                 # the bias too (timm's fc2 has a random one)   # FABLE-REVIEW
                    lin.bias.zero_()
                n += 1
    return n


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


# ------------------------------------------------------------------------------------------------ v11.1 correspondence
def omega_from_footprint(F_hat: Optional[torch.Tensor], n: int, *, alpha: float, mode: str = 'soft',
                         thr: float = 0.25, C: int = 0, device=None) -> torch.Tensor:
    """Target-region weights (C, n) float32 (spec §2.9; numpy twin keyframes.omega_np): 'soft' softmax_v(alpha F^);
    'hard' uniform over F^ >= thr (an empty mask -> uniform); F_hat None -> uniform. Never carries a gradient."""
    if F_hat is None:
        return torch.full((int(C), int(n)), 1.0 / int(n), device=device)
    Fh = F_hat.detach().float()
    if mode == 'soft':
        return torch.softmax(float(alpha) * Fh, dim=-1)
    if mode != 'hard':
        raise ValueError(f'omega mode {mode!r}')
    m = (Fh >= float(thr)).float()
    cnt = m.sum(-1, keepdim=True)
    return torch.where(cnt > 0, m / cnt.clamp_min(1.0), torch.full_like(Fh, 1.0 / Fh.shape[-1]))


def _q_one(Qn: torch.Tensor, Kn_c: torch.Tensor, om_c: torch.Tensor, tau: float) -> torch.Tensor:
    """One candidate: Qn (B, N_c, d), Kn_c (N_k, d), om_c (N_k,) -> q (B, N_c) = (softmax_u(S) * softmax_v(S)) omega."""
    S = torch.matmul(Qn, Kn_c.t()) / tau                                    # (B, N_c, N_k)
    P = torch.softmax(S, dim=1) * torch.softmax(S, dim=2)
    return torch.matmul(P, om_c)


def dual_softmax_q(Qn: torch.Tensor, Kn: torch.Tensor, omega: torch.Tensor, tau: float, *,
                   checkpoint: bool = False) -> torch.Tensor:
    """Qn (B, N_c, d), Kn (C, N_k, d) L2-normalised float32, omega (C, N_k) -> q (B, C, N_c) float32 (numpy twin
    keyframes.dual_softmax_q_np). One candidate at a time (peak memory 4 x B N_c N_k floats, not C times that);
    checkpoint=True (a gradient flows: learned_aux) recomputes each candidate's S / P in the backward instead of keeping
    them (no random number is involved, so the RNG state is not preserved).                         # FABLE-REVIEW"""
    B, Nc = int(Qn.shape[0]), int(Qn.shape[1])
    Cn = int(Kn.shape[0])
    if Cn == 0:
        return Qn.new_zeros(B, 0, Nc)
    with torch.autocast(device_type=Qn.device.type, enabled=False):
        Qn, Kn, omega = Qn.float(), Kn.float(), omega.float()
        out = []
        for c in range(Cn):
            if checkpoint:
                out.append(torch.utils.checkpoint.checkpoint(_q_one, Qn, Kn[c], omega[c], float(tau),
                                                             use_reentrant=False, preserve_rng_state=False))
            else:
                out.append(_q_one(Qn, Kn[c], omega[c], float(tau)))
        return torch.stack(out, 1)


def corr_stats(q: torch.Tensor, centres: torch.Tensor, grid: int) -> Dict[str, torch.Tensor]:
    """q (B, C, N) (N = grid^2 row-major), centres (N, 2) -> dict(q, kappa (B, C), p = q / kappa, m_soft (B, C, 2),
    m_hard (B, C, 2) (argmax patch centre, no gradient), H (B, C) normalised entropy of p, heat (B, C, 49) = p
    sum-pooled to 7 x 7) in float32 (numpy twin keyframes.corr_stats_np)."""
    with torch.autocast(device_type=q.device.type, enabled=False):
        q = q.float()
        B, Cn, N = q.shape
        G = int(grid)
        k = G // HEAT_GRID
        if G * G != N or k * HEAT_GRID != G:
            raise ValueError(f'{N} patches are not a {G} x {G} grid divisible into {HEAT_GRID} x {HEAT_GRID}')
        kappa = q.sum(-1)
        p = q / kappa.clamp_min(EPS)[..., None]
        x = centres.to(device=q.device, dtype=torch.float32)
        m_soft = torch.einsum('bcn,nd->bcd', p, x)
        m_hard = x[q.argmax(-1)] if N else q.new_zeros(B, Cn, 2)
        H = -(p * torch.log(p.clamp_min(1e-12))).sum(-1) / math.log(max(N, 2))
        heat = p.reshape(B, Cn, HEAT_GRID, k, HEAT_GRID, k).sum((3, 5)).reshape(B, Cn, HEAT_GRID * HEAT_GRID)
    return dict(q=q, kappa=kappa, p=p, m_soft=m_soft, m_hard=m_hard, H=H, heat=heat)


class CorrAdapter(nn.Module):
    """Residual adapter A of corr: learned_aux (spec §2.9): one pre-norm block [self-attention within a frame -> FFN]
    on the frozen Phi tokens (d_feat), shared by the key and the current side (and both views). The attention's out_proj
    and the FFN's fc2 (weights and biases) start at 0, so A(X) = X exactly at init.                 # FABLE-REVIEW"""

    def __init__(self, d: int, heads: int, dropout: float = ADAPTER_DROPOUT):
        super().__init__()
        d, heads = int(d), int(heads)
        if d % heads:                                    # heads = matcher_heads (8 -> 96-d heads on 768-d DINO tokens)
            heads = math.gcd(d, heads)                   # ... or the largest common divisor          # FABLE-REVIEW
        self.norm_a = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.norm_f = nn.LayerNorm(d)
        self.ffn = Mlp(in_features=d, hidden_features=4 * d, out_features=d, act_layer=nn.GELU, drop=dropout)
        with torch.no_grad():
            for lin in (self.attn.out_proj, self.ffn.fc2):
                lin.weight.zero_()
                if lin.bias is not None:
                    lin.bias.zero_()

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """X (N, L, d) -> (N, L, d): the frames are the batch (attention within each frame)."""
        h = self.norm_a(X)
        X = X + self.attn(h, h, h, need_weights=False)[0]
        return X + self.ffn(self.norm_f(X))


class Correspondence(nn.Module):
    """v11.1 explicit correspondence on frozen Phi tokens (spec §2.9; see the module docstring).
    keys(X_key, F_hat, kinds) once per prompt -> forward(X_cur, keys, g) per call -> dict(r (B, C, D), q, p, kappa,
    m_soft, m_hard, H, heat). aux_loss(q, kappa, target) is the auxiliary correspondence loss of learned_aux."""

    def __init__(self, d_feat: int, d_out: int, *, mode: str = 'frozen', tau: float = 0.05, alpha: float = 8.0,
                 omega: str = 'soft', hard_thr: float = 0.25, gate_input: bool = False, heads: int = 8,
                 n_kinds: int = N_KINDS, offset: bool = False):
        super().__init__()
        if mode not in ('frozen', 'learned_aux', 'action_cross'):
            raise ValueError(f"Unknown Correspondence mode {mode!r}")
        if omega not in ('soft', 'hard'):
            raise ValueError(f"omega must be 'soft' or 'hard', got {omega!r}")
        self.mode = mode
        self.tau, self.alpha, self.omega, self.hard_thr = float(tau), float(alpha), omega, float(hard_thr)
        self.gate_input = bool(gate_input)
        self.offset = bool(offset)                       # v11.2 readout_offset (False: the v11.1b MLP_r exactly)
        self.n_kinds = int(n_kinds)
        self.adapter = CorrAdapter(int(d_feat), int(heads)) if mode == 'learned_aux' else None
        self.cross_image = None
        if mode == 'action_cross':
            from .cross_image import ActionConditionedCrossImage
            self.cross_image = ActionConditionedCrossImage(int(d_feat), int(d_out), self.n_kinds, int(heads))
        n_in = 2 * 4 * len(FOURIER_FREQS) + 2 + HEAT_GRID * HEAT_GRID + self.n_kinds + int(self.gate_input)
        if self.offset:                                  # appended after the v11.1b inputs           # FABLE-REVIEW
            n_in += OFFSET_DIM
        # MLP_r as v11.0's (hidden = D, GELU); the same Fourier_8 table for m_soft and m_hard           # FABLE-REVIEW
        self.mlp_r = Mlp(in_features=n_in, hidden_features=int(d_out), out_features=int(d_out), act_layer=nn.GELU)
        for G in sorted(set(C.CORR_GRID.values())):
            self.register_buffer(f'centres{G}', torch.as_tensor(KF.patch_centres(G), dtype=torch.float32),
                                 persistent=False)

    def centres(self, grid: int) -> torch.Tensor:
        buf = getattr(self, f'centres{int(grid)}', None)
        return buf if buf is not None else torch.as_tensor(KF.patch_centres(int(grid)), dtype=torch.float32)

    def _grad_ctx(self):
        """frozen: no gradient anywhere before MLP_r; learned_aux: the ambient grad mode (the adapter trains)."""
        return contextlib.nullcontext() if self.adapter is not None or self.cross_image is not None else torch.no_grad()

    def _unit(self, X: torch.Tensor) -> torch.Tensor:
        """Frozen tokens -> (adapter under the ambient autocast) -> L2-normalised float32 tokens."""
        if self.adapter is not None:
            X = self.adapter(X)                          # bf16 under the training autocast; S / P in fp32  # FABLE-REVIEW
        with torch.autocast(device_type=X.device.type, enabled=False):
            return F.normalize(X.float(), dim=-1, eps=EPS)

    def keys(self, X_key: torch.Tensor, F_hat: Optional[torch.Tensor], kinds: torch.Tensor) -> dict:
        """Prompt side: X_key (C, N_k, d_feat) frozen key tokens, F_hat (C, N_k) max-normalised footprint or None
        (uniform omega), kinds (C,) -> dict(Kn (C, N_k, d) unit tokens (adapted under learned_aux), omega (C, N_k),
        kinds, C, N, grid)."""
        Cn, N = int(X_key.shape[0]), int(X_key.shape[1])
        grid = int(round(math.sqrt(N)))
        if grid * grid != N:
            raise ValueError(f'{N} key tokens are not a square grid')
        with self._grad_ctx():
            Kn = None if self.cross_image is not None else self._unit(X_key)
        omega = omega_from_footprint(F_hat, N, alpha=self.alpha, mode=self.omega, thr=self.hard_thr, C=Cn,
                                     device=X_key.device)
        result = dict(Kn=Kn, omega=omega, kinds=kinds, C=Cn, N=N, grid=grid)
        if self.cross_image is not None:
            result['raw'] = X_key.detach()
        return result

    def correspond(self, X_cur: torch.Tensor, keys: dict) -> Dict[str, torch.Tensor]:
        """X_cur (B, N_c, d_feat) frozen current tokens (N_c = N_k: the same corr grid) -> corr_stats dict."""
        if int(X_cur.shape[1]) != int(keys['N']):
            raise ValueError(f'current tokens {int(X_cur.shape[1])} != key tokens {keys["N"]} (one corr grid)')
        if self.cross_image is not None:
            if 'context' not in keys:
                raise ValueError('action_cross needs the candidate semantic chunk context')
            rows = []
            # Checkpoint the entire pair, including both cross-attention directions.
            # Avoid storing B*C*196*768 adapted features or B*C*196*196 scores.
            def pair_q(current, key, context, omega):
                x, y = self.cross_image(current, key[None].expand_as(current),
                                        context[None].expand(len(current), -1))
                with torch.autocast(device_type=x.device.type, enabled=False):
                    x = F.normalize(x.float(), dim=-1, eps=EPS)
                    y = F.normalize(y.float(), dim=-1, eps=EPS)
                    scores = torch.bmm(x, y.transpose(1, 2)) / self.tau
                    return (scores.softmax(-2) * scores.softmax(-1) * omega[None, None]).sum(-1)
            for key, context, omega in zip(keys['raw'], keys['context'], keys['omega']):
                args = (X_cur.detach(), key, context, omega)
                rows.append(torch.utils.checkpoint.checkpoint(pair_q, *args, use_reentrant=False)
                            if torch.is_grad_enabled() else pair_q(*args))
            q = torch.stack(rows, dim=1) if rows else X_cur.new_zeros(len(X_cur), 0, keys['N'])
            return corr_stats(q, self.centres(keys['grid']), keys['grid'])
        with self._grad_ctx():
            Qn = self._unit(X_cur)
            q = dual_softmax_q(Qn, keys['Kn'], keys['omega'], self.tau,
                               checkpoint=self.adapter is not None and torch.is_grad_enabled())
            return corr_stats(q, self.centres(keys['grid']), keys['grid'])

    def readout(self, st: Dict[str, torch.Tensor], kinds: torch.Tensor, g: Optional[torch.Tensor],
                e: Optional[torch.Tensor] = None, e_valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        """r_c = MLP_r([Fourier_8(m_soft); Fourier_8(m_hard); kappa; H; heat49; one-hot(kind) (; g)
        (; v11.2 offset_features(m_soft, m_hard, e, e_valid))]) (B, C, D). e / e_valid are ignored without offset."""
        B, Cn = st['kappa'].shape
        oh = F.one_hot(kinds, self.n_kinds).float()[None].expand(B, -1, -1)
        parts = [fourier2d(st['m_soft']), fourier2d(st['m_hard']), st['kappa'].clamp(0.0, 1.0)[..., None],  # FABLE-REVIEW
                 st['H'][..., None], st['heat'], oh]                # kappa clamped as v11.0 (<= 1 by construction)
        if self.gate_input:
            parts.append(g.float()[None, :, None].expand(B, -1, 1))
        if self.offset:
            parts.append(offset_features(st['m_soft'], st['m_hard'], e, e_valid))
        x = torch.cat([t.float() for t in parts], -1)
        return self.mlp_r(x.to(self.mlp_r.fc1.weight.dtype))

    def forward(self, X_cur: torch.Tensor, keys: dict, g: Optional[torch.Tensor] = None,
                e: Optional[torch.Tensor] = None, e_valid: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        st = self.correspond(X_cur, keys)
        st['r'] = self.readout(st, keys['kinds'], g, e, e_valid)
        return st

    @staticmethod
    def aux_loss(q: torch.Tensor, kappa: torch.Tensor, target: torch.Tensor, valid: Optional[torch.Tensor] = None,
                 eps: float = CORR_LOSS_EPS) -> torch.Tensor:
        """Auxiliary correspondence loss (spec §2.9): q (B, C, N), kappa (B, C), target (B, C) long patch u* on the corr
        grid (-1 = no label), valid (B, C) bool or None -> mean over the labelled entries of -log(q_u* / kappa + eps);
        a graph-connected 0 without any label (numpy twin keyframes.aux_loss_np)."""
        t = target.to(device=q.device, dtype=torch.long)
        ok = t >= 0
        if valid is not None:
            ok = ok & valid.to(device=q.device, dtype=torch.bool)
        if not bool(ok.any()):
            return q.sum() * 0.0
        with torch.autocast(device_type=q.device.type, enabled=False):
            qt = q.float().gather(-1, t.clamp_min(0)[..., None])[..., 0]
            pt = qt / kappa.float().clamp_min(EPS)
            return -torch.log(pt[ok] + float(eps)).mean()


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
        self.corr_mode = cfg['corr']
        self.v110 = self.corr_mode == 'learned'              # corr: learned = the v11.0 readout, unchanged
        self.tokenizer = KeyFrameTokenizer(d_feat, dm, footprint=self.footprint)
        self.gate = (CandidateGate(d_feat, bias0=float(cfg['cand_gate_bias0'])) if C.cand_gate_enabled(cfg)
                     else None)
        rope = (TaskCoordRoPE(dm // H, int(cfg['matcher_d_rope']), float(cfg['rope_period_min']),
                              float(cfg['rope_period_max'])) if cfg['matcher_rope'] == 'on' else None)
        self.matcher = Matcher(int(cfg['matcher_layers']), dm, H, rope, dropout)
        # matcher_init zero_residual (spec §2.9): no random draw, so every module built after it initialises as before
        self.n_zero_residual = zero_residual_(self.matcher) if cfg['matcher_init'] == 'zero_residual' else 0
        self.readout = (DualSoftmaxReadout(self.d_model, tau0=float(cfg['dual_softmax_tau']),
                                           alpha0=float(cfg['footprint_alpha0']), beta0=float(cfg['footprint_beta0']),
                                           footprint=self.footprint) if (self.explicit and self.v110) else None)
        # v11.1: built where the v11.0 readout was (corr: learned keeps v11.0's construction order and RNG draws)
        self.corr = (Correspondence(d_feat, self.d_model, mode=self.corr_mode, tau=float(cfg['corr_tau']),
                                    # footprint_prior off: alpha 0 (and no footprint passed): uniform omega  # FABLE-REVIEW
                                    alpha=float(cfg['corr_alpha']) if self.footprint else 0.0, omega=cfg['corr_omega'],
                                    hard_thr=float(cfg['corr_hard_thr']),
                                    gate_input=cfg['readout_gate_input'] == 'on', heads=H,
                                    offset=cfg.get('readout_offset', 'off') == 'on')         # v11.2 (spec §2.10 (a))
                     if (self.explicit and not self.v110) else None)
        self.perceiver = PerceiverReadout(int(cfg['perceiver_queries']), int(cfg['perceiver_layers']), self.d_model,
                                          dm, heads=perceiver_heads, dropout=dropout)
        # v11.3 (brief M4): a plain attribute (no module / parameter / buffer: the state dict is the v11.2 one)
        self.z_source = C.z_source(cfg)
        if self.z_source not in ('current', 'prompt', 'off'):
            raise ValueError(f'z_source must be current | prompt | off, got {self.z_source!r}')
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
        self.history_reader = None
        if cfg.get('r_selection', 'hard') == 'short_history':
            from .history_r_reader import ShortHistoryRReader
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed((torch.initial_seed() + 0x485253) % (2 ** 63))
                self.history_reader = ShortHistoryRReader(cfg, self.d_model, d_feat)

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

    def corr_view(self, X, F_hat, kinds, cand, pos) -> dict:
        """One view of the v11.1 explicit path's prompt side (corr frozen / learned_aux): X (C_e, N, d_feat) frozen key
        tokens at corr_input, F_hat (C_e, N) max-normalised footprints or None (uniform omega: wrist, footprint_prior
        off), kinds (C_e,), cand (C_e,) candidate indices (into the prompt's candidate list), pos (C_e,) positions in the
        view's frame list (agentview: = cand; wrist: into the wrist frames) -> dict(keys (Correspondence.keys), kinds,
        cand, cand_t, pos, C, N)."""
        Ce, N = int(X.shape[0]), int(X.shape[1])
        dev = X.device
        out = dict(C=Ce, N=N, kinds=kinds, cand=np.asarray(cand, np.int64).reshape(-1),
                   pos=np.asarray(pos, np.int64).reshape(-1),
                   cand_t=torch.as_tensor(np.asarray(cand, np.int64).reshape(-1), device=dev, dtype=torch.long))
        if F_hat is not None and tuple(F_hat.shape) != (Ce, N):
            raise ValueError(f'footprints {tuple(F_hat.shape)} for {Ce} key frames of {N} tokens')
        out['keys'] = self.corr.keys(X, F_hat, kinds) if Ce > 0 else None
        if self.history_reader is not None:
            out['region'] = ((X.detach().float() * out['keys']['omega'][..., None]).sum(1)
                             if Ce else X.new_zeros((0, X.shape[-1])))
        return out

    def _corr_touch(self, ref: torch.Tensor) -> torch.Tensor:
        """0 x (sum of the trainable correspondence parameters): a view without explicit candidates keeps them in the
        graph (DDP)."""
        params = [p for p in self.corr.parameters() if p.requires_grad]
        if not params:
            return ref.new_zeros(())
        return sum(p.sum() for p in params).to(ref.dtype) * 0.0

    @staticmethod
    def _touch(module: nn.Module, ref: torch.Tensor) -> torch.Tensor:
        """0 x (sum of the trainable parameters of `module`) (the _corr_touch trick): an unused module stays in the graph
        with zero gradients (DDP without find_unused_parameters, BPP's Accelerator default)."""
        params = [p for p in module.parameters() if p.requires_grad]
        if not params:
            return ref.new_zeros(())
        return sum(p.sum() for p in params).to(ref.dtype) * 0.0

    def _z_blind(self, ctx: List[torch.Tensor], kctx: List[torch.Tensor]) -> torch.Tensor:
        """v11.3 z_source prompt | off -> Z (B, K_s, D) that never reads the current frame. ctx = the current matcher
        outputs Qp per view (only graph-attached here: 0 x their sum keeps the current-side matcher parameters and the
        candidate gate, whose log g is the cross-attention logit bias, in the graph), kctx = the key-frame tokens K'
        (1, C_v N_p, D_m) per view with key frames (prompt: agentview + wrist concatenated along the token axis -> ONE
        Perceiver pass, expanded to the B rows: the Perceiver is batch-independent here, so the gradient equals B identical
        passes'; train-time dropout draws one mask for all rows).                                      # FABLE-REVIEW"""
        ref = ctx[0]
        B, K_s = int(ref.shape[0]), int(self.perceiver.queries.shape[0])
        attach = sum(c.float().sum() for c in ctx).to(ref.dtype) * 0.0
        if self.z_source == 'prompt' and kctx:
            Z = self.perceiver(torch.cat([k.to(kctx[0].dtype) for k in kctx], 1))       # (1, K_s, D)
            return Z.expand(B, -1, -1) + attach.to(Z.dtype)
        # off (or a prompt without any key frame: nothing to read) -> exact zeros, the Perceiver attached by 0 x (its
        # parameters stay in the optimiser: AdamW weight decay shrinks them, they are never read)       # FABLE-REVIEW
        return ref.new_zeros(B, K_s, self.d_model) + attach + self._touch(self.perceiver, ref)

    def _corr_slots(self, kf: dict, v: int, key: str, cur_corr, B: int, ref: torch.Tensor, timed, ee=None,
                    history_state=None):
        """v11.1 explicit slots of view v: Correspondence on the frozen tokens at corr_input (cur_corr[key]) against the
        view's explicit key frames (kf['corr']['views'][v]); slots by select_explicit (kappa g per kind, the random
        summary kappa-weighted). v11.2 ee = (e (B, 2), e_valid (B,)) of the end effector (agentview only; None = no
        offset input / zeros under readout_offset). -> (slots (B, explicit_max, D), trace pieces)."""
        corr = kf.get('corr') or {}
        cv = (corr.get('views') or [None, None])[v]
        Xc = None if cur_corr is None else cur_corr.get(key)
        if cv is None or cv['C'] == 0 or Xc is None:
            slots = ref.new_zeros(B, self.n_slots, self.d_model) + self._corr_touch(ref)
            info = dict(corr_C=0 if cv is None else int(cv['C']), corr_pos=None if cv is None else cv['pos'])
            if self.history_reader is not None:
                slots = slots + self.history_reader.zero_touch().to(slots.dtype)
                if C.r_only(self.cfg):
                    info.update(valid=torch.zeros(B, self.n_slots, dtype=torch.bool, device=ref.device),
                                r_weights=torch.ones(B, self.n_slots, 1, dtype=torch.float32, device=ref.device),
                                r_candidate_ids=torch.empty(0, dtype=torch.long, device=ref.device),
                                r_order=torch.empty(0, dtype=torch.long, device=ref.device),
                                r_candidate_valid=torch.zeros(B, 0, dtype=torch.bool, device=ref.device))
            return slots, info
        g_v = None if C.r_only(self.cfg) else kf['g'][cv['cand_t']]
        e, e_valid = (None, None) if ee is None else ee
        with timed('corr'):
            out = self.corr(Xc, cv['keys'], g_v, e, e_valid)
            extra = {}
            if self.history_reader is None:
                slots, valid, chosen = select_explicit(cv['kinds'], out['kappa'], g_v, out['r'])
            else:
                if history_state is None:
                    raise ValueError('short_history R requires the current history state')
                slots, extra = self.history_reader.read_view(
                    history_state, kf['r_memory'][v], out['r'], out['kappa'], cv['kinds'], v)
                valid, chosen = extra.pop('valid'), extra.pop('chosen')
            # every correspondence parameter stays in the graph even when no slot selects a candidate (DDP)
            if self.history_reader is None:
                slots = slots + out['r'].sum() * 0.0
            else:
                finite_r = out['r'].masked_fill(~torch.isfinite(out['r']), 0)
                slots = slots + (finite_r * 0.0).sum()
        return slots, dict(kappa=out['kappa'], m=out['m_soft'], m_hard=out['m_hard'], H=out['H'], q=out['q'],
                           heat=out['heat'], valid=valid, chosen=chosen, corr_pos=cv['pos'], corr_C=int(cv['C']),
                           **extra)

    # ------------------------------------------------------------------------------------------- current side
    def forward(self, kf: dict, cur: Dict[str, Optional[torch.Tensor]], p_t, *, want_weights: bool = False,
                timer=None, cur_corr: Optional[Dict[str, Optional[torch.Tensor]]] = None, ee=None,
                history_state=None) -> dict:
        """kf = the compiled prompt side (KSP11ObsEncoder._compile_keyframes): views [agentview, wrist] of prompt_view
        dicts + g (C,), wrist_idx (C_W,) candidate index of every wrist frame (+ corr: the corr_view dicts of the v11.1
        explicit path); cur = dict(A=(B, 196, d_feat), W=(B, 196, d_feat) or None) frozen Phi tokens of the current
        frames; p_t (B,) or None; cur_corr = dict(A=, W=) frozen tokens of the current frames at corr_input (v11.1);
        ee = (e (B, 2), e_valid (B,)) the end effector in the agentview corr coordinates (v11.2 readout_offset; the
        wrist view never gets it: its offset inputs are zeros + e_valid 0).                         # FABLE-REVIEW
        -> dict(Z (B, K_s, D) gated, R (B, 2 explicit_max, D) gated, per-view trace pieces). timer(name) = an optional
        context manager factory (the encoder's step-time profiler: 'matcher', 'readout', 'corr')."""
        timed = timer if timer is not None else (lambda name: contextlib.nullcontext())
        g1, g2 = self.gammas()
        views = []
        ctx = []
        kctx = []                                               # v11.3 z_source prompt: the key-frame tokens K' per view
        need = want_weights or (self.explicit and self.v110)    # v11.0: a_hat needs the last block's attention mass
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
            # the views of current (those with current tokens), each with its key frames             # FABLE-REVIEW
            if self.z_source == 'prompt' and pv['keys'] is not None and pv['C'] > 0:
                kf_tok = pv['keys']['final']                    # (C_v, N_p, D_m) after the last block (prompt-only)
                kctx.append(kf_tok.reshape(1, -1, kf_tok.shape[-1]))
            info = dict(C=pv['C'], N_p=pv['N_p'], mass=mass, kappa=None, m=None, valid=None, chosen=None)
            B = int(Qp.shape[0])
            if self.corr is not None:                           # v11.1 explicit path (corr frozen / learned_aux)
                slots, cinfo = self._corr_slots(kf, v, key, cur_corr, B, Qp, timed, ee=ee if v == 0 else None,
                                               history_state=history_state)
                info.update(cinfo)
            elif self.explicit and pv['C'] > 0:                 # v11.0 (corr: learned), unchanged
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
            if self.z_source == 'current':                      # v11.0 - v11.2, unchanged
                Z = self.perceiver(torch.cat([c.to(ctx[0].dtype) for c in ctx], 1))
            else:                                               # v11.3 prompt | off: Z blind to the current frame
                Z = self._z_blind(ctx, kctx)
        B = int(Z.shape[0])
        R = torch.cat([(views[v]['slots'] if views[v] is not None else Z.new_zeros(B, self.n_slots, self.d_model)
                        ).to(Z.dtype) for v in (0, 1)], 1)
        return dict(Z=g1.to(Z.dtype) * Z, R=g2.to(Z.dtype) * R, views=views, gammas=(g1, g2))


class ROnlyPathway(SlowPathway):
    """Independent Correspondence + history reader; no Z modules or candidate gate.

    Reuse only the explicit correspondence helpers; legacy modes retain their exact modules.
    """

    def __init__(self, cfg: dict, d_feat: int, d_model: int):
        nn.Module.__init__(self)
        self.cfg = dict(cfg)
        self.d_model = int(d_model)
        self.n_slots = int(cfg['explicit_max'])
        self.footprint = cfg['footprint_prior'] == 'on'
        self.z_source, self.readout = 'off', None
        self.corr = Correspondence(d_feat, d_model, mode=cfg['corr'], tau=float(cfg['corr_tau']),
                                  alpha=float(cfg['corr_alpha']) if self.footprint else 0.0,
                                  omega=cfg['corr_omega'], hard_thr=float(cfg['corr_hard_thr']),
                                  gate_input=False, heads=int(cfg['matcher_heads']),
                                  offset=cfg['readout_offset'] == 'on')
        from .history_r_reader import ShortHistoryRReader
        self.history_reader = ShortHistoryRReader(cfg, d_model, d_feat)

    def forward(self, kf, cur_corr, history_state, *, reference, timer=None, ee=None):
        timed = timer if timer is not None else (lambda name: contextlib.nullcontext())
        B = int(reference.shape[0])
        views = []
        for v, key in ((0, 'A'), (1, 'W')):
            slots, info = self._corr_slots(kf, v, key, cur_corr, B, reference, timed,
                                          ee=ee if v == 0 else None, history_state=history_state)
            views.append(dict(info, slots=slots, mass=None))
        R = torch.cat([view['slots'].to(reference.dtype) for view in views], dim=1)
        # Empty Z has zero width. These constants are trace metadata, not learned gates.
        return dict(Z=reference.new_zeros(B, 0, self.d_model), R=R, views=views,
                    gammas=(reference.new_zeros(()), reference.new_ones(())))


__all__ = ['ROnlyPathway', 'N_KINDS', 'OFFSET_DIM', 'fourier2d', 'offset_features', 'max_normalise', 'KeyFrameTokenizer', 'CandidateGate',
           'attention_mass',
           'MatcherBlock', 'Matcher', 'residual_outputs', 'zero_residual_',
           'select_explicit', 'DualSoftmaxReadout', 'omega_from_footprint', 'dual_softmax_q', 'corr_stats',
           'CorrAdapter', 'Correspondence', 'PerceiverReadout', 'SlowPathway']
