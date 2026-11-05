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
v12 (brief M6; docs/collaboration/design/v12_BD_analysis.md §3; both off = v11.3 exactly). gate_mode v12 (Part B): the
                    explicit slots by select_explicit_soft (per kind w = softmax(kappa g / gate_tau_sel), slot = sum_c
                    w_c g_c r_c: g on R's graph), the last candidate-gate layer small-normal (std GATE_INIT_STD, drawn from
                    a private generator: the global RNG stream and every later module's init are unchanged); the gate
                    target (gate_loss) is computed by the encoder. servo_residual on (Part D): ServoHead W (phi 22 ->
                    action_dim, zero weight and bias, built without a random draw) as SlowPathway.servo; the encoder
                    builds phi = servo_features(...) from the agentview explicit path and the end effector, the policy's
                    U-Net forward hook applies apply_servo_shift (epsilon: - coef(t) W phi, the implied x0 moves by W phi).
v13 (brief M7; docs/collaboration/design/v13_servo_design.md §3; every switch at its default = v12 exactly). kf_select
                    next (Part B): the explicit slots of both views by select_explicit_next (per kind the candidate next
                    along p_t: next_choice; one-hot, g not used). servo_version v13 (Part D): ServoHead13 (phi 6 -> 32 ->
                    action_dim, zero last layer, first layer from a private generator) as SlowPathway.servo13 instead of
                    ServoHead; _corr_slots hands the encoder the agentview's next-selection candidates (chosen_next), the
                    encoder picks the active one by the gripper phase (servo_active) and builds phi = servo_features_v13;
                    the hook / apply_servo_shift are unchanged. The explicit path is also built with explicit_readout off
                    when the v13 servo reads it (R stays 0: a_2 = 0). matcher off (Part C): prompt_view skips the key-side
                    tokenizer and Matcher.encode_keys, forward skips the matcher (Qp := the tokenizer query Q) and keeps the
                    matcher / tokenizer / gate parameters in the graph by 0 x (_matcher_off_touch; needs z_source off).
                    servo_apply input (Fable 2026-10-30): servo_input_shift = the U-Net input x_t - sqrt(abar_t) s for the
                    policy's forward PRE-hook (residual diffusion; apply_servo_shift is not used in that mode).
v14 (brief M10; every default = v13 exactly). servo_version v14: ServoHead14 (phi 5 -> 32 -> n_out, zero last layer, a
                    private-generator first layer, one rotation theta) as SlowPathway.servo14; the agentview next pointer
                    and the explicit-path build as v13 (servo_gated); the geometry the encoder runs per call: corr_to_px
                    (m_soft -> the camera frame's pixel), backproject_plane (-> the world point on the plane Z = z, the 2 x 2
                    system in float64), servo_features_v14 (phi, the direction u, dist, dz), servo_shift_v14 (g R(theta) u
                    on the servo dims, times the action normaliser's scale; zero elsewhere).
v14 servo_point (brief M12; default soft = M11's v14 exactly). corr_point: the point of a candidate's correspondence the
                    servo back-projects - soft (m_soft), hard (the argmax patch centre), local3 / local5 (the p-weighted
                    mean over the 3 x 3 / 5 x 5 window around the argmax), prior5 (local5 with the argmax and the window
                    inside a disc around the prompt's own key-state point projected into the current corr frame).
v15 (brief M13; every default = M12's v14 exactly). where_cond on: where_features_v15 (the active key state's metric
                    geometry, 10 entries: its relocation X - P_a, the remaining vector X - ee, their lengths, kappa,
                    valid, closed) and SlowPathway.where = Linear(WHERE_DIM, cond_width) with zero weight and bias (built
                    last, skip_init: no random draw) - the encoder adds its output to the U-Net global cond. servo_shift
                    off: no ServoHead14 (servo14 None). servo_dir delta: servo_features_v14(origin=P_a) - the direction
                    (X - P_a)_xy, phi + min(|X - P_a|_xy, 0.6) (ServoHead14 phi_dim SERVO15_PHI_DIM = 6).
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
SERVO_PHI_DIM = KF.SERVO_PHI_DIM                 # v12 Part D: 4 kinds x [dx, dy, |d|, kappa, valid] + frac(p_t) + e_valid
GATE_INIT_STD = 0.01                             # v12 Part B: std of the last gate layer's weight (brief M6)
GATE_SEED_SALT = 0x6A7E12                        # v12: private generator seed = torch.initial_seed() + salt  # FABLE-REVIEW
SERVO13_PHI_DIM = KF.SERVO13_PHI_DIM             # v13 Part D: [u_x, u_y, |d|, kappa, valid, grip_closed]
SERVO13_HIDDEN = KF.SERVO13_HIDDEN               # v13: the servo head's hidden width
SERVO13_SEED_SALT = 0x5E4D13                     # v13: private generator of the servo head's first layer  # FABLE-REVIEW
SERVO14_PHI_DIM = KF.SERVO14_PHI_DIM             # v14: [min(dist, 0.6), clamp(dz, +-0.6), kappa_a, valid, grip_closed]
SERVO14_SEED_SALT = 0x5E4D14                     # v14: private generator of the gain head's first layer   # FABLE-REVIEW
SERVO15_PHI_DIM = KF.SERVO15_PHI_DIM             # v15 servo_dir delta: the v14 phi + min(|X - P_a|_xy, 0.6)
WHERE_DIM = KF.WHERE_DIM                         # v15 where_cond: the width of where_features_v15 (10)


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


def select_explicit_soft(kinds: torch.Tensor, kappa: torch.Tensor, g: torch.Tensor, r: torch.Tensor, tau: float):
    """v12 Part B (numpy twin keyframes.select_explicit_soft_np): for each explicit kind w_c = softmax over the kind's
    candidates of kappa_c g_c / tau and slot = sum_c w_c g_c r_c (differentiable in g and, under learned_aux, in kappa;
    the g factor gives dL / dg != 0 whenever R is used); chosen = the argmax (trace, as select_explicit); valid and the
    random summary slot as select_explicit. kinds (C,), kappa (B, C), g (C,), r (B, C, D) -> (slots (B, 5, D), valid
    (B, 5), chosen (B, 4), weights (B, 4, C) float32: w on the kind's candidates, 0 elsewhere / for an absent kind).
    The softmax runs in float32 with autocast off (kappa g / 0.1 in [0, 10]).                       # FABLE-REVIEW"""
    B, Cn, D = r.shape
    with torch.autocast(device_type=r.device.type, enabled=False):
        score = kappa.float() * g.float()[None]
        slots, valid, chosen, weights = [], [], [], []
        for k in EXPLICIT_IDX:
            idx = torch.nonzero(kinds == k).reshape(-1)
            Wk = score.new_zeros(B, Cn)
            if idx.numel() == 0:
                slots.append(r.new_zeros(B, D))
                valid.append(torch.zeros(B, dtype=torch.bool, device=r.device))
                chosen.append(torch.full((B,), -1, dtype=torch.long, device=r.device))
                weights.append(Wk)
                continue
            w = torch.softmax(score[:, idx] / float(tau), dim=1)                    # (B, n_k)
            wg = (w * g.float()[idx][None]).to(r.dtype)
            slots.append((wg[..., None] * r[:, idx]).sum(1))
            valid.append(torch.ones(B, dtype=torch.bool, device=r.device))
            chosen.append(idx[score[:, idx].argmax(1)])
            weights.append(Wk.index_copy(1, idx, w))
    idx = torch.nonzero(kinds == RANDOM_IDX).reshape(-1)                        # unchanged (select_explicit)
    if idx.numel():
        wr = kappa[:, idx].to(r.dtype)
        slots.append((wr[..., None] * r[:, idx]).sum(1) / (wr.sum(1, keepdim=True) + EPS))
        valid.append(torch.ones(B, dtype=torch.bool, device=r.device))
    else:
        slots.append(r.new_zeros(B, D))
        valid.append(torch.zeros(B, dtype=torch.bool, device=r.device))
    return torch.stack(slots, 1), torch.stack(valid, 1), torch.stack(chosen, 1), torch.stack(weights, 1)


def selection_weights(chosen: torch.Tensor, C: int) -> torch.Tensor:
    """One-hot selection weights (B, 4, C) float32 of the v11 argmax rule (numpy twin keyframes.selection_weights_np):
    chosen (B, 4), -1 = absent kind -> a zero row. No gradient (the argmax is not differentiable)."""
    ok = chosen >= 0
    oh = F.one_hot(chosen.clamp_min(0), max(int(C), 1)).float()[..., :int(C)]
    return oh * ok[..., None].float()


def gate_loss(g: torch.Tensor, kinds: torch.Tensor, p_c, p_t: torch.Tensor,
              radius: float = KF.GATE_TARGET_RADIUS) -> Dict[str, torch.Tensor]:
    """v12 Part B auxiliary gate target (numpy twin keyframes.gate_loss_np): g (C,) the candidate gates of the prompt (per
    prompt, graph-attached), kinds (C,), p_c (C,) the candidates' world coordinates (k + rho: the RoPE coordinate of the
    key side), p_t (B,) the world layer's progress of the current rows (same coordinates) -> dict(l_gate = mean over the
    explicit candidates x rows of BCE(g_c, y_bc), y_bc = |p_c - p_t| <= radius, y (B, C_ex), g_ex (C_ex,)). Float32 with
    autocast off (binary_cross_entropy is autocast-unsafe). No explicit candidate -> a graph-connected 0."""
    ex = torch.zeros_like(kinds, dtype=torch.bool)
    for k in EXPLICIT_IDX:
        ex = ex | (kinds == k)
    with torch.autocast(device_type=g.device.type, enabled=False):
        if not bool(ex.any()):
            z = g.float().sum() * 0.0
            return dict(l_gate=z, y=g.new_zeros(int(p_t.shape[0]), 0), g_ex=g.float()[:0])
        pc = torch.as_tensor(np.asarray(p_c, np.float64), device=g.device, dtype=torch.float32).reshape(-1)[ex]
        pt = torch.as_tensor(p_t, device=g.device).float().reshape(-1)
        y = ((pc[None, :] - pt[:, None]).abs() <= float(radius)).float()             # (B, C_ex)
        g_ex = g.float()[ex]
        l = F.binary_cross_entropy(g_ex[None].expand_as(y), y)
    return dict(l_gate=l, y=y, g_ex=g_ex)


def servo_features(sel_w: torch.Tensor, kappa: torch.Tensor, m_soft: torch.Tensor, e: Optional[torch.Tensor] = None,
                   e_valid: Optional[torch.Tensor] = None, p_t=None) -> torch.Tensor:
    """v12 Part D phi (B, SERVO_PHI_DIM) float32 (numpy twin keyframes.servo_features_np): sel_w (B, 4, C_e) the selection
    weights of the agentview explicit candidates (soft under gate_mode v12, one-hot argmax under v11), kappa (B, C_e),
    m_soft (B, C_e, 2), e (B, 2) / e_valid (B,) the end effector in the corr coordinates (readout_offset's), p_t (B,) or
    None. Per kind [m_k - e; |m_k - e|; kappa_k; valid_k] (m_k = sum_c w_kc m_c, kappa_k = sum_c w_kc kappa_c; valid_k =
    the kind has a candidate and e is valid, else the kind's 5 entries are 0), then [frac(p_t); e_valid]. An invalid e is
    zeroed before the difference (no NaN into the gradient); |d| has a safe gradient at d = 0. Not detached: under
    gate_mode v12 the action loss reaches g through w, under learned_aux the adapter through m / kappa.  # FABLE-REVIEW"""
    B, K = int(sel_w.shape[0]), int(sel_w.shape[1])
    dev = sel_w.device
    with torch.autocast(device_type=dev.type, enabled=False):
        if e is None:
            ok = torch.zeros(B, dtype=torch.bool, device=dev)
            e0 = torch.zeros(B, 2, device=dev)
        else:
            e = torch.as_tensor(e, device=dev).float().reshape(B, 2)
            ok = torch.isfinite(e).all(-1)
            if e_valid is not None:
                ok = ok & torch.as_tensor(e_valid, device=dev).bool().reshape(B)
            e0 = torch.where(ok[:, None], e, torch.zeros_like(e))
        parts = []
        if int(sel_w.shape[-1]) > 0:
            W = sel_w.float()
            mk = torch.einsum('bkc,bcd->bkd', W, m_soft.float())
            kk = torch.einsum('bkc,bc->bk', W, kappa.float())
            v = ((W.sum(-1) > 0) & ok[:, None]).float()                           # (B, K)
            d = (mk - e0[:, None]) * v[..., None]
            n = torch.sqrt((d * d).sum(-1, keepdim=True) + 1e-12) * v[..., None]   # safe gradient at d = 0
            parts.append(torch.cat([d, n, (kk * v)[..., None], v[..., None]], -1).reshape(B, K * KF.SERVO_PER_KIND))
        else:
            parts.append(torch.zeros(B, K * KF.SERVO_PER_KIND, device=dev))
        if p_t is None:
            fr = torch.zeros(B, 1, device=dev)
        else:
            pt = torch.as_tensor(p_t, device=dev).float().reshape(B, 1)
            fr = pt - torch.floor(pt)
        parts += [fr, ok.float()[:, None]]
        return torch.cat(parts, -1)


class ServoHead(nn.Module):
    """v12 Part D: s = W phi + b (phi_dim -> action_dim), weight and bias zero at init (P7: the shift is exactly 0 at
    step 0) and built WITHOUT a random draw (skip_init), so every module constructed after it initialises as with
    servo_residual off. State-dict keys: W.weight, W.bias (under ksp11_slow.servo). In the encoder's optimiser groups W.weight
    is a decayed matrix (as every ksp11 Linear weight), W.bias undecayed.                             # FABLE-REVIEW"""

    def __init__(self, phi_dim: int, action_dim: int):
        super().__init__()
        self.phi_dim, self.action_dim = int(phi_dim), int(action_dim)
        self.W = torch.nn.utils.skip_init(nn.Linear, self.phi_dim, self.action_dim)
        with torch.no_grad():
            self.W.weight.zero_()
            self.W.bias.zero_()

    def forward(self, phi: torch.Tensor) -> torch.Tensor:
        """phi (B, phi_dim) -> s (B, action_dim) float32 (autocast off: the shift is added to the action block in fp32)."""
        with torch.autocast(device_type=phi.device.type, enabled=False):
            return F.linear(phi.float(), self.W.weight.float(), self.W.bias.float())


def servo_coef(alphas_cumprod: torch.Tensor, t, n: int, device) -> torch.Tensor:
    """sqrt(abar_t) / sqrt(1 - abar_t) (n,) float32 for the timesteps t ((n,) tensor, a 0-dim tensor / int for every row:
    the denoising loop's t) from the scheduler's alphas_cumprod (numpy twin keyframes.servo_coef_np); computed in float64
    on `device` (no host sync)."""
    ac = torch.as_tensor(alphas_cumprod).to(device=device, dtype=torch.float64)
    tt = torch.as_tensor(t, device=device).long().reshape(-1)
    a = ac[tt]
    c = (a.sqrt() / (1.0 - a).sqrt()).float()
    if c.numel() == 1:
        c = c.expand(int(n))
    if c.numel() != int(n):
        raise ValueError(f'servo: {c.numel()} timesteps for {n} rows')
    return c


def apply_servo_shift(output: torch.Tensor, t, shift: torch.Tensor, alphas_cumprod, prediction_type: str) -> torch.Tensor:
    """v12 Part D: the U-Net output (B, T, A) with the servo shift s (B_s, A) (B = r B_s: train_diffusion_n_samples repeats
    the rows, repeat_interleave as the cond) applied to the implied clean action block, constant over the horizon:
    epsilon -> output - coef(t) s (x0 = (x_t - sqrt(1 - abar) eps) / sqrt(abar) moves by exactly +s); sample ->
    output + s. Returned in float32 (a bf16 U-Net output would round a small shift away).            # FABLE-REVIEW"""
    B = int(output.shape[0])
    s = shift.float().to(output.device)
    if int(s.shape[0]) != B:
        if int(s.shape[0]) == 0 or B % int(s.shape[0]):
            raise ValueError(f'servo: a shift of {int(s.shape[0])} rows for a U-Net batch of {B}')
        s = torch.repeat_interleave(s, B // int(s.shape[0]), dim=0)
    if int(s.shape[-1]) != int(output.shape[-1]):
        raise ValueError(f'servo: shift dim {int(s.shape[-1])} != action dim {int(output.shape[-1])}')
    if prediction_type == 'epsilon':
        c = servo_coef(alphas_cumprod, t, B, output.device)
        return output.float() - c[:, None, None] * s[:, None, :]
    if prediction_type == 'sample':
        return output.float() + s[:, None, :]
    raise ValueError(f'servo_residual: unsupported prediction_type {prediction_type!r} (epsilon | sample)')


def servo_input_shift(sample: torch.Tensor, t, shift: torch.Tensor, alphas_cumprod) -> torch.Tensor:
    """v13 servo_apply input (Fable 2026-10-30, after M7's risk 1; numpy twin keyframes.servo_input_shift_np): the U-Net's
    input x_t (B, T, A) -> x_t - sqrt(abar_t) s, s (B_s, A) constant over the horizon (B = r B_s: rows repeated as the
    cond, repeat_interleave). With x_t = sqrt(abar_t) a + sqrt(1 - abar_t) eps this is sqrt(abar_t) (a - s) + sqrt(1 -
    abar_t) eps: the forward-diffused RESIDUAL of the same noise. The U-Net's epsilon output is used unchanged, so the
    scheduler's x0 = (x_t - sqrt(1 - abar_t) eps^) / sqrt(abar_t) is the residual's + s and a DDIM / DDPM step gives
    x_{t-1} = z_{t-1} + sqrt(abar_{t-1}) s (z = the same step on the residual): the chain stays on the residual one and
    ends at z_0 + s (abar = 1 at the end: DDIM set_alpha_to_one, DDPM). t: (B,) or one timestep for every row (the
    denoising loop). Computed in float32 (float64 kept), returned in the input's dtype; s = 0 returns the input's values
    exactly (P7). s keeps its graph: L_diff reaches the servo head through the U-Net's input.        # FABLE-REVIEW"""
    B = int(sample.shape[0])
    dt = torch.promote_types(sample.dtype, torch.float32)
    s = shift.to(device=sample.device, dtype=dt)
    if int(s.shape[0]) != B:
        if int(s.shape[0]) == 0 or B % int(s.shape[0]):
            raise ValueError(f'servo: a shift of {int(s.shape[0])} rows for a U-Net batch of {B}')
        s = torch.repeat_interleave(s, B // int(s.shape[0]), dim=0)
    if int(s.shape[-1]) != int(sample.shape[-1]):
        raise ValueError(f'servo: shift dim {int(s.shape[-1])} != action dim {int(sample.shape[-1])}')
    ac = torch.as_tensor(alphas_cumprod).to(device=sample.device, dtype=torch.float64)
    tt = torch.as_tensor(t, device=sample.device).long().reshape(-1)
    sq = ac[tt].sqrt().to(dt)
    if sq.numel() == 1:
        sq = sq.expand(B)
    if sq.numel() != B:
        raise ValueError(f'servo: {sq.numel()} timesteps for {B} rows')
    return (sample.to(dt) - sq[:, None, None] * s[:, None, :]).to(sample.dtype)


# ------------------------------------------------------------------------------------------------ v13 (brief M7)
def next_choice(kinds: torch.Tensor, kappa: torch.Tensor, p_c, p_t, tol: float = KF.NEXT_TOL) -> torch.Tensor:
    """v13 Part B kf_select next (numpy twin keyframes.select_next_np): per row and explicit kind the candidate NEXT along
    the world layer's progress - among the kind's candidates with p_c >= p_t - tol the smallest p_c (ties: the largest
    kappa), none ahead -> the largest p_c (the last of its kind; ties by kappa), no p_t (None or a non-finite row) -> the
    largest kappa. kinds (C,), kappa (B, C), p_c (C,) numpy / tensor (k + rho, the key side's RoPE coordinate), p_t (B,)
    tensor or None (loc['p_t_used'], the same coordinates) -> chosen (B, 4) long (-1 = kind absent). No gradient, no
    g; the coordinates compared in float64 (the twin's precision).                                  # FABLE-REVIEW"""
    B, Cn = int(kappa.shape[0]), int(kappa.shape[1])
    dev = kappa.device
    pc = (p_c.to(device=dev, dtype=torch.float64) if torch.is_tensor(p_c)
          else torch.as_tensor(np.asarray(p_c, np.float64), device=dev)).reshape(-1)
    if int(pc.numel()) != Cn or int(kinds.numel()) != Cn:
        raise ValueError(f'kf_select next: {int(kinds.numel())} kinds / {int(pc.numel())} p_c for kappa {tuple(kappa.shape)}')
    if p_t is None:
        pt = torch.full((B,), float('nan'), dtype=torch.float64, device=dev)
    else:
        pt = torch.as_tensor(p_t, device=dev).to(torch.float64).reshape(-1)
        if int(pt.numel()) != B:
            raise ValueError(f'kf_select next: {int(pt.numel())} p_t for {B} rows')
    has = torch.isfinite(pt)
    kap = kappa.detach().to(torch.float64)
    inf = torch.tensor(float('inf'), dtype=torch.float64, device=dev)
    out = []
    for k in EXPLICIT_IDX:
        idx = torch.nonzero(kinds == k).reshape(-1)
        if idx.numel() == 0:
            out.append(torch.full((B,), -1, dtype=torch.long, device=dev))
            continue
        pk = pc[idx]                                                       # (n,)
        ahead = pk[None, :] >= (pt[:, None] - float(tol))                  # (B, n); a NaN p_t -> False
        pmin = torch.where(ahead, pk[None, :].expand_as(ahead), inf).amin(1)
        tie_ahead = ahead & (pk[None, :] == pmin[:, None])
        tie_last = (pk == pk.max())[None, :].expand_as(ahead)
        tie = torch.where((has & ahead.any(1))[:, None], tie_ahead,
                          torch.where(has[:, None], tie_last, torch.ones_like(ahead)))
        out.append(idx[torch.where(tie, kap[:, idx], -inf).argmax(1)])
    return torch.stack(out, 1)


def select_explicit_next(kinds: torch.Tensor, kappa: torch.Tensor, p_c, p_t, r: torch.Tensor):
    """v13 Part B (kf_select next; numpy twin keyframes.select_explicit_next_np): the explicit slot of each kind = r of its
    next_choice candidate (one-hot: the gradient reaches that candidate's readout as under the argmax rule; g is not
    used), valid as select_explicit, the random summary slot unchanged. kinds (C,), kappa (B, C), p_c (C,), p_t (B,) or
    None, r (B, C, D) -> (slots (B, 5, D), valid (B, 5), chosen (B, 4), sel_w (B, 4, C) one-hot float32)."""
    B, Cn, D = r.shape
    rows = torch.arange(B, device=r.device)
    chosen = next_choice(kinds, kappa, p_c, p_t)
    slots, valid = [], []
    for j, k in enumerate(EXPLICIT_IDX):
        if not bool((kinds == k).any()):
            slots.append(r.new_zeros(B, D))
            valid.append(torch.zeros(B, dtype=torch.bool, device=r.device))
            continue
        slots.append(r[rows, chosen[:, j]])
        valid.append(torch.ones(B, dtype=torch.bool, device=r.device))
    idx = torch.nonzero(kinds == RANDOM_IDX).reshape(-1)                         # unchanged (select_explicit)
    if idx.numel():
        w = kappa[:, idx].to(r.dtype)
        slots.append((w[..., None] * r[:, idx]).sum(1) / (w.sum(1, keepdim=True) + EPS))
        valid.append(torch.ones(B, dtype=torch.bool, device=r.device))
    else:
        slots.append(r.new_zeros(B, D))
        valid.append(torch.zeros(B, dtype=torch.bool, device=r.device))
    return torch.stack(slots, 1), torch.stack(valid, 1), chosen, selection_weights(chosen, Cn)


def servo_active(chosen: torch.Tensor, closed: torch.Tensor) -> torch.Tensor:
    """v13 Part D (numpy twin keyframes.servo_active_np): chosen (B, 4) next-selection candidates per explicit kind,
    closed (B,) bool -> (B,) long, the candidate the servo acts on: open -> the next grasp, else the next transit_start;
    closed -> the next release, else the next transit_end; -1 = none."""
    col = {k: i for i, k in enumerate(KF.EXPLICIT_KINDS)}

    def first(a, b):
        return torch.where(chosen[:, col[a]] >= 0, chosen[:, col[a]], chosen[:, col[b]])
    cl = torch.as_tensor(closed, device=chosen.device).bool().reshape(-1)
    return torch.where(cl, first(*KF.SERVO_CLOSED_KINDS), first(*KF.SERVO_OPEN_KINDS))


def servo_features_v13(active: torch.Tensor, kappa: torch.Tensor, m_soft: torch.Tensor, e: Optional[torch.Tensor] = None,
                       e_valid: Optional[torch.Tensor] = None, closed: Optional[torch.Tensor] = None) -> torch.Tensor:
    """v13 Part D phi (B, 6) float32 (numpy twin keyframes.servo_features_v13_np): active (B,) the servo's candidate
    (index into the agentview explicit candidates, -1 none), kappa (B, C_e), m_soft (B, C_e, 2), e (B, 2) / e_valid (B,)
    the end effector in the corr coordinates, closed (B,) -> [u (2), |d| (1), kappa_a (1), valid (1), grip_closed (1)],
    d = m_soft[b, a] - e[b], u = d / sqrt(|d|^2 + SERVO_UNIT_EPS^2) (bounded gradient at d = 0), |d| = sqrt(|d|^2 +
    1e-12) (v12's safe norm). valid = a >= 0 and e valid; an invalid row: the first 5 entries 0 (grip_closed kept); an
    invalid e is zeroed before the difference (no NaN into the gradient). Not detached: under learned_aux L_servo and
    the diffusion loss reach the adapter through m_soft / kappa of the active candidate.            # FABLE-REVIEW"""
    B = int(active.shape[0])
    dev = active.device
    with torch.autocast(device_type=dev.type, enabled=False):
        if e is None:
            ok = torch.zeros(B, dtype=torch.bool, device=dev)
            e0 = torch.zeros(B, 2, device=dev)
        else:
            e = torch.as_tensor(e, device=dev).float().reshape(B, 2)
            ok = torch.isfinite(e).all(-1)
            if e_valid is not None:
                ok = ok & torch.as_tensor(e_valid, device=dev).bool().reshape(B)
            e0 = torch.where(ok[:, None], e, torch.zeros_like(e))
        cl = (torch.zeros(B, device=dev) if closed is None
              else torch.as_tensor(closed, device=dev).float().reshape(B))
        v = ((active >= 0) & ok).float()
        if int(m_soft.shape[1]) > 0:
            rows, a0 = torch.arange(B, device=dev), active.clamp_min(0)
            d = (m_soft.float()[rows, a0] - e0) * v[:, None]
            n2 = (d * d).sum(-1, keepdim=True)
            u = d / torch.sqrt(n2 + KF.SERVO_UNIT_EPS ** 2)
            n = torch.sqrt(n2 + 1e-12) * v[:, None]
            head = torch.cat([u, n, (kappa.float()[rows, a0] * v)[:, None], v[:, None]], -1)
        else:
            head = torch.zeros(B, 5, device=dev)
        return torch.cat([head, cl[:, None]], -1)


class ServoHead13(nn.Module):
    """v13 Part D: s = fc2(GELU(fc1 phi)) (phi 6 -> 32 -> action_dim) under ksp11_slow.servo13 (state-dict keys fc1.weight,
    fc1.bias, fc2.weight, fc2.bias; v12's servo.W.* do not exist under v13). fc2 (weight and bias) is zero at init (P7: s
    = 0 exactly at step 0, so the step-0 diffusion loss equals servo off); fc1 takes nn.Linear's default init (kaiming
    uniform a = sqrt(5): U(+-1 / sqrt(fan_in)) for the weight and the bias) drawn from a PRIVATE generator (seed =
    torch.initial_seed() + SERVO13_SEED_SALT; both built by skip_init): the global RNG stream - every module built after
    it, the U-Net included - is unchanged. A non-zero fc1 is needed: with both layers zero no gradient ever moves either.
    In the encoder's optimiser groups both weights are decayed matrices, the biases undecayed.          # FABLE-REVIEW"""

    def __init__(self, phi_dim: int, action_dim: int, hidden: int = SERVO13_HIDDEN):
        super().__init__()
        self.phi_dim, self.action_dim, self.hidden = int(phi_dim), int(action_dim), int(hidden)
        self.fc1 = torch.nn.utils.skip_init(nn.Linear, self.phi_dim, self.hidden)
        self.fc2 = torch.nn.utils.skip_init(nn.Linear, self.hidden, self.action_dim)
        gen = torch.Generator().manual_seed((int(torch.initial_seed()) + SERVO13_SEED_SALT) % (2 ** 63))
        bound = 1.0 / math.sqrt(self.phi_dim)
        with torch.no_grad():
            self.fc1.weight.copy_((torch.rand(tuple(self.fc1.weight.shape), generator=gen) * 2.0 - 1.0) * bound)
            self.fc1.bias.copy_((torch.rand(tuple(self.fc1.bias.shape), generator=gen) * 2.0 - 1.0) * bound)
            self.fc2.weight.zero_()
            self.fc2.bias.zero_()

    def forward(self, phi: torch.Tensor) -> torch.Tensor:
        """phi (B, phi_dim) -> s (B, action_dim) float32 (autocast off, as ServoHead)."""
        with torch.autocast(device_type=phi.device.type, enabled=False):
            h = F.gelu(F.linear(phi.float(), self.fc1.weight.float(), self.fc1.bias.float()))
            return F.linear(h, self.fc2.weight.float(), self.fc2.bias.float())


# ------------------------------------------------------------------------------------------------ v14 (brief M10)
def corr_to_px(m: torch.Tensor, *, side: int, off: int, src: int, model: int) -> torch.Tensor:
    """v14 (torch twin of spatial.corr_to_px, the exact inverse of spatial.ee_coords): normalised corr coordinates m (...,
    2) -> the pixel (..., 2) float64 of the upright `src` frame, px = (m side + off) src / model with (side, off) =
    spatial.center_crop_box(model, crop_size=corr_crop). Differentiable (the graph through m_soft is kept)."""
    return (m.to(torch.float64) * float(side) + float(off)) * (float(src) / float(model))


def backproject_plane(px: torch.Tensor, z, P, ref: Optional[torch.Tensor] = None, *,
                      max_dist: float = KF.SERVO14_MAX_DIST, det_eps: float = KF.SERVO14_DET_EPS):
    """v14 (torch twin of keyframes.backproject_np = spatial.backproject_plane): px (B, 2) pixels of the camera P's upright
    frame (the graph to m_soft kept), z (B,) plane heights (data), P (4, 4) / (3, 4) numpy or tensor, ref (B, 3) or None
    (the end effector: farther than max_dist -> invalid) -> (X (B, 3) float64 on the plane Z = z, valid (B,) bool). The
    2 x 2 system by Cramer's rule in float64 (autocast off). Invalid rows (a non-finite pixel / height, |det| < det_eps,
    behind the camera, too far, a non-finite ref) are 0 - not NaN - and the singular rows divide by 1, so no inf / NaN
    ever enters the backward pass.                                                                    # FABLE-REVIEW"""
    dev = px.device
    B = int(px.shape[0])
    with torch.autocast(device_type=dev.type, enabled=False):
        p = px.to(torch.float64).reshape(B, 2)
        M = (P.to(device=dev, dtype=torch.float64) if torch.is_tensor(P)
             else torch.as_tensor(np.asarray(P, np.float64), device=dev))
        if tuple(M.shape) not in ((4, 4), (3, 4)):
            raise ValueError(f'camera matrix must be (4, 4) or (3, 4), got {tuple(M.shape)}')
        zz = torch.as_tensor(z, device=dev).to(torch.float64).reshape(-1)
        if int(zz.numel()) == 1:
            zz = zz.expand(B)
        ok = torch.isfinite(p).all(-1) & torch.isfinite(zz)
        p = torch.where(ok[:, None], p, torch.zeros_like(p))
        zz = torch.where(ok, zz, torch.zeros_like(zz))
        r0, r1, r2 = M[0], M[1], M[2]
        u, v = p[:, 0], p[:, 1]
        a11, a12 = r0[0] - u * r2[0], r0[1] - u * r2[1]
        a21, a22 = r1[0] - v * r2[0], r1[1] - v * r2[1]
        b1 = u * (r2[2] * zz + r2[3]) - (r0[2] * zz + r0[3])
        b2 = v * (r2[2] * zz + r2[3]) - (r1[2] * zz + r1[3])
        det = a11 * a22 - a12 * a21
        ok = ok & (det.abs() >= float(det_eps))
        det = torch.where(ok, det, torch.ones_like(det))
        X = torch.stack([(b1 * a22 - a12 * b2) / det, (a11 * b2 - b1 * a21) / det, zz], -1)
        with torch.no_grad():
            ok = ok & ((r2[0] * X[:, 0] + r2[1] * X[:, 1] + r2[2] * zz + r2[3]) > 0)
            if ref is not None:
                r = torch.as_tensor(ref, device=dev).to(torch.float64).reshape(B, 3)
                rok = torch.isfinite(r).all(-1)
                r = torch.where(rok[:, None], r, torch.zeros_like(r))
                ok = ok & rok & ((X - r).norm(dim=-1) <= float(max_dist))
        return torch.where(ok[:, None], X, torch.zeros_like(X)), ok


def _norm_exact(n2: torch.Tensor) -> torch.Tensor:
    """v15: sqrt(n2) of a squared norm, exact (no epsilon), 0 at 0 with a ZERO gradient there (the double-where: sqrt is
    never evaluated at 0, so no inf / NaN in the backward pass); |d sqrt(|v|^2) / dv| = 1 elsewhere (numpy twin
    keyframes.norm_exact_np)."""
    pos = n2 > 0
    return torch.where(pos, torch.sqrt(torch.where(pos, n2, torch.ones_like(n2))), torch.zeros_like(n2))


def servo_features_v14(X_target: torch.Tensor, ee: torch.Tensor, kappa_a: torch.Tensor, valid: torch.Tensor,
                       closed: Optional[torch.Tensor] = None, *, origin: Optional[torch.Tensor] = None
                       ) -> Dict[str, torch.Tensor]:
    """v14 phi (numpy twin keyframes.servo_features_v14_np): X_target (B, 3) the target point (world, m; the graph to
    m_soft kept), ee (B, 3) the RAW proprioceptive end effector (data), kappa_a (B,) the active candidate's kappa (not
    detached), valid (B,), closed (B,) or None -> dict(phi (B, 5) float32 = [min(dist, 0.6), clamp(dz, -0.6, 0.6),
    kappa_a, valid, grip_closed], u (B, 2), dist (B,), dz (B,) float32, valid (B,) bool). d = X_target - ee in float64,
    dist = sqrt(|d_xy|^2 + 1e-12), u = d_xy / sqrt(|d_xy|^2 + SERVO_UNIT_EPS^2) (bounded gradient at the target), dz =
    d_z; a row that is not valid (or non-finite) has phi [0, 0, 0, 0, grip_closed], u = 0, dist = dz = 0 (both terms zeroed
    BEFORE the difference: no NaN into the gradient).
    v15 servo_dir delta (brief M13): origin = P_a (B, 3) (the active key state's prompt point, data; None = the v14 ops
    exactly, nothing else computed) switches the DIRECTION source: delta = (X - P_a)_xy (zeroed before the difference on
    the rows not valid / with a non-finite P_a), u = delta / sqrt(|delta|^2 + SERVO_UNIT_EPS^2) (goal's bounded unit) and
    0 on the rows with |delta|^2 < SERVO15_DELTA_EPS^2 (no relocation: invalid for the SHIFT only - valid_shift; valid
    keeps the target's validity); dist / dz unchanged (X - ee: the phase features); phi (B, 6) = the 5 entries +
    min(|delta|, SERVO14_DIST_CAP) (exact norm, _norm_exact). + delta (B, 2) / delta_norm (B,) float32, valid_shift (B,)
    bool. The graph runs to X as goal's (the correspondence); P_a is data.                          # FABLE-REVIEW"""
    dev = X_target.device
    B = int(X_target.shape[0])
    with torch.autocast(device_type=dev.type, enabled=False):
        X = X_target.to(torch.float64).reshape(B, 3)
        e = torch.as_tensor(ee, device=dev).to(torch.float64).reshape(B, 3)
        v = (torch.as_tensor(valid, device=dev).bool().reshape(B) & torch.isfinite(X).all(-1)
             & torch.isfinite(e).all(-1))
        vf = v.to(torch.float64)
        d = (torch.where(v[:, None], X, torch.zeros_like(X)) - torch.where(v[:, None], e, torch.zeros_like(e))) * vf[:, None]
        n2 = (d[:, :2] * d[:, :2]).sum(-1)
        dist = torch.sqrt(n2 + 1e-12) * vf
        u = d[:, :2] / torch.sqrt(n2 + KF.SERVO_UNIT_EPS ** 2)[:, None]
        dz = d[:, 2]
        cl = (torch.zeros(B, device=dev, dtype=torch.float64) if closed is None
              else torch.as_tensor(closed, device=dev).to(torch.float64).reshape(B))
        kap = kappa_a.to(torch.float64).reshape(B) * vf
        phi = torch.stack([dist.clamp(max=KF.SERVO14_DIST_CAP), dz.clamp(-KF.SERVO14_DZ_CAP, KF.SERVO14_DZ_CAP), kap,
                           vf, cl], -1)
        if origin is None:                                                    # v14 (servo_dir goal) exactly
            return dict(phi=phi.float(), u=u.float(), dist=dist.float(), dz=dz.float(), valid=v)
        o = torch.as_tensor(origin, device=dev).to(torch.float64).reshape(B, 3)
        vo = v & torch.isfinite(o).all(-1)
        dl = ((torch.where(vo[:, None], X, torch.zeros_like(X)) - torch.where(vo[:, None], o, torch.zeros_like(o)))[:, :2]
              * vo.to(torch.float64)[:, None])
        nd2 = (dl * dl).sum(-1)
        nz = vo & (nd2.detach() >= KF.SERVO15_DELTA_EPS ** 2)
        ud = dl / torch.sqrt(nd2 + KF.SERVO_UNIT_EPS ** 2)[:, None] * nz.to(torch.float64)[:, None]
        dn = _norm_exact(nd2)
        phi = torch.cat([phi, dn.clamp(max=KF.SERVO14_DIST_CAP)[:, None]], -1)
        return dict(phi=phi.float(), u=ud.float(), dist=dist.float(), dz=dz.float(), valid=v, valid_shift=nz,
                    delta=dl.float(), delta_norm=dn.float())


def where_features_v15(X_target: torch.Tensor, P_a: torch.Tensor, ee: torch.Tensor, kappa_a: torch.Tensor,
                       valid: torch.Tensor, closed: Optional[torch.Tensor] = None) -> torch.Tensor:
    """v15 where_cond (brief M13; numpy twin keyframes.where_features_v15_np): the metric geometry of the active key state
    -> f (B, WHERE_DIM = 10) float32 = [dX_r, dY_r, dx, dy, dz, |d_r|_xy, dist_xy, kappa_a, valid, closed], d_r = X - P_a
    (the key state's relocation from the prompt demo's own point to the current back-projection, xy), d = X - ee (the
    remaining vector from the RAW proprioceptive end effector, xyz); every length clamped to +-WHERE_CLAMP (0.6 m; the two
    exact norms to [0, 0.6]) and divided by WHERE_SCALE (0.1 m); kappa_a / valid / closed as they are; an invalid row (or
    a non-finite X / P_a / ee: P_a is NaN without an active key state) all 0 except closed. float64 inside, autocast off;
    NaN-free forward and backward (torch.where before every difference, _norm_exact). The graph runs to X_target (the
    correspondence, through the back-projection) and kappa_a - neither detached: L_diff reaches them through
    ksp11_slow.where, as it reached them through the v14 shift; P_a and ee are data.                  # FABLE-REVIEW"""
    dev = X_target.device
    B = int(X_target.shape[0])
    with torch.autocast(device_type=dev.type, enabled=False):
        X = X_target.to(torch.float64).reshape(B, 3)
        Pa = torch.as_tensor(P_a, device=dev).to(torch.float64).reshape(B, 3)
        e = torch.as_tensor(ee, device=dev).to(torch.float64).reshape(B, 3)
        v = (torch.as_tensor(valid, device=dev).bool().reshape(B) & torch.isfinite(X).all(-1)
             & torch.isfinite(Pa).all(-1) & torch.isfinite(e).all(-1))
        vf = v.to(torch.float64)
        Xv, Pv, ev = (torch.where(v[:, None], a, torch.zeros_like(a)) for a in (X, Pa, e))
        dr, d = (Xv - Pv)[:, :2], Xv - ev
        c = float(KF.WHERE_CLAMP)
        met = torch.cat([dr.clamp(-c, c), d.clamp(-c, c), _norm_exact((dr * dr).sum(-1)).clamp(max=c)[:, None],
                         _norm_exact((d[:, :2] * d[:, :2]).sum(-1)).clamp(max=c)[:, None]], -1) / float(KF.WHERE_SCALE)
        cl = (torch.zeros(B, device=dev, dtype=torch.float64) if closed is None
              else torch.as_tensor(closed, device=dev).to(torch.float64).reshape(B))
        k = kappa_a.to(torch.float64).reshape(B)
        kap = torch.where(v, k, torch.zeros_like(k))
        return torch.cat([met * vf[:, None], kap[:, None], vf[:, None], cl[:, None]], -1).float()


class ServoHead14(nn.Module):
    """v14 gain head (brief M10) under ksp11_slow.servo14 (state-dict keys fc1.weight, fc1.bias, fc2.weight, fc2.bias,
    theta; v13's servo13.* / v12's servo.W.* do not exist under v14): g = fc2(GELU(fc1 phi)) (phi 5 -> 32 -> n_out:
    servo_dims xy 1 = [g], xyz 2 = [g, s_z_raw]). fc2 (weight and bias) zero at init (s = 0 exactly at step 0); fc1 =
    nn.Linear's default U(+-1 / sqrt(5)) from a PRIVATE generator (initial_seed + SERVO14_SEED_SALT; skip_init: the
    global RNG stream - every module built after it, the U-Net included - is unchanged), as ServoHead13. theta: ONE
    scalar (rad), zero-init, rotating u in the xy plane (rotate) - servo_rot learned: a parameter (0-dim: undecayed in
    the encoder's groups), off: a zero buffer (R = I exactly; the same state-dict keys).                # FABLE-REVIEW"""

    def __init__(self, n_out: int, hidden: int = KF.SERVO14_HIDDEN, rot: str = 'learned',
                 phi_dim: int = KF.SERVO14_PHI_DIM):
        super().__init__()
        if rot not in ('learned', 'off'):
            raise ValueError(f'servo_rot must be learned | off, got {rot!r}')
        self.phi_dim, self.n_out, self.hidden, self.rot = int(phi_dim), int(n_out), int(hidden), str(rot)
        self.fc1 = torch.nn.utils.skip_init(nn.Linear, self.phi_dim, self.hidden)
        self.fc2 = torch.nn.utils.skip_init(nn.Linear, self.hidden, self.n_out)
        gen = torch.Generator().manual_seed((int(torch.initial_seed()) + SERVO14_SEED_SALT) % (2 ** 63))
        bound = 1.0 / math.sqrt(self.phi_dim)
        with torch.no_grad():
            self.fc1.weight.copy_((torch.rand(tuple(self.fc1.weight.shape), generator=gen) * 2.0 - 1.0) * bound)
            self.fc1.bias.copy_((torch.rand(tuple(self.fc1.bias.shape), generator=gen) * 2.0 - 1.0) * bound)
            self.fc2.weight.zero_()
            self.fc2.bias.zero_()
        if self.rot == 'learned':
            self.theta = nn.Parameter(torch.zeros(()))
        else:
            self.register_buffer('theta', torch.zeros(()))

    def forward(self, phi: torch.Tensor) -> torch.Tensor:
        """phi (B, 5) -> the head's outputs (B, n_out) float32 (autocast off)."""
        with torch.autocast(device_type=phi.device.type, enabled=False):
            h = F.gelu(F.linear(phi.float(), self.fc1.weight.float(), self.fc1.bias.float()))
            return F.linear(h, self.fc2.weight.float(), self.fc2.bias.float())

    def rotate(self, u: torch.Tensor) -> torch.Tensor:
        """R(theta) u (B, 2) float32 (numpy twin keyframes.servo_rotate_np; theta = 0 -> u exactly)."""
        with torch.autocast(device_type=u.device.type, enabled=False):
            c, s = torch.cos(self.theta.float()), torch.sin(self.theta.float())
            u = u.float()
            return torch.stack([c * u[:, 0] - s * u[:, 1], s * u[:, 0] + c * u[:, 1]], -1)


def servo_shift_v14(g: torch.Tensor, u_rot: torch.Tensor, scale: Optional[torch.Tensor], valid: torch.Tensor,
                    dims: str, action_dim: int) -> torch.Tensor:
    """v14 (numpy twin keyframes.servo_shift_v14_np): the head's outputs g (B, n_out), u_rot (B, 2) = R(theta) u, scale
    (A,) the action normaliser's linear scale or None (1), valid (B,) -> s (B, action_dim) float32 in NORMALISED action
    units: s_xy = g_0 R(theta) u * scale[0:2] (RAW action units times the normaliser's scale: BPP's LinearNormalizer
    x_n = x scale + offset, so a raw shift moves the normalised action by shift x scale), xyz: s_z = g_1 scale[2];
    every other dim (rot6d 3-8, gripper 9) exactly 0 (not in the graph); invalid rows 0 (still in the graph)."""
    B, A = int(g.shape[0]), int(action_dim)
    if dims not in KF.SERVO_DIMS or A < len(KF.SERVO_DIMS[dims]):
        raise ValueError(f'servo_dims {dims!r} for action_dim {A}')
    if tuple(g.shape) != (B, KF.SERVO14_N_OUT[dims]):
        raise ValueError(f'servo_dims {dims!r} needs g (B, {KF.SERVO14_N_OUT[dims]}), got {tuple(g.shape)}')
    dev = g.device
    with torch.autocast(device_type=dev.type, enabled=False):
        sc = (torch.ones(A, device=dev) if scale is None
              else torch.as_tensor(scale, device=dev).float().reshape(-1))
        if int(sc.numel()) != A:
            raise ValueError(f'servo: an action scale of {int(sc.numel())} dims for action_dim {A}')
        cols = [g[:, :1].float() * u_rot.float() * sc[:2]]                          # dims 0-1
        if A > 2:
            cols.append(g[:, 1:2].float() * sc[2:3] if dims == 'xyz' else g.new_zeros(B, 1).float())   # dim 2
        if A > 3:
            cols.append(g.new_zeros(B, A - 3).float())                               # rot6d 3-8, gripper 9: never
        return torch.cat(cols, 1) * torch.as_tensor(valid, device=dev).float().reshape(B, 1)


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


def corr_point(q: torch.Tensor, centres: torch.Tensor, grid: int, rule: str, *, prior=None,
               prior_r: Optional[float] = None) -> Dict[str, torch.Tensor]:
    """v14 servo_point (brief M12; numpy twin keyframes.corr_point_np, same formulas and constants): q (B, C, N) (N =
    grid^2 row-major, patch u = r G + c), centres (N, 2) the patch centres x_u in the normalised corr coordinates [0, 1]^2
    (corr_stats' buffer), p = q / kappa.clamp_min(EPS) exactly as corr_stats -> dict(point (B, C, 2) float32, mass (B, C)
    the p-mass inside the window, idx (B, C) the window's centre patch (no gradient), prior_ok (B, C) bool):
      soft    point = sum_u p_u x_u - corr_stats' m_soft bit for bit (the same ops), mass = 1;
      hard    point = x[argmax q] (= m_hard, no gradient), mass = p at the argmax;
      local3 / local5   window W = |r - r*| <= k and |c - c*| <= k (k = KF.SERVO_POINT_K: 1 / 2; clipped at the borders)
              around the argmax (r*, c*); point = sum_W p_u x_u / sum_W p_u, mass = sum_W p_u. The index set is data (no
              gradient), the weights p carry it. A window mass <= EPS (kappa ~ 0) -> the argmax centre, mass 0 (torch.where
              over a clamped denominator: never NaN, never a NaN gradient);
      prior5  local5 with the argmax AND the window restricted to the patches whose centre lies within prior_r (None =
              KF.SERVO_PRIOR_R) of prior ((B, C, 2) or broadcastable, the corr coordinates; the disc test in float64); an
              empty disc (a non-finite prior, nothing within prior_r) -> local5 for that row, prior_ok False;
      p2p     (brief M15) local5 exactly: the caller passes p2p_q's single-query distribution as q (KF.SERVO_POINT_K).
    Autocast off, float32 (as corr_stats). Ties -> the first index (torch.argmax = np.argmax).        # FABLE-REVIEW"""
    if rule not in KF.SERVO_POINT_RULES:
        raise ValueError(f'servo_point must be one of {KF.SERVO_POINT_RULES}, got {rule!r}')
    dev = q.device
    with torch.autocast(device_type=dev.type, enabled=False):
        q = q.float()
        B, Cn, N = q.shape
        G = int(grid)
        if G < 1 or G * G != N:
            raise ValueError(f'{N} patches are not a {G} x {G} grid')
        x = centres.to(device=dev, dtype=torch.float32)
        if tuple(x.shape) != (N, 2):
            raise ValueError(f'centres must be ({N}, 2), got {tuple(x.shape)}')
        kappa = q.sum(-1)
        p = q / kappa.clamp_min(EPS)[..., None]
        idx_g = q.detach().argmax(-1)
        no_prior = torch.zeros(B, Cn, dtype=torch.bool, device=dev)
        if rule == 'soft':
            return dict(point=torch.einsum('bcn,nd->bcd', p, x), mass=torch.ones_like(kappa), idx=idx_g,
                        prior_ok=no_prior)
        if rule == 'hard':
            return dict(point=x[idx_g], mass=p.gather(-1, idx_g[..., None])[..., 0], idx=idx_g, prior_ok=no_prior)
        k = int(KF.SERVO_POINT_K[rule])
        with torch.no_grad():                                           # the window's index set: data
            idx, allowed, prior_ok = idx_g, None, no_prior
            if rule == 'prior5':
                if prior is None:
                    raise ValueError('servo_point prior5 needs the prior point (B, C, 2) in the corr coordinates')
                r = float(KF.SERVO_PRIOR_R if prior_r is None else prior_r)
                pr = torch.as_tensor(prior, device=dev).to(torch.float64).expand(B, Cn, 2)
                fin = torch.isfinite(pr).all(-1)
                pr0 = torch.where(fin[..., None], pr, torch.zeros_like(pr))
                d2 = (x.to(torch.float64)[None, None] - pr0[..., None, :]).pow(2).sum(-1)     # (B, C, N)
                disc = fin[..., None] & (d2 <= r * r)
                prior_ok = disc.any(-1)
                idx = torch.where(prior_ok, q.detach().masked_fill(~disc, float('-inf')).argmax(-1), idx_g)
                allowed = disc | ~prior_ok[..., None]
            u = torch.arange(N, device=dev)
            r0, c0 = idx // G, idx % G
            win = ((u // G)[None, None] - r0[..., None]).abs().le(k) & ((u % G)[None, None] - c0[..., None]).abs().le(k)
            if allowed is not None:
                win = win & allowed
        w = torch.where(win, p, torch.zeros_like(p))
        mass = w.sum(-1)
        ok = mass > EPS
        num = torch.einsum('bcn,nd->bcd', w, x)
        point = torch.where(ok[..., None], num / mass.clamp_min(EPS)[..., None], x[idx])
        return dict(point=point, mass=torch.where(ok, mass, torch.zeros_like(mass)), idx=idx, prior_ok=prior_ok)


def p2p_q(Qn: torch.Tensor, Kn: torch.Tensor, idx: torch.Tensor, tau: float) -> torch.Tensor:
    """v17 servo_point p2p (brief M15; numpy twin keyframes.p2p_q_np): Qn (B, N, d) the current frame's unit tokens and
    Kn (C, N_k, d) the prompt key frames' unit tokens - exactly the tensors dual_softmax_q receives (Correspondence._unit:
    the learned_aux adapter's output, or the frozen tokens) - and idx (C,) long the query patch of each candidate (the
    patch under the projection of its own point; -1 = none) -> q (B, C, N) float32 = softmax over the current patches of
    <Qn_u, Kn[c, idx_c]> / tau (tau = the matcher's fixed corr_tau): ONE row of the similarity, normalised one-sidedly (a
    single query patch has no second softmax direction) and without the footprint omega; a candidate with idx -1 -> an
    all-zero row (corr_point's zero-mass branch: point = the argmax centre, mass 0). The gradient reaches both token sets
    (learned_aux); autocast off."""
    B, N = int(Qn.shape[0]), int(Qn.shape[1])
    i = torch.as_tensor(idx, device=Qn.device).long().reshape(-1)
    Cn = int(i.shape[0])
    if Cn == 0:
        return Qn.new_zeros(B, 0, N).float()
    if int(Kn.shape[0]) != Cn:
        raise ValueError(f'p2p: {Cn} query indices for {int(Kn.shape[0])} key frames')
    with torch.autocast(device_type=Qn.device.type, enabled=False):
        ok = i >= 0
        kq = Kn.float()[torch.arange(Cn, device=Qn.device), i.clamp_min(0)]                     # (C, d)
        S = torch.einsum('bnd,cd->bcn', Qn.float(), kq) / float(tau)
        q = torch.softmax(S, dim=-1)
        return torch.where(ok[None, :, None], q, torch.zeros_like(q))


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
        if mode not in ('frozen', 'learned_aux'):
            raise ValueError(f"Correspondence mode must be 'frozen' or 'learned_aux', got {mode!r}")
        if omega not in ('soft', 'hard'):
            raise ValueError(f"omega must be 'soft' or 'hard', got {omega!r}")
        self.mode = mode
        self.tau, self.alpha, self.omega, self.hard_thr = float(tau), float(alpha), omega, float(hard_thr)
        self.gate_input = bool(gate_input)
        self.offset = bool(offset)                       # v11.2 readout_offset (False: the v11.1b MLP_r exactly)
        self.n_kinds = int(n_kinds)
        self.adapter = CorrAdapter(int(d_feat), int(heads)) if mode == 'learned_aux' else None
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
        return contextlib.nullcontext() if self.adapter is not None else torch.no_grad()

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
            Kn = self._unit(X_key)
        omega = omega_from_footprint(F_hat, N, alpha=self.alpha, mode=self.omega, thr=self.hard_thr, C=Cn,
                                     device=X_key.device)
        return dict(Kn=Kn, omega=omega, kinds=kinds, C=Cn, N=N, grid=grid)

    def correspond(self, X_cur: torch.Tensor, keys: dict) -> Dict[str, torch.Tensor]:
        """X_cur (B, N_c, d_feat) frozen current tokens (N_c = N_k: the same corr grid) -> corr_stats dict."""
        if int(X_cur.shape[1]) != int(keys['N']):
            raise ValueError(f'current tokens {int(X_cur.shape[1])} != key tokens {keys["N"]} (one corr grid)')
        with self._grad_ctx():
            Qn = self._unit(X_cur)
            q = dual_softmax_q(Qn, keys['Kn'], keys['omega'], self.tau,
                               checkpoint=self.adapter is not None and torch.is_grad_enabled())
            st = corr_stats(q, self.centres(keys['grid']), keys['grid'])
            st['Qn'] = Qn                         # brief M15: the current unit tokens (servo_point p2p reads them)
            return st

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

    def __init__(self, cfg: dict, d_feat: int, d_model: int, perceiver_heads: int = 8, dropout: float = 0.1,
                 action_dim: Optional[int] = None, cond_width: Optional[int] = None):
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
        # v12 Part B (brief M6): plain attributes (no module / parameter / buffer)
        self.gate_mode = C.gate_mode(cfg)
        self.tau_sel = float(cfg.get('gate_tau_sel', 0.1))
        if self.gate_mode not in ('v11', 'v12'):
            raise ValueError(f'gate_mode must be v11 | v12, got {self.gate_mode!r}')
        if self.gate_mode == 'v12' and self.gate is not None:
            # a small normal last layer so g differs across candidates from step 1 (b_g stays cand_gate_bias0); drawn
            # from a private generator: the global stream (every later module's init) is unchanged    # FABLE-REVIEW
            gen = torch.Generator().manual_seed((int(torch.initial_seed()) + GATE_SEED_SALT) % (2 ** 63))
            w = self.gate.mlp[-1].weight
            with torch.no_grad():
                w.copy_(torch.randn(tuple(w.shape), generator=gen) * GATE_INIT_STD)
        # v13 (brief M7): plain attributes (no module / parameter / buffer; every default = the v12 behaviour)
        self.kf_select = C.kf_select(cfg)
        self.matcher_on = C.matcher_enabled(cfg)
        self.servo_version = C.servo_version(cfg)
        self.servo13_on = C.servo13_enabled(cfg)
        # v14 (brief M10): plain attributes as well (servo_version v12 / v13: both False, nothing else changes)
        self.servo14_on = C.servo14_enabled(cfg)
        self.servo_gated = C.servo_gated_enabled(cfg)          # v13 | v14: the phase-gated heads share the next pointer
        # v15 (brief M13): plain attributes too (every default: the v14 behaviour; the where Linear is built last)
        self.where_on = C.where_enabled(cfg)
        self.servo_shift_on = C.servo_shift_enabled(cfg)
        if self.kf_select not in ('argmax', 'next'):
            raise ValueError(f'kf_select must be argmax | next, got {self.kf_select!r}')
        if not self.matcher_on and C.z_source(cfg) != 'off':
            raise ValueError('matcher off needs z_source off (the Perceiver Z reads the matcher outputs)')
        rope = (TaskCoordRoPE(dm // H, int(cfg['matcher_d_rope']), float(cfg['rope_period_min']),
                              float(cfg['rope_period_max'])) if cfg['matcher_rope'] == 'on' else None)
        self.matcher = Matcher(int(cfg['matcher_layers']), dm, H, rope, dropout)
        # matcher_init zero_residual (spec §2.9): no random draw, so every module built after it initialises as before
        self.n_zero_residual = zero_residual_(self.matcher) if cfg['matcher_init'] == 'zero_residual' else 0
        self.readout = (DualSoftmaxReadout(self.d_model, tau0=float(cfg['dual_softmax_tau']),
                                           alpha0=float(cfg['footprint_alpha0']), beta0=float(cfg['footprint_beta0']),
                                           footprint=self.footprint) if (self.explicit and self.v110) else None)
        # v11.1: built where the v11.0 readout was (corr: learned keeps v11.0's construction order and RNG draws)
        # v13: also with explicit_readout off when the v13 servo reads it (the servo-alone ablation: the slots are
        # computed and multiplied by a_2 = 0, so R stays exactly 0 and the readout stays in the graph)    # FABLE-REVIEW
        self.corr = (Correspondence(d_feat, self.d_model, mode=self.corr_mode, tau=float(cfg['corr_tau']),
                                    # footprint_prior off: alpha 0 (and no footprint passed): uniform omega  # FABLE-REVIEW
                                    alpha=float(cfg['corr_alpha']) if self.footprint else 0.0, omega=cfg['corr_omega'],
                                    hard_thr=float(cfg['corr_hard_thr']),
                                    gate_input=cfg['readout_gate_input'] == 'on', heads=H,
                                    offset=cfg.get('readout_offset', 'off') == 'on')         # v11.2 (spec §2.10 (a))
                     if ((self.explicit or self.servo_gated) and not self.v110) else None)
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
        # v12 Part D (brief M6): the servo head, built last and without a random draw (servo off: no module at all)
        # v13 (brief M7): servo_version v13 builds ServoHead13 at ksp11_slow.servo13 INSTEAD (its first layer drawn from a
        # private generator: the global RNG stream stays the servo-off one); servo stays None there
        # v14 (brief M10): servo_version v14 builds ServoHead14 at ksp11_slow.servo14 instead (the same private-generator
        # rule; n_out by servo_dims); servo / servo13 stay None there
        # v15 (brief M13): servo_shift off builds NO v14 head (servo14 stays None); servo_dir delta builds it with phi 6
        self.servo = None
        self.servo13 = None
        self.servo14 = None
        if C.servo_enabled(cfg):
            if action_dim is None:
                raise ValueError('servo_residual on needs the action dim (SlowPathway(..., action_dim=))')
            if self.servo13_on:
                self.servo13 = ServoHead13(SERVO13_PHI_DIM, int(action_dim))
            elif self.servo14_on:
                if self.servo_shift_on:
                    phi_dim = SERVO15_PHI_DIM if C.servo_dir(cfg) == 'delta' else SERVO14_PHI_DIM
                    self.servo14 = ServoHead14(KF.SERVO14_N_OUT[C.servo_dims(cfg)], rot=C.servo_rot(cfg), phi_dim=phi_dim)
            else:
                self.servo = ServoHead(SERVO_PHI_DIM, int(action_dim))
        # v15 where_cond on (brief M13): the projection of the active key state's geometry (where_features_v15) onto the
        # U-Net global cond, Linear(WHERE_DIM, cond_width) with weight AND bias zero at init (the step-0 cond = where_cond
        # off's exactly), built LAST and by skip_init: no random draw, so every module above initialises as without it and
        # the global stream after construction is unchanged (the heads' rule). cond_width = the total global cond width
        # the encoder builds (sum of KSP11ObsEncoder.cond_layout()). State-dict keys where.weight / where.bias
        self.where = None
        if self.where_on:
            if cond_width is None:
                raise ValueError('where_cond on needs the U-Net global cond width (SlowPathway(..., cond_width=))')
            self.where = torch.nn.utils.skip_init(nn.Linear, WHERE_DIM, int(cond_width))
            with torch.no_grad():
                self.where.weight.zero_()
                self.where.bias.zero_()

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
        # v13 matcher off: the key-side tokens / matcher states would only feed the matcher (and z_source prompt, which
        # resolve() refuses there): not computed                                                       # FABLE-REVIEW
        if Cv == 0 or not self.matcher_on:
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

    @staticmethod
    def _cand_p(kf: dict, cv: dict) -> np.ndarray:
        """v13: the world coordinates p_c (k + rho) of a corr view's candidates: kf['p'] (C,) at cv['cand']."""
        p = kf.get('p')
        if p is None:
            raise ValueError("ksp11 kf_select next / servo_version v13 | v14: the compiled prompt side has no candidate "
                             "world coordinates kf['p'] (KSP11ObsEncoder._compile_keyframes sets them)")
        return np.asarray(p, np.float64).reshape(-1)[np.asarray(cv['cand'], np.int64)]

    def _corr_slots(self, kf: dict, v: int, key: str, cur_corr, B: int, ref: torch.Tensor, timed, ee=None, p_t=None):
        """v11.1 explicit slots of view v: Correspondence on the frozen tokens at corr_input (cur_corr[key]) against the
        view's explicit key frames (kf['corr']['views'][v]); slots by select_explicit (kappa g per kind, the random
        summary kappa-weighted). v11.2 ee = (e (B, 2), e_valid (B,)) of the end effector (agentview only; None = no
        offset input / zeros under readout_offset). v13 p_t (B,) or None: kf_select next selects by select_explicit_next
        (both views); the v13 servo gets the next-selection candidates of the agentview (chosen_next, also under
        kf_select argmax). -> (slots (B, explicit_max, D), trace pieces)."""
        corr = kf.get('corr') or {}
        cv = (corr.get('views') or [None, None])[v]
        Xc = None if cur_corr is None else cur_corr.get(key)
        if cv is None or cv['C'] == 0 or Xc is None:
            slots = ref.new_zeros(B, self.n_slots, self.d_model) + self._corr_touch(ref)
            return slots, dict(corr_C=0 if cv is None else int(cv['C']),
                               corr_pos=None if cv is None else cv['pos'])
        g_v = kf['g'][cv['cand_t']]
        e, e_valid = (None, None) if ee is None else ee
        # v15: servo_gated, not "a head exists" (servo_shift off has no v14 head but its geometry reads the next pointer;
        # for every earlier config servo_gated == (servo13 or servo14 built))
        need_next = self.kf_select == 'next' or (self.servo_gated and v == 0)
        p_c = self._cand_p(kf, cv) if need_next else None
        chosen_next = None
        with timed('corr'):
            out = self.corr(Xc, cv['keys'], g_v, e, e_valid)
            if self.kf_select == 'next':                # v13 Part B: progress-indexed, one-hot, no g (both views)  # FABLE-REVIEW
                slots, valid, chosen, sel_w = select_explicit_next(cv['kinds'], out['kappa'], p_c, p_t, out['r'])
                chosen_next = chosen
            elif self.gate_mode == 'v12':               # v12 Part B: soft selection, slot = sum w g r (both views)  # FABLE-REVIEW
                slots, valid, chosen, sel_w = select_explicit_soft(cv['kinds'], out['kappa'], g_v, out['r'],
                                                                   self.tau_sel)
            else:                                       # v11: the argmax rule (sel_w only for the servo's phi)
                slots, valid, chosen = select_explicit(cv['kinds'], out['kappa'], g_v, out['r'])
                sel_w = selection_weights(chosen, int(cv['C'])) if self.servo is not None else None
            if need_next and chosen_next is None:       # v13 / v14 servo under kf_select argmax: its own next pointer
                chosen_next = next_choice(cv['kinds'], out['kappa'], p_c, p_t)
            # every correspondence parameter stays in the graph even when no slot selects a candidate (DDP)
            slots = slots + out['r'].sum() * 0.0
        return slots, dict(kappa=out['kappa'], m=out['m_soft'], m_hard=out['m_hard'], H=out['H'], q=out['q'],
                           heat=out['heat'], valid=valid, chosen=chosen, corr_pos=cv['pos'], corr_C=int(cv['C']),
                           sel_w=sel_w, chosen_next=chosen_next, cand=cv['cand'],
                           Qn=out.get('Qn'))      # brief M15: the current unit tokens (servo_point p2p)

    def _matcher_off_touch(self, ref: torch.Tensor) -> torch.Tensor:
        """v13 Part C matcher off: 0 x (sum of the trainable parameters of the matcher, the tokenizer and the candidate
        gate) - the modules whose only path into the loss was the matcher (its blocks; the key-side tokenizer terms that
        feed its keys, MLP_fp among them; the gate, whose log g biases its cross-attention): they stay in the graph with
        exactly zero gradients (DDP without find_unused_parameters; the _corr_touch / z_source off trick). Adding 0 to
        parameters that have a real path elsewhere changes nothing.                                    # FABLE-REVIEW"""
        t = self._touch(self.matcher, ref) + self._touch(self.tokenizer, ref)
        if self.gate is not None:
            t = t + self._touch(self.gate, ref)
        return t

    # ------------------------------------------------------------------------------------------- current side
    def forward(self, kf: dict, cur: Dict[str, Optional[torch.Tensor]], p_t, *, want_weights: bool = False,
                timer=None, cur_corr: Optional[Dict[str, Optional[torch.Tensor]]] = None, ee=None) -> dict:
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
                if self.matcher_on:
                    Qp, mass = self.matcher(Q, pv['keys'], p_q=pq, p_k=pv['p_tok'], logit_bias=pv['bias_tok'],
                                            last_weights=need and pv['C'] > 0)
                else:       # v13 Part C: no matcher block runs; the tokenizer query Q stands in for Qp (the ref of the
                    Qp, mass = Q, None   # explicit path, the 0 x attachment of Z under z_source off)      # FABLE-REVIEW
            ctx.append(Qp)
            # the views of current (those with current tokens), each with its key frames             # FABLE-REVIEW
            if self.z_source == 'prompt' and pv['keys'] is not None and pv['C'] > 0:
                kf_tok = pv['keys']['final']                    # (C_v, N_p, D_m) after the last block (prompt-only)
                kctx.append(kf_tok.reshape(1, -1, kf_tok.shape[-1]))
            info = dict(C=pv['C'], N_p=pv['N_p'], mass=mass, kappa=None, m=None, valid=None, chosen=None)
            B = int(Qp.shape[0])
            if self.corr is not None:                           # v11.1 explicit path (corr frozen / learned_aux)
                slots, cinfo = self._corr_slots(kf, v, key, cur_corr, B, Qp, timed, ee=ee if v == 0 else None,
                                                p_t=pq)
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
        if not self.matcher_on:                                 # v13 Part C: DDP (z_source off: Z stays exactly 0)
            Z = Z + self._matcher_off_touch(Z)
        B = int(Z.shape[0])
        R = torch.cat([(views[v]['slots'] if views[v] is not None else Z.new_zeros(B, self.n_slots, self.d_model)
                        ).to(Z.dtype) for v in (0, 1)], 1)
        return dict(Z=g1.to(Z.dtype) * Z, R=g2.to(Z.dtype) * R, views=views, gammas=(g1, g2))


__all__ = ['N_KINDS', 'OFFSET_DIM', 'fourier2d', 'offset_features', 'max_normalise', 'KeyFrameTokenizer', 'CandidateGate',
           'attention_mass',
           'MatcherBlock', 'Matcher', 'residual_outputs', 'zero_residual_',
           'select_explicit', 'select_explicit_soft', 'selection_weights', 'gate_loss', 'servo_features', 'ServoHead',
           'servo_coef', 'apply_servo_shift', 'SERVO_PHI_DIM', 'GATE_INIT_STD', 'DualSoftmaxReadout', 'omega_from_footprint', 'dual_softmax_q', 'corr_stats',
           'CorrAdapter', 'Correspondence', 'PerceiverReadout', 'SlowPathway',
           'next_choice', 'select_explicit_next', 'servo_active', 'servo_features_v13', 'ServoHead13', 'SERVO13_PHI_DIM',
           'SERVO13_HIDDEN', 'servo_input_shift', 'corr_to_px', 'backproject_plane', 'servo_features_v14', 'ServoHead14',
           'servo_shift_v14', 'SERVO14_PHI_DIM', 'corr_point', 'SERVO15_PHI_DIM', 'WHERE_DIM', 'where_features_v15',
           'p2p_q']
