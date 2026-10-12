"""Building blocks of KSP v7.2 (spec §2–§3). Shapes: B queries, one prompt with n candidate chunks, d = 768 tokens,
dc = 256 correlation features, g = 7 coarse grid (49 cells), gf = 14 fine grid (196 cells)."""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers.attention_pool import AttentionPoolLatent

from .geometry import fit_similarity_irls, similarity_apply

THETA_I = (1.0, 0.0, 0.0, 0.0)


def mlp(i: int, h: int, o: int, ln_out: bool = False) -> nn.Sequential:
    layers = [nn.Linear(i, h), nn.GELU(), nn.Linear(h, o)]
    if ln_out:
        layers.append(nn.LayerNorm(o))
    return nn.Sequential(*layers)


def encoder(d: int, heads: int, ffn: int, layers: int, dropout: float = 0.0) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(d, heads, ffn, dropout=dropout, activation='gelu', batch_first=True,
                                       norm_first=True)
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


def pe2d(g: int, d: int) -> torch.Tensor:
    """Fixed 2D sin-cos positional encoding (g*g, d)."""
    assert d % 4 == 0
    c = torch.arange(g, dtype=torch.float32)
    yy, xx = torch.meshgrid(c, c, indexing='ij')
    q = d // 4
    freq = torch.exp(-math.log(10000.0) * torch.arange(q, dtype=torch.float32) / q)
    out = []
    for v in (xx.reshape(-1), yy.reshape(-1)):
        ang = v[:, None] * freq[None]
        out += [torch.sin(ang), torch.cos(ang)]
    return torch.cat(out, dim=-1)


def interp_table(table: torch.Tensor, rank: torch.Tensor) -> torch.Tensor:
    """Linear interpolation of a (R+1, D) table at fractional ranks (...,) -> (..., D)."""
    R = table.shape[0] - 1
    r = rank.float().clamp(0.0, float(R))
    lo = r.floor().long().clamp(0, R)
    hi = (lo + 1).clamp(max=R)
    f = (r - lo.float()).unsqueeze(-1)
    return table[lo] * (1 - f) + table[hi] * f


# ---------------------------------------------------------------------------------------------------- A: gate
class KeyScorer(nn.Module):
    """PE-free scorer on summary tokens + changepoint feature -> log alpha per chunk (spec §2.4)."""

    def __init__(self, d: int = 768, hidden: int = 256, layers: int = 2, heads: int = 4, ffn: int = 512,
                 kernel: int = 5, groups: int = 8, dropout: float = 0.1, bias_init: float = 2.0):
        super().__init__()
        self.inp = nn.Linear(3 * d + 1, hidden)
        self.conv = nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2, groups=groups)
        self.conv_norm = nn.LayerNorm(hidden)
        self.enc = encoder(hidden, heads, ffn, layers, dropout)
        self.out_norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 1)
        with torch.no_grad():
            self.head.weight.mul_(0.1)
            self.head.bias.fill_(bias_init)

    def forward(self, s: torch.Tensor, cp: torch.Tensor) -> torch.Tensor:
        # s (Bp, n, d); cp (Bp, n)
        prev = torch.cat([s[:, :1], s[:, :-1]], dim=1)
        nxt = torch.cat([s[:, 1:], s[:, -1:]], dim=1)
        x = self.inp(torch.cat([s, s - prev, nxt - s, cp.unsqueeze(-1).to(s.dtype)], dim=-1))
        x = self.conv_norm(x + self.conv(x.transpose(1, 2)).transpose(1, 2))
        x = self.enc(x)
        return self.head(self.out_norm(x)).squeeze(-1)


# ---------------------------------------------------------------------------------------------------- B: relations
def relational_maps(f_cur: torch.Tensor, f_key: torch.Tensor, coords: torch.Tensor, scale: torch.Tensor,
                    gate_logit: torch.Tensor, lam: float, sigma: torch.Tensor, irls_steps: int,
                    theta: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
    """Association + ego/object split + gap-map channels for one camera (spec §3.2–3.5).

    f_cur (B, Na, dc) current cells (l2-normalised); f_key (B, K, Nb, dc) key post-frame cells (l2-normalised; K keys,
    may be expanded from a shared prompt); coords (N, 2) undistorted cell centres (Na == Nb == N); scale learnable
    inverse temperature (logits = scale * cosine); gate_logit (N,) static per-cell weight map; theta: reuse a given
    similarity (B, K, 4) instead of fitting (fine level).
    Returns gap map G (B, K, N, 523) and per-key statistics.
    """
    cos = torch.einsum('bad,bkcd->bkac', f_cur, f_key)                  # (B, K, Na, Nb): a = current, c = key cell
    logits = cos * scale
    p_kc = logits.softmax(dim=2)                                         # over current cells a, for each key cell c
    p_ck = logits.softmax(dim=3)                                         # over key cells c, for each current cell a
    coords = coords.to(f_cur.dtype)
    mu = torch.einsum('bkac,ax->bkcx', p_kc, coords)                     # where key cell c is now
    conf = p_kc.amax(dim=2)                                              # (B, K, Nb)
    mutual = (p_kc * p_ck).sum(dim=2)                                    # (B, K, Nb)
    delta = mu - coords                                                  # (B, K, Nb, 2)
    w0 = conf * mutual * torch.sigmoid(gate_logit).to(conf.dtype)
    if theta is None:
        theta, w = fit_similarity_irls(mu, w0, coords, lam, sigma, irls_steps)
    else:
        w = w0.float()
    ego = (similarity_apply(theta.float(), coords.float()) - coords.float()).to(delta.dtype)   # (B, K, Nb, 2)
    obj = delta - ego
    e_ego = (w * ego.float().pow(2).sum(-1)).sum(-1) / w.sum(-1).clamp_min(1e-6)
    e_obj = (w * obj.float().pow(2).sum(-1)).sum(-1) / w.sum(-1).clamp_min(1e-6)
    f_tilde = torch.einsum('bkac,bkcd->bkad', p_ck, f_key)               # what the key says should be at a
    warp = lambda x: torch.einsum('bkac,bkcx->bkax', p_ck, x)            # noqa: E731
    d_hat, ego_hat, obj_hat = warp(delta), warp(ego), warp(obj)
    mut_hat = torch.einsum('bkac,bkc->bka', p_ck, mutual)
    maxcos = cos.amax(dim=3)
    B, K, Na, _ = f_tilde.shape
    fc = f_cur.unsqueeze(1).expand(B, K, Na, f_cur.shape[-1])
    gmap = torch.cat([fc - f_tilde, fc * f_tilde, maxcos.unsqueeze(-1), mut_hat.unsqueeze(-1), d_hat, ego_hat,
                      obj_hat, obj_hat.norm(dim=-1, keepdim=True), coords.expand(B, K, Na, 2)], dim=-1)
    if gmap.is_cuda and torch.is_autocast_enabled():
        gmap = gmap.to(torch.get_autocast_gpu_dtype())          # memory: (B, K, 49, 523) in bf16
    return dict(gmap=gmap, theta=theta, e_ego=e_ego, e_obj=e_obj, conf=conf.mean(-1), maxcos=maxcos)


class GapEncoder(nn.Module):
    """Conv3x3(523->128) -> GELU -> Conv3x3(128->128) -> GELU on a g x g grid."""

    def __init__(self, cin: int = 523, c: int = 128):
        super().__init__()
        self.c1 = nn.Conv2d(cin, c, 3, padding=1)
        self.c2 = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, gmap: torch.Tensor, g: int) -> torch.Tensor:
        # gmap (..., g*g, cin) -> (..., g*g, c)
        lead = gmap.shape[:-2]
        x = gmap.reshape(-1, g, g, gmap.shape[-1]).permute(0, 3, 1, 2)
        x = F.gelu(self.c2(F.gelu(self.c1(x))))
        return x.permute(0, 2, 3, 1).reshape(*lead, g * g, -1)


# ---------------------------------------------------------------------------------------------------- progress
def cumulative_link(d: torch.Tensor, z: torch.Tensor, c: torch.Tensor, valid: torch.Tensor,
                    floor: float = 1e-3, gain: float = 1.0) -> torch.Tensor:
    """Ordinal prior over n chunks + done (spec §3.7, gain added 2026-10-12). d, z, valid (B, n). Returns (B, n + 1).

    p(z > i) = sigmoid(gain * (c - sum_{j<=i} z_j softplus(d_j))); p(z = i) = p(z > i-1) - p(z > i);
    p(done) = p(z > n). Semantics: p(z > i) = "key i already passed". softplus(d_j) is the evidence that key j is
    NOT yet passed: d_j >> 0 stops the survival at j (the current key is j), d_j << 0 lets it pass through.
    Without gain, p(z = 0) >= 1 - sigmoid(c), i.e. >= 12 % at c = 2, and the scalar c moves only ~lr per Adam step,
    so the prior could never be confident beyond key 0 within a run; gain = 4 removes that floor (1 - sigmoid(8)).
    Dropped chunks (z ~ 0) receive ~0 mass by construction; monotone non-increasing survival."""
    inc = z * F.softplus(d.float()) * valid.float()
    surv = torch.sigmoid(float(gain) * (c.float() - torch.cumsum(inc, dim=1)))           # (B, n)
    prev = torch.cat([torch.ones_like(surv[:, :1]), surv[:, :-1]], dim=1)
    pk = (prev - surv).clamp_min(0.0)
    p = torch.cat([pk, surv[:, -1:]], dim=1)
    fl = torch.cat([z * valid.float(), torch.ones_like(z[:, :1])], dim=1) * floor
    p = p + fl
    return p / p.sum(dim=1, keepdim=True)


def window_weights(w: torch.Tensor, ranks: torch.Tensor, z: torch.Tensor, valid: torch.Tensor, shift: float = 0.0,
                   fallback: Optional[torch.Tensor] = None) -> torch.Tensor:
    with torch.autocast(device_type=w.device.type, enabled=False):
        return _window_weights(w.float(), ranks.float(), z.float(), valid, shift, fallback)


def _window_weights(w, ranks, z, valid, shift, fallback):
    """Smooth state weights w (B, n+1) through the triangular kernel on soft ranks (spec §3.8).

    Returns w~ (B, n+1) over chunks + done: w~_i ∝ z_i sum_j w_j kappa(r_i - (r_j + shift)), kappa(d) = max(0, 1 - |d|)
    (one-hot in -> one-hot out at integer ranks; linear interpolation at fractional ranks); done rank = max rank + 1.
    shift = 1 gives the NEXT-key weights."""
    rmax = (ranks * valid).amax(dim=1, keepdim=True)
    r_all = torch.cat([ranks, rmax + 1.0], dim=1)                                        # (B, n+1)
    target = r_all + shift
    target = torch.cat([target[:, :-1], r_all[:, -1:]], dim=1)                           # done stays done
    kern = (1.0 - (r_all.unsqueeze(2) - target.unsqueeze(1)).abs()).clamp_min(0.0)        # (B, i, j), width 1 key
    gate = torch.cat([z * valid.float(), torch.ones_like(z[:, :1])], dim=1)
    out = gate * torch.einsum('bij,bj->bi', kern, w.float())
    s = out.sum(dim=1, keepdim=True)
    if fallback is None:
        fallback = torch.zeros_like(out)
        fallback[:, -1] = 1.0
    return torch.where(s > 1e-8, out / s.clamp_min(1e-8), fallback.float())


class SetNetPrior(nn.Module):
    def __init__(self, din: int, dset: int = 256, layers: int = 2, heads: int = 4, ffn: int = 512, max_rank: int = 50,
                 gain: float = 4.0):
        super().__init__()
        self.gain = float(gain)
        self.inp = nn.Linear(din, dset)
        self.m_proj = nn.Linear(2, dset)
        self.table = nn.Parameter(torch.randn(max_rank + 1, dset) * 0.02)
        self.enc = encoder(dset, heads, ffn, layers)
        self.head = nn.Linear(dset, 1)
        self.c = nn.Parameter(torch.tensor(2.0))

    def forward(self, x: torch.Tensor, extra: torch.Tensor, ranks: torch.Tensor, z: torch.Tensor,
                valid: torch.Tensor) -> torch.Tensor:
        # x (B, n, din); extra (B, n, 2) = [m_i, z_i]; returns (B, n+1)
        e = self.inp(x) + self.m_proj(extra.to(x.dtype)) + interp_table(self.table, ranks).to(x.dtype)
        h = self.enc(e, src_key_padding_mask=~valid)
        d = self.head(h).squeeze(-1)
        return cumulative_link(d, z, self.c, valid, gain=self.gain)


class HindsightPosterior(nn.Module):
    def __init__(self, din: int, act_dim: int = 160, dpsi: int = 256, hidden: int = 256):
        super().__init__()
        self.psi = mlp(act_dim, 512, dpsi)
        self.u = mlp(din + dpsi, hidden, 1)
        self.u_done = mlp(dpsi, hidden, 1)

    def forward(self, x: torch.Tensor, actions: torch.Tensor, z: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        # x (B, n, din); actions (B, H, A) normalised future actions; returns probs (B, n+1)
        psi = self.psi(actions.reshape(actions.shape[0], -1).to(x.dtype))
        u = self.u(torch.cat([x, psi.unsqueeze(1).expand(-1, x.shape[1], -1)], dim=-1)).squeeze(-1)
        u = u.float() + torch.log(z.float().clamp_min(1e-6))
        u = u.masked_fill(~valid, -1e4)
        u_done = self.u_done(psi).float()
        return torch.cat([u, u_done], dim=1).softmax(dim=1)


# ---------------------------------------------------------------------------------------------------- readers
class GenericReader(nn.Module):
    """Stage 1 (ablation B9): 6-layer cross-attention decoder over key token sets with the window bias (spec §7)."""

    def __init__(self, d: int = 768, heads: int = 8, layers: int = 6, n_sinks: int = 4, n_done: int = 4,
                 dropout: float = 0.0):
        super().__init__()
        layer = nn.TransformerDecoderLayer(d, heads, 4 * d, dropout=dropout, activation='gelu', batch_first=True,
                                           norm_first=True)
        self.dec = nn.TransformerDecoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.sinks = nn.Parameter(torch.randn(n_sinks, d) * 0.02)
        self.done = nn.Parameter(torch.randn(n_done, d) * 0.02)

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor, col_state: torch.Tensor, w_tilde: torch.Tensor,
                tau: float) -> torch.Tensor:
        # tgt (B, 10, d); memory (B, L, d) prompt columns; col_state (L,) state index of each column (0..n-1);
        # w_tilde (B, n+1). Returns read tokens (B, 10, d).
        B = tgt.shape[0]
        n1 = w_tilde.shape[1]
        logw = torch.log(w_tilde.float().clamp_min(1e-6)) / max(tau, 1e-3)
        bias_cols = logw[:, col_state]                                                   # (B, L)
        done_bias = logw[:, n1 - 1:n1].expand(B, self.done.shape[0])
        sink_bias = torch.zeros(B, self.sinks.shape[0], device=tgt.device)
        mem = torch.cat([self.sinks.unsqueeze(0).expand(B, -1, -1).to(memory.dtype), memory,
                         self.done.unsqueeze(0).expand(B, -1, -1).to(memory.dtype)], dim=1)
        bias = torch.cat([sink_bias, bias_cols, done_bias], dim=1).clamp_min(-1e4)
        out = self.dec(tgt, mem, memory_key_padding_mask=bias.to(mem.dtype))
        return self.norm(out)


class Composer(nn.Module):
    def __init__(self, n_tokens: int, d: int = 768, heads: int = 8, layers: int = 2):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(n_tokens, d) * 0.02)
        self.enc = encoder(d, heads, 4 * d, layers)
        self.norm = nn.LayerNorm(d)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.norm(self.enc(tokens + self.pos.to(tokens.dtype)))


class GapTokenPool(nn.Module):
    """Lin(128->768) + PE2D + camera embedding, AttnPool with M latents over both cameras' cells."""

    def __init__(self, c: int = 128, d: int = 768, g: int = 7, n_cams: int = 2, m: int = 4, heads: int = 8):
        super().__init__()
        self.proj = nn.Linear(c, d)
        self.register_buffer('pe', pe2d(g, d), persistent=False)
        self.cam = nn.Parameter(torch.zeros(n_cams, d))
        self.pool = AttentionPoolLatent(d, num_heads=heads, mlp_ratio=4.0, latent_len=m, pool_type='')

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h (N, cams, cells, c) -> (N, m, d)
        x = self.proj(h) + self.pe.to(h.dtype) + self.cam[:, None, :].to(h.dtype)
        x = x.reshape(h.shape[0], -1, x.shape[-1])
        return self.pool(x)
