"""Building blocks of KSP v7.2 (spec §2–§3). Shapes: B queries, one prompt with n candidate chunks, d = 768 tokens,
dc = 256 correlation features, g = 7 coarse grid (49 cells), gf = 14 fine grid (196 cells)."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Union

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
                    theta: Optional[torch.Tensor] = None, static: Optional[torch.Tensor] = None,
                    static_delta: float = 0.08, static_temp: float = 0.03,
                    normalize_weights: bool = True, local_argmax: bool = True) -> Dict[str, torch.Tensor]:
    """Association + three-layer motion split + gap-map channels for one camera (v7.2 §3.2–3.5, v7.3 §F4).

    f_cur (B, Na, dc) current cells (l2-normalised); f_key (B, K, Nb, dc) key post-frame cells (l2-normalised; K keys,
    may be expanded from a shared prompt); coords (N, 2) cell centres in [-1, 1]^2 (Na == Nb == N); scale learnable
    inverse temperature (logits = scale * cosine); gate_logit (N,) static per-cell weight logit; theta: reuse a given
    similarity (B, K, 4) instead of fitting (fine level).

    v7.3 three layers (static = per-cell map M_c in [0, 1] estimated from data, None = v7.2 two-layer split):
      r_att = M_c * sigmoid((delta_s - |Delta|) / temp)      cells that do not move in the image (gripper and held object
                                                              in the wrist camera; background of a static camera)
      ego fit weights w0 = conf * mutual * sigmoid(G_c) * (1 - r_att), IRLS -> theta, robust weights rho = w / w0
      r_ego = (1 - r_att) * rho,  r_ind = 1 - r_att - r_ego   (independently moving: manipulated objects)
    With normalize_weights the association weights are rescaled to mean 1 (before removing attached cells) for the
    Tikhonov-to-identity solve, so `lam` is in units of cells (v7.2 used raw weights of total mass ~1, which let
    lam = 0.5 pull theta to identity regardless of the evidence: P1 finding).
    v7.3.1 local soft-argmax (critique §5): the global soft-argmax mu = sum_a p(a) x_a contracts towards the grid
    centroid when p is diffuse (mu ~ m x_true), i.e. a spurious scale < 1 on a static camera (P1b: agentview 0.925)
    and a "converging" wrist field. With local_argmax mu is the soft-argmax restricted to the 3x3 neighbourhood of
    the argmax cell (renormalised; gradient through p in the window); the local mass m_loc is an extra gap channel
    and multiplies the ego-fit weights (a bimodal match -> committed position + low m_loc, not a blurred midpoint).
    Returns the gap map G (B, K, N, 2 dc + 15) and per-key statistics.
    """
    cos = torch.einsum('bad,bkcd->bkac', f_cur, f_key)                  # (B, K, Na, Nb): a = current, c = key cell
    logits = cos * scale
    p_kc = logits.softmax(dim=2)                                         # over current cells a, for each key cell c
    p_ck = logits.softmax(dim=3)                                         # over key cells c, for each current cell a
    coords = coords.to(f_cur.dtype)
    if local_argmax:
        nb = neighbour_mask(coords).to(p_kc.dtype)                       # (Na, Na): a, a' within one cell (3x3)
        amax = p_kc.argmax(dim=2)                                        # (B, K, Nb)
        win = nb[amax].permute(0, 1, 3, 2)                               # (B, K, Na, Nb): a in N3(argmax_c)
        pw = p_kc * win
        m_loc = pw.sum(dim=2)                                            # (B, K, Nb)
        mu = torch.einsum('bkac,ax->bkcx', pw, coords) / m_loc.clamp_min(1e-8).unsqueeze(-1)
    else:
        m_loc = torch.ones_like(p_kc[:, :, 0])
        mu = torch.einsum('bkac,ax->bkcx', p_kc, coords)                 # where key cell c is now
    conf = p_kc.amax(dim=2)                                              # (B, K, Nb)
    mutual = (p_kc * p_ck).sum(dim=2)                                    # (B, K, Nb)
    delta = mu - coords                                                  # (B, K, Nb, 2)
    dnorm = delta.float().norm(dim=-1)                                   # (B, K, Nb)
    if static is not None:
        r_att = static.float().clamp(0.0, 1.0) * torch.sigmoid((static_delta - dnorm) / static_temp)
    else:
        r_att = torch.zeros_like(dnorm)
    w_pre = (conf * mutual * torch.sigmoid(gate_logit).to(conf.dtype)).float() * m_loc.float()
    if normalize_weights:
        # normalise BEFORE removing the attached cells: if most cells are attached (static camera), the remaining
        # mass is small and the Tikhonov term keeps theta at identity, as it should
        w_pre = w_pre / w_pre.mean(dim=-1, keepdim=True).clamp_min(1e-8)
    w0 = w_pre * (1.0 - r_att)
    if theta is None:
        theta, w = fit_similarity_irls(mu, w0, coords, lam, sigma, irls_steps)
    else:
        # given similarity (fine level): robust weights from its residuals, same Cauchy kernel as the IRLS
        with torch.autocast(device_type=mu.device.type, enabled=False):
            res = (similarity_apply(theta.float(), coords.float()) - mu.float()).norm(dim=-1)
            w = w0 / (1.0 + (res / sigma.float().clamp_min(1e-4)) ** 2)
    rho = (w / w0.clamp_min(1e-8)).clamp(0.0, 1.0)
    r_ego = (1.0 - r_att) * rho
    r_ind = (1.0 - r_att - r_ego).clamp_min(0.0)
    ego = (similarity_apply(theta.float(), coords.float()) - coords.float()).to(delta.dtype)   # (B, K, Nb, 2)
    obj = delta - ego
    cw = conf.float()
    norm = cw.sum(-1).clamp_min(1e-6)
    e_att = (cw * r_att * dnorm.pow(2)).sum(-1) / norm
    e_ego = (cw * r_ego * ego.float().pow(2).sum(-1)).sum(-1) / norm
    e_obj = (cw * r_ind * obj.float().pow(2).sum(-1)).sum(-1) / norm
    f_tilde = torch.einsum('bkac,bkcd->bkad', p_ck, f_key)               # what the key says should be at a
    warp = lambda x: torch.einsum('bkac,bkcx->bkax', p_ck, x)            # noqa: E731
    d_hat, ego_hat, obj_hat = warp(delta), warp(ego), warp(obj)
    layers_hat = warp(torch.stack([r_att, r_ego, r_ind], dim=-1).to(p_ck.dtype))           # (B, K, Na, 3)
    mut_hat = torch.einsum('bkac,bkc->bka', p_ck, mutual)
    mloc_hat = torch.einsum('bkac,bkc->bka', p_ck, m_loc.to(p_ck.dtype))
    maxcos = cos.amax(dim=3)
    B, K, Na, _ = f_tilde.shape
    fc = f_cur.unsqueeze(1).expand(B, K, Na, f_cur.shape[-1])
    gmap = torch.cat([fc - f_tilde, fc * f_tilde, maxcos.unsqueeze(-1), mut_hat.unsqueeze(-1), d_hat, ego_hat,
                      obj_hat, obj_hat.norm(dim=-1, keepdim=True), coords.expand(B, K, Na, 2), layers_hat,
                      mloc_hat.unsqueeze(-1)], dim=-1)
    if gmap.is_cuda and torch.is_autocast_enabled():
        gmap = gmap.to(torch.get_autocast_gpu_dtype())          # memory: (B, K, 49, 526) in bf16
    # M_c statistic from the HARD (argmax) correspondence: with conf ~ 0.3 the soft expectation of a static cell is
    # pulled towards its neighbours and would fail the threshold (v7.3 review M3)
    with torch.no_grad():
        hard = coords[p_kc.argmax(dim=2)] - coords                                        # (B, K, Nb, 2)
        still = (hard.float().norm(dim=-1) < static_delta).float().mean(dim=(0, 1))       # (Nb,) for the M_c EMA
    return dict(gmap=gmap, theta=theta, e_att=e_att, e_ego=e_ego, e_obj=e_obj, conf=conf.mean(-1), maxcos=maxcos,
                still=still, r_att=r_att.mean(dim=(0, 1)).detach(), m_loc=m_loc.mean(-1))


GAP_EXTRA_CHANNELS = 15      # maxcos, mutual, d(2), ego(2), obj(2), |obj|, coords(2), r_att, r_ego, r_ind, m_loc


_NB_CACHE: Dict[tuple, torch.Tensor] = {}


def neighbour_mask(coords: torch.Tensor) -> torch.Tensor:
    """(N, N) bool: cells within one grid step (3x3 neighbourhood, clipped at the border) of a regular grid."""
    key = (coords.shape[0], str(coords.device))
    m = _NB_CACHE.get(key)
    if m is None:
        g = int(round(math.sqrt(coords.shape[0])))
        step = 2.0 / g
        d = (coords.float().unsqueeze(1) - coords.float().unsqueeze(0)).abs().amax(-1)
        m = d < 1.5 * step
        _NB_CACHE[key] = m
    return m


class GapEncoder(nn.Module):
    """Conv3x3(526->128) -> GELU -> Conv3x3(128->128) -> GELU on a g x g grid."""

    def __init__(self, cin: int = 526, c: int = 128):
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


def window_weights(w: torch.Tensor, ranks: torch.Tensor, z: torch.Tensor, valid: torch.Tensor,
                   shift: Union[float, torch.Tensor] = 0.0, fallback: Optional[torch.Tensor] = None) -> torch.Tensor:
    """shift: a float, or a (B, 1) tensor with one shift per row (rows are independent)."""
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

    def forward(self, x: torch.Tensor, actions: torch.Tensor, z: torch.Tensor, valid: torch.Tensor,
                done_ok: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x (B, n, din); actions (B, H, A) normalised future actions; done_ok (B,) bool: DONE admissible (v7.3 F3:
        # only in the query episode's last chunk); returns probs (B, n+1)
        psi = self.psi(actions.reshape(actions.shape[0], -1).to(x.dtype))
        u = self.u(torch.cat([x, psi.unsqueeze(1).expand(-1, x.shape[1], -1)], dim=-1)).squeeze(-1)
        u = u.float() + torch.log(z.float().clamp_min(1e-6))
        u = u.masked_fill(~valid, -1e4)
        u_done = self.u_done(psi).float()
        if done_ok is not None:
            u_done = u_done.masked_fill(~done_ok.reshape(-1, 1).bool(), -1e4)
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
                tau: float, done: Optional[torch.Tensor] = None) -> torch.Tensor:
        # tgt (B, 10, d); memory (B, L, d) prompt columns; col_state (L,) state index of each column (0..n-1);
        # w_tilde (B, n+1); done (D, d) DONE columns (v7.3 (ii): last kept key + offset; None = learned constants).
        # Returns read tokens (B, 10, d).
        B = tgt.shape[0]
        n1 = w_tilde.shape[1]
        done_cols = (self.done if done is None else done + 0.0 * self.done.sum()).to(memory.dtype)
        logw = torch.log(w_tilde.float().clamp_min(1e-6)) / max(tau, 1e-3)
        bias_cols = logw[:, col_state]                                                   # (B, L)
        done_bias = logw[:, n1 - 1:n1].expand(B, done_cols.shape[0])
        sink_bias = torch.zeros(B, self.sinks.shape[0], device=tgt.device)
        mem = torch.cat([self.sinks.unsqueeze(0).expand(B, -1, -1).to(memory.dtype), memory,
                         done_cols.unsqueeze(0).expand(B, -1, -1)], dim=1)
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


# ---------------------------------------------------------------------------------------------------- v7.3 reader
class BiasedComposer(nn.Module):
    """v7.3 (i): composer over [query tokens; key token groups] with the window as an ATTENTION BIAS, not a mixture.

    Query rows (output = cond): 10 current, A act-read slots, A next-read slots, progress, ego, S scaffold.
    Memory rows: M selected keys x (gap tokens + a_tok + p_tok) and one DONE group of the same size.
    Bias (added to the attention logits, per batch row):
      act-read slots  -> key group i: log w~_i / tau, DONE group: log w~_done / tau; other queries masked
      next-read slots -> the same with the next-key window w~next
      current / progress / ego / scaffold rows -> key groups: log((w~_i + w~next_i) / 2) / tau; queries: 0
      memory rows -> everything: 0 (keys are contextualised by the current tokens)
    Weights are renormalised over the selected keys + DONE. Early (tau = 1, near-uniform window) every query sees the
    selected gaps sharply and can choose; late (tau = 0.25) the window dominates. Returns the query rows after the last
    layer and the mean key-memory row after the FIRST layer (prompt-necessity feature, v7.3 (iii))."""

    def __init__(self, n_query: int, group: int, d: int = 768, heads: int = 8, layers: int = 2):
        super().__init__()
        self.heads = heads
        self.pos = nn.Parameter(torch.randn(n_query, d) * 0.02)
        self.slot = nn.Parameter(torch.randn(group, d) * 0.02)
        self.done_type = nn.Parameter(torch.randn(d) * 0.02)
        self.enc = encoder(d, heads, 4 * d, layers)
        self.norm = nn.LayerNorm(d)

    @staticmethod
    def build_bias(w_act: torch.Tensor, w_next: torch.Tensor, rows: Dict[str, slice], n_query: int, M: int,
                   group: int, tau: float, neg: float = -1e4, goal_unbiased: bool = False) -> torch.Tensor:
        """w_act, w_next (B, M + 1) renormalised weights over [selected keys, DONE] -> bias (B, L, L)."""
        B = w_act.shape[0]
        G = M + 1
        L = n_query + G * group
        la = torch.log(w_act.float().clamp_min(1e-6)) / max(tau, 1e-3)
        ln = torch.log(w_next.float().clamp_min(1e-6)) / max(tau, 1e-3)
        lm = torch.log((0.5 * (w_act + w_next)).float().clamp_min(1e-6)) / max(tau, 1e-3)
        expand = lambda x: x.repeat_interleave(group, dim=1)                              # noqa: E731  (B, G*group)
        bias = torch.zeros(B, L, L, device=w_act.device)
        mem = slice(n_query, L)
        bias[:, :n_query, mem] = expand(lm).unsqueeze(1)
        for name, lw in (('act', la), ('next', ln)):
            r = rows[name]
            bias[:, r, :n_query] = neg
            bias[:, r, r] = 0.0
            bias[:, r, mem] = expand(lw).unsqueeze(1)
        if goal_unbiased:
            # v7.5 arm H': the program's terminal configuration (DONE / last-key group) is always in view
            bias[:, :n_query, L - group:L] = 0.0
        if rows.get('scaf') is not None:
            # key memory must not read the scaffold: the necessity feature (key rows after layer 1) then reflects the
            # gap path only (v7.3 review H2)
            bias[:, mem, rows['scaf']] = neg
        return bias

    def first_layer_feat(self, query: torch.Tensor, mem: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        """Mean key-memory row after layer 1 for a separate memory (v7.5 nec-safe pass)."""
        B, G, group, d = mem.shape
        m = mem + self.slot.to(mem.dtype)
        m = torch.cat([m[:, :-1], m[:, -1:] + self.done_type.to(mem.dtype)], dim=1).reshape(B, G * group, d)
        x = torch.cat([query + self.pos.to(query.dtype), m], dim=1)
        mask = bias.to(x.dtype).repeat_interleave(self.heads, dim=0)
        prev = torch.backends.mha.get_fastpath_enabled()
        torch.backends.mha.set_fastpath_enabled(False)
        try:
            x = self.enc.layers[0](x, src_mask=mask)
        finally:
            torch.backends.mha.set_fastpath_enabled(prev)
        nq = query.shape[1]
        return x[:, nq:nq + (G - 1) * group].float().mean(1)

    def forward(self, query: torch.Tensor, mem: torch.Tensor, bias: torch.Tensor):
        # query (B, Lq, d); mem (B, G, group, d) with the DONE group last; bias (B, L, L)
        B, G, group, d = mem.shape
        m = mem + self.slot.to(mem.dtype)
        m = torch.cat([m[:, :-1], m[:, -1:] + self.done_type.to(mem.dtype)], dim=1).reshape(B, G * group, d)
        x = torch.cat([query + self.pos.to(query.dtype), m], dim=1)
        mask = bias.to(x.dtype).repeat_interleave(self.heads, dim=0)                       # (B * heads, L, L)
        nq = query.shape[1]
        feat = None
        # The native MHA fast path (eval, no grad, no autocast) casts a FLOAT attn_mask to bool, i.e. every non-zero
        # bias would become "masked" (v7.3 review H1). Disable it for these layers only.
        prev = torch.backends.mha.get_fastpath_enabled()
        torch.backends.mha.set_fastpath_enabled(False)
        try:
            for i, layer in enumerate(self.enc.layers):
                x = layer(x, src_mask=mask)
                if i == 0:
                    feat = x[:, nq:nq + (G - 1) * group].float().mean(1)
        finally:
            torch.backends.mha.set_fastpath_enabled(prev)
        return self.norm(x[:, :nq]), feat


class Scaffold(nn.Module):
    """v7.3 (iv): training-only wide read. S latent queries (+ mean current token) cross-attend to ALL kept key summaries
    s_i + E[r_i] (no window); per-sample token dropout ramps 0 -> 1, and inference always uses the learned null tokens."""

    def __init__(self, d: int = 768, n_tok: int = 4, heads: int = 8):
        super().__init__()
        self.latent = nn.Parameter(torch.randn(n_tok, d) * 0.02)
        self.null = nn.Parameter(torch.randn(n_tok, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln_q = nn.LayerNorm(d)
        self.ln_kv = nn.LayerNorm(d)
        self.ffn = mlp(d, 4 * d, d)
        self.ln_out = nn.LayerNorm(d)

    def forward(self, cur: torch.Tensor, keys: torch.Tensor, valid: torch.Tensor, p_drop: float,
                training: bool) -> torch.Tensor:
        # cur (B, 10, d); keys (n, d) or per-sample (B, n, d) (v7.4: + proprioceptive gap tokens); valid (n,) bool
        # -> (B, S, d)
        B = cur.shape[0]
        null = self.null.unsqueeze(0).expand(B, -1, -1).to(cur.dtype)
        if not training or p_drop >= 1.0:
            # keep every parameter in the graph (DDP) at zero cost
            return null + 0.0 * self.latent.sum() if training else null
        q = self.ln_q(self.latent.unsqueeze(0).to(cur.dtype) + cur.mean(1, keepdim=True))
        kv = self.ln_kv(keys)
        kv = (kv.unsqueeze(0).expand(B, -1, -1) if kv.dim() == 2 else kv).to(q.dtype)
        a, _ = self.attn(q, kv, kv, key_padding_mask=(~valid.bool()).unsqueeze(0).expand(B, -1))
        h = q + a
        h = self.ln_out(h + self.ffn(h))
        if p_drop > 0.0:
            drop = (torch.rand(B, 1, 1, device=cur.device) < p_drop)
            h = torch.where(drop, null.to(h.dtype), h)
        return h


# ----------------------------------------------------------------------------------------- v7.7 key reconstruction
def first_hit_weights(z: torch.Tensor):
    """z (n,) soft keep gates in [0, 1]. Returns (w_next (n, n), left_next (n,), w_prev (n, n), left_prev (n,)).
    w_next[j, i] (i >= j) = z_i prod_{j<=l<i} (1 - z_l): probability that the first kept chunk at or after j is i;
    left_next[j] = prod_{l>=j} (1 - z_l) (no kept chunk at or after j). w_prev[j, i] (i < j) = z_i prod_{i<l<j} (1 - z_l):
    the last kept chunk strictly before j; left_prev[j] = prod_{l<j} (1 - z_l). Each row of w_next sums with left_next to 1
    (likewise prev). With z = 1: w_next = I, w_prev = the sub-diagonal, left_prev = e_0."""
    n = z.shape[0]
    a = 1.0 - z
    idx = torch.arange(n, device=z.device)
    ge = idx.unsqueeze(1) <= idx.unsqueeze(0)                                   # [j, l]: l >= j
    M = torch.where(ge, a.unsqueeze(0).expand(n, n), torch.ones_like(a).unsqueeze(0).expand(n, n))
    C = torch.cumprod(M, dim=1)                                                  # C[j, i] = prod_{j<=l<=i} a_l
    E = torch.cat([torch.ones(n, 1, dtype=z.dtype, device=z.device), C[:, :-1]], dim=1)
    w_next = z.unsqueeze(0) * E * ge.to(z.dtype)
    left_next = C[:, -1]
    lt = idx.unsqueeze(0) < idx.unsqueeze(1)                                     # [j, l]: l < j
    N = torch.where(lt, a.unsqueeze(0).expand(n, n), torch.ones_like(a).unsqueeze(0).expand(n, n))
    Cf = torch.cumprod(torch.flip(N, dims=[1]), dim=1)                          # Cf[j, k] = prod_{l >= n-1-k} N[j, l]
    S = torch.flip(Cf, dims=[1])                                                 # S[j, i] = prod_{i<=l<j} a_l
    S_ext = torch.cat([S, torch.ones(n, 1, dtype=z.dtype, device=z.device)], dim=1)
    w_prev = z.unsqueeze(0) * S_ext[:, 1:] * lt.to(z.dtype)                     # prod_{i<l<j} a_l
    left_prev = S[:, 0]
    return w_next, left_next, w_prev, left_prev


class KeyReconstructor(nn.Module):
    """v7.7 §8.3(b): regenerate a prompt chunk's 20 x 10 normalised actions from the gaps of its first configuration to
    the next and previous kept keys (11-d each) and its gripper width (23-d). The prompt-side 'which' signal."""

    def __init__(self, d_in: int = 23, hidden: int = 256, d_out: int = 200):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, d_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ------------------------------------------------------------------------------------------------ v8.2 effect detector
def effect_cells(f_pre: torch.Tensor, f_post: torch.Tensor, f_cur: torch.Tensor):
    """Per (scene, key, key cell) statistics of one camera (unit-norm coarse features).
    f_pre / f_post (K, N, d) or (B, K, N, d) key frames; f_cur (S, N, d) scene frames.
    -> cells (S, K, N, 4) = [dis, s_post, s_pre, s_post - s_pre] with dis = 1 - cos(pre_x, post_x) and
    s_post = max_y cos(post_x, cur_y) (similarly s_pre); dis (K, N)."""
    dt = f_cur.device.type
    with torch.autocast(device_type=dt, enabled=False):            # fp32: s_post - s_pre is a small difference
        f_pre, f_post, f_cur = f_pre.float(), f_post.float(), f_cur.float()
        dis = 1.0 - (f_pre * f_post).sum(-1)                                          # (K, N)
        s_post = torch.einsum('kxd,syd->skxy', f_post, f_cur).amax(-1)              # (S, K, N)
        s_pre = torch.einsum('kxd,syd->skxy', f_pre, f_cur).amax(-1)
        S = f_cur.shape[0]
        cells = torch.stack([dis.unsqueeze(0).expand(S, -1, -1), s_post, s_pre, s_post - s_pre], dim=-1)
    return cells, dis


class EffectDetector(nn.Module):
    """v8.2 E (design/v8_insight_fable.md §M.2): ONE learned effect function used to compile the prompt (which
    candidate changes persist), to track progress (which keys the live scene shows) and as the window over the keys.
    Per camera and cell x: u_x = MLP([dis, s_post, s_pre, s_post - s_pre]) + pos_x + cam; a learned footprint
    attention a_x = softmax(w^T u_x) pools v_cam = sum_x a_x u_x; g = sigma(MLP([v_cams, gripper gap])) "the scene
    shows the key's POST state rather than its PRE state". The change head reads only dis (no scene): h = sigma(MLP(
    [v^c_cams])) "the world changed pre -> post"; its attention is the key's footprint (merge test, figure).
    No pose gap, no time, no absolute pose."""

    def __init__(self, n_cams: int, n_cells: int, d: int = 64):
        super().__init__()
        self.inp = mlp(4, d, d)
        self.inp_c = mlp(1, d, d)
        self.pos = nn.Parameter(torch.randn(n_cells, d) * 0.02)
        self.cam = nn.Parameter(torch.randn(n_cams, d) * 0.02)
        self.att = nn.Linear(d, 1)
        self.att_c = nn.Linear(d, 1)
        self.head_g = mlp(n_cams * d + 1, 128, 1)
        self.head_c = mlp(n_cams * d, 128, 1)

    def change(self, dis: List[torch.Tensor]):
        """dis: per camera (K, N) -> (h_logit (K,), footprints: per camera (K, N))."""
        vs, foots = [], []
        for c, x in enumerate(dis):
            u = self.inp_c(x.unsqueeze(-1).to(self.pos.dtype)) + self.pos + self.cam[c]
            a = torch.softmax(self.att_c(u).squeeze(-1).float(), dim=-1)
            vs.append((a.unsqueeze(-1).to(u.dtype) * u).sum(-2))
            foots.append(a)
        return self.head_c(torch.cat(vs, dim=-1)).squeeze(-1).float(), foots

    def effect(self, cells: List[torch.Tensor], grip: torch.Tensor) -> torch.Tensor:
        """cells: per camera (..., N, 4); grip (...) gripper gap -> g logit (...)."""
        vs = []
        for c, x in enumerate(cells):
            u = self.inp(x.to(self.pos.dtype)) + self.pos + self.cam[c]
            a = torch.softmax(self.att(u).squeeze(-1).float(), dim=-1)
            vs.append((a.unsqueeze(-1).to(u.dtype) * u).sum(-2))
        z = torch.cat(vs + [grip.unsqueeze(-1).to(vs[0].dtype)], dim=-1)
        return self.head_g(z).squeeze(-1).float()
