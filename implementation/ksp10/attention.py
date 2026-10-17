"""KSP v10 B: relative-coordinate memory decoder (spec §5.2-§5.4, §4.7). Server only (torch).

TaskCoordRoPE        partial rotary embedding on the first d_rope = 32 dims of each 96-d head (16 frequency pairs,
                     periods geometric in [0.5, 16]); angle theta_j(p) = omega_j p (tables: ksp10.layout).
PairedCrossAttention nn.MultiheadAttention with K = W_k keys, V = W_v values (addressing / read-out split), RoPE on q
                     (angle p_t) and K (angle p_keys; sink columns use p_t -> delta 0), an additive logit bias
                     (-log n_dup, v9 bias), boolean key padding. Parameters are nn.MultiheadAttention's (same state-dict
                     names as BPP's decoder). With keys IS values, no RoPE and no bias it calls
                     nn.MultiheadAttention.forward exactly as BPP's TransformerDecoderLayerWithAttn does
                     (need_weights=True, same op order, same dropout draws) -> the regression path is BPP's numerics.
                     Otherwise: torch SDPA (attn_mask = bias + padding) or, when weights are needed, an explicit softmax.
KSP10DecoderLayer    self-attention over the query tokens (no RoPE) -> PairedCrossAttention -> FFN; norm_first,
                     GELU, the attribute names of nn.TransformerDecoderLayer (BPP checkpoints / Stage 0 load as is).
KSP10Decoder         6 layers; returns the stacked per-layer cross-attention weights (L, B, [H,] Lq, M) like BPP's
                     TransformerDecoderWithAttn; also accepts BPP's call (tgt, memory, memory_key_padding_mask, ...).
PromptSelfEncoder    optional 2 x TransformerEncoderLayer-equivalent with RoPE(p) self-attention over the prompt tokens
                     {S_i} u {M_i} u {e_k} (S_i, M_i share p_i, e_k uses p_e); norm_first, FFN 3072, dropout 0.1.
"""

from __future__ import annotations

import copy
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import layout as LY


class TaskCoordRoPE(nn.Module):
    """Partial rotary embedding over task coordinates (no parameters; the frequency table is a non-persistent
    buffer, so checkpoints carry nothing)."""

    def __init__(self, head_dim: int, d_rope: int = 32, period_min: float = 0.5, period_max: float = 16.0):
        super().__init__()
        if d_rope % 2 or d_rope > head_dim or d_rope <= 0:
            raise ValueError(f'd_rope must be even and <= head_dim ({head_dim}), got {d_rope}')
        self.head_dim, self.d_rope, self.half = int(head_dim), int(d_rope), int(d_rope) // 2
        self.register_buffer('omega', torch.as_tensor(LY.rope_omegas(d_rope, period_min, period_max),
                                                      dtype=torch.float32), persistent=False)

    def angles(self, p: torch.Tensor) -> torch.Tensor:
        """p (...,) -> (..., d_rope / 2) float32 angles."""
        return p.float()[..., None] * self.omega

    def rotate(self, x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
        """x (..., head_dim), angles broadcastable to (..., d_rope / 2). Rotation in float32, result in x's dtype."""
        h = self.half
        xr = x[..., :2 * h].float()
        x1, x2 = xr[..., :h], xr[..., h:]
        c, s = torch.cos(angles), torch.sin(angles)
        rot = torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1).to(x.dtype)
        return torch.cat([rot, x[..., 2 * h:]], -1)


def _angles_for(rope: TaskCoordRoPE, p: torch.Tensor, B: int, L: int) -> torch.Tensor:
    """Positions (B,) (one per row: the query side of the cross-attention) or (B, L) (per token) -> angles shaped
    (B, 1, 1 | L, half) for (B, H, L, d) tensors."""
    p = torch.as_tensor(p)
    if p.dim() == 0:
        p = p.reshape(1).expand(B)
    if p.dim() == 1:
        return rope.angles(p).view(p.shape[0], 1, 1, -1)
    return rope.angles(p).view(p.shape[0], 1, p.shape[1], -1)


class PairedCrossAttention(nn.MultiheadAttention):
    """Cross-attention over a key / value memory with task-coordinate RoPE and an additive logit bias (spec §5.3-§5.4).
    batch_first only."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0, rope: Optional[TaskCoordRoPE] = None):
        super().__init__(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.rope = rope
        # Shape-only bypass (plain attribute, not a parameter / buffer): when True, _paired applies NO rotation
        # (identity = delta p 0 everywhere) and does not need p_q / p_keys. Only KSP10ObsEncoder._shape_pass() turns it
        # on, around BPP's output_shape() dummy forward (native call: memory=, no task coordinates); never set during
        # a real training / eval forward.
        self.rope_bypass = False

    def forward(self, query, keys, values=None, *, p_q=None, p_keys=None, key_is_sink=None, logit_bias=None,
                key_padding_mask=None, need_weights: bool = False, average_attn_weights: bool = False,
                force_paired: bool = False):
        """query (B, Lq, D); keys / values (Bk, M, D) with Bk in {1, B}; p_q (B,) or (B, Lq); p_keys (Bk, M);
        key_is_sink (Bk, M) bool (those columns are rotated with p_q -> delta 0); logit_bias (Bb, M) float
        (Bb in {1, B}); key_padding_mask (Bk | B, M) bool (True = ignore). -> (out (B, Lq, D), weights or None);
        weights (B, H, Lq, M) or head-averaged (B, Lq, M)."""
        if values is None:
            values = keys
        if values is keys and self.rope is None and logit_bias is None and not force_paired:
            # = BPP's TransformerDecoderLayerWithAttn._mha_block (need_weights=True always, then optionally dropped)
            B = query.shape[0]
            if keys.shape[0] != B:
                keys = keys.expand(B, -1, -1)
                if key_padding_mask is not None and key_padding_mask.shape[0] != B:
                    key_padding_mask = key_padding_mask.expand(B, -1)
            out, w = super().forward(query, keys, keys, key_padding_mask=key_padding_mask, need_weights=True,
                                     attn_mask=None, average_attn_weights=average_attn_weights, is_causal=False)
            return out, (w if need_weights else None)
        return self._paired(query, keys, values, p_q, p_keys, key_is_sink, logit_bias, key_padding_mask,
                            need_weights, average_attn_weights)

    def _project(self, x, w, b, n_rows):
        H, dh = self.num_heads, self.head_dim
        y = F.linear(x, w, b)
        return y.view(n_rows, x.shape[1], H, dh).transpose(1, 2)              # (rows, H, L, dh)

    def _paired(self, query, keys, values, p_q, p_keys, key_is_sink, logit_bias, key_padding_mask, need_weights,
                average_attn_weights):
        B, Lq, D = query.shape
        Bk, M, _ = keys.shape
        w_q, w_k, w_v = self.in_proj_weight.chunk(3)
        if self.in_proj_bias is not None:
            b_q, b_k, b_v = self.in_proj_bias.chunk(3)
        else:
            b_q = b_k = b_v = None
        q = self._project(query, w_q, b_q, B)
        k = self._project(keys, w_k, b_k, Bk)
        v = self._project(values, w_v, b_v, values.shape[0])
        if self.rope is not None and not self.rope_bypass:
            if p_q is None or p_keys is None:
                raise ValueError('RoPE needs p_q and p_keys')
            p_q = torch.as_tensor(p_q, device=query.device, dtype=torch.float32)
            q = self.rope.rotate(q, _angles_for(self.rope, p_q, B, Lq))
            pk = torch.as_tensor(p_keys, device=query.device, dtype=torch.float32)
            if pk.dim() == 1:
                pk = pk.unsqueeze(0)
            if key_is_sink is not None:
                if p_q.dim() != 1:
                    raise ValueError('sink columns need one query position per row (p_q (B,))')
                sink = torch.as_tensor(key_is_sink, device=query.device, dtype=torch.bool)
                if sink.dim() == 1:
                    sink = sink.unsqueeze(0)
                pk = torch.where(sink, p_q[:, None], pk.expand(B, -1)) if bool(sink.any()) else pk
            if pk.shape[0] != k.shape[0]:
                k = k.expand(pk.shape[0], -1, -1, -1)
            k = self.rope.rotate(k, self.rope.angles(pk)[:, None])
        if k.shape[0] != B:
            k = k.expand(B, -1, -1, -1)
        if v.shape[0] != B:
            v = v.expand(B, -1, -1, -1)
        mask = None
        if logit_bias is not None:
            lb = torch.as_tensor(logit_bias, device=query.device, dtype=torch.float32)
            mask = (lb.unsqueeze(0) if lb.dim() == 1 else lb)[:, None, None, :]
        if key_padding_mask is not None:
            kp = torch.as_tensor(key_padding_mask, device=query.device, dtype=torch.bool)
            kp = (kp.unsqueeze(0) if kp.dim() == 1 else kp)[:, None, None, :]
            pad = torch.zeros(kp.shape, device=query.device, dtype=torch.float32).masked_fill(kp, float('-inf'))
            mask = pad if mask is None else mask + pad
        p_drop = float(self.dropout) if self.training else 0.0
        weights = None
        if need_weights:
            logits = torch.matmul(q, k.transpose(-2, -1)).float() * (1.0 / math.sqrt(self.head_dim))
            if mask is not None:
                logits = logits + mask
            attn = torch.softmax(logits, dim=-1)
            weights = attn
            attn = F.dropout(attn, p=p_drop, training=p_drop > 0)
            out = torch.matmul(attn.to(v.dtype), v)
        else:
            if mask is not None:
                mask = mask.to(q.dtype).expand(B, 1, Lq, M) if mask.shape[0] in (1, B) else mask
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p_drop)
        out = out.transpose(1, 2).reshape(B, Lq, D)
        out = self.out_proj(out)
        if weights is not None and average_attn_weights:
            weights = weights.mean(1)
        return out, weights


class KSP10DecoderLayer(nn.Module):
    """norm_first decoder layer with the parameter names of nn.TransformerDecoderLayer (BPP R1 / Stage 0 decoder
    weights load unchanged): self_attn, multihead_attn, linear1, linear2, norm1-3."""

    def __init__(self, d_model: int = 768, nhead: int = 8, dim_feedforward: int = 3072, dropout: float = 0.1,
                 rope: Optional[TaskCoordRoPE] = None, layer_norm_eps: float = 1e-5):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.multihead_attn = PairedCrossAttention(d_model, nhead, dropout=dropout, rope=rope)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm_first = True
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm3 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.activation = F.gelu

    def forward(self, x, keys, values=None, *, p_q=None, p_keys=None, key_is_sink=None, logit_bias=None,
                key_padding_mask=None, need_weights: bool = False, average_attn_weights: bool = False):
        h = self.norm1(x)
        x = x + self.dropout1(self.self_attn(h, h, h, attn_mask=None, key_padding_mask=None, is_causal=False,
                                             need_weights=False)[0])
        ca, w = self.multihead_attn(self.norm2(x), keys, values, p_q=p_q, p_keys=p_keys, key_is_sink=key_is_sink,
                                    logit_bias=logit_bias, key_padding_mask=key_padding_mask,
                                    need_weights=need_weights, average_attn_weights=average_attn_weights)
        x = x + self.dropout2(ca)
        x = x + self.dropout3(self.linear2(self.dropout(self.activation(self.linear1(self.norm3(x))))))
        return x, w


class KSP10Decoder(nn.Module):
    """Stack of KSP10DecoderLayer (state-dict compatible with BPP's TransformerDecoderWithAttn: layers.i.*)."""

    def __init__(self, layer: KSP10DecoderLayer, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(int(num_layers))])
        self.num_layers = int(num_layers)
        self.norm = None

    @classmethod
    def from_bpp(cls, native, rope: Optional[TaskCoordRoPE] = None) -> 'KSP10Decoder':
        """Same widths and the SAME weights as BPP's decoder `native` (TransformerDecoderWithAttn)."""
        l0 = native.layers[0]
        layer = KSP10DecoderLayer(d_model=l0.linear1.in_features, nhead=l0.self_attn.num_heads,
                                  dim_feedforward=l0.linear1.out_features, dropout=float(l0.dropout.p), rope=rope,
                                  layer_norm_eps=float(l0.norm1.eps))
        if not getattr(l0, 'norm_first', True):
            raise ValueError('BPP decoder is norm_first; got a post-norm decoder')
        if getattr(l0, 'activation', F.gelu) is not F.gelu:
            raise ValueError('BPP decoder uses GELU (activation="gelu")')
        dec = cls(layer, len(native.layers))
        missing, unexpected = dec.load_state_dict(native.state_dict(), strict=True)
        if native.norm is not None:
            raise ValueError('BPP decoder has no final norm')
        return dec

    def forward(self, tgt, memory=None, memory_key_padding_mask=None, need_weights: bool = False,
                average_attn_weights: bool = False, *, keys=None, values=None, p_q=None, p_keys=None,
                key_is_sink=None, logit_bias=None, tgt_mask=None, **unused):
        if memory is not None:                     # BPP's call: memory = keys = values
            keys = values = memory
            key_padding_mask = memory_key_padding_mask
            if key_padding_mask is not None and key_padding_mask.dtype != torch.bool:
                raise ValueError('KSP10Decoder: pass a float bias as logit_bias, not as memory_key_padding_mask')
        else:
            key_padding_mask = memory_key_padding_mask
        if tgt_mask is not None:
            raise ValueError('KSP10Decoder: no target mask (the query tokens attend to each other freely, as BPP)')
        x = tgt
        ws = []
        for layer in self.layers:
            x, w = layer(x, keys, values, p_q=p_q, p_keys=p_keys, key_is_sink=key_is_sink, logit_bias=logit_bias,
                         key_padding_mask=key_padding_mask, need_weights=need_weights,
                         average_attn_weights=average_attn_weights)
            if need_weights:
                ws.append(w)
        if need_weights:
            return x, torch.stack(ws, dim=0)
        return x


class RoPEEncoderLayer(nn.Module):
    """TransformerEncoderLayer-equivalent (norm_first, ReLU = the PyTorch / BPP prompt-encoder default) whose
    self-attention is a PairedCrossAttention with RoPE over the tokens' own task coordinates.      # FABLE-REVIEW"""

    def __init__(self, d_model: int = 768, nhead: int = 8, dim_feedforward: int = 3072, dropout: float = 0.1,
                 rope: Optional[TaskCoordRoPE] = None, layer_norm_eps: float = 1e-5):
        super().__init__()
        self.self_attn = PairedCrossAttention(d_model, nhead, dropout=dropout, rope=rope)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm_first = True
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = F.relu

    def forward(self, x, p=None, key_padding_mask=None):
        h = self.norm1(x)
        sa, _ = self.self_attn(h, h, h, p_q=p, p_keys=p, key_padding_mask=key_padding_mask, force_paired=True)
        x = x + self.dropout1(sa)
        return x + self.dropout2(self.linear2(self.dropout(self.activation(self.linear1(self.norm2(x))))))


class PromptSelfEncoder(nn.Module):
    """§4.7: n_layers x RoPE(p) self-attention over the prompt tokens before the key / value re-pairing."""

    def __init__(self, n_layers: int = 2, d_model: int = 768, nhead: int = 8, dim_feedforward: int = 3072,
                 dropout: float = 0.1, rope: Optional[TaskCoordRoPE] = None):
        super().__init__()
        self.layers = nn.ModuleList([RoPEEncoderLayer(d_model, nhead, dim_feedforward, dropout, rope)
                                     for _ in range(int(n_layers))])

    def forward(self, x, p=None, key_padding_mask=None):
        """x (B, T, D), p (B, T) task coordinates (ignored without RoPE), key_padding_mask (B, T) bool."""
        for layer in self.layers:
            x = layer(x, p, key_padding_mask)
        return x


__all__ = ['TaskCoordRoPE', 'PairedCrossAttention', 'KSP10DecoderLayer', 'KSP10Decoder', 'RoPEEncoderLayer',
           'PromptSelfEncoder']
