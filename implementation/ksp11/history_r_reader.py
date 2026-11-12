"""Short-history queries over all event correspondences; no native BPP imports.

The static candidate memory is prompt-only. Dynamic keys read detached r;
values keep the correspondence gradient. Each camera outputs explicit_max
slots; legacy mode reserves its last slot for the kappa-weighted random summary.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from . import keyframes as KF


def sinusoidal(x: torch.Tensor, dim: int) -> torch.Tensor:
    freq = torch.exp(torch.arange(0, dim, 2, device=x.device, dtype=torch.float32)
                     * (-math.log(10000.0) / dim))
    angle = x.float().unsqueeze(-1) * freq
    return torch.stack((angle.sin(), angle.cos()), dim=-1).flatten(-2)


def _encoder(dim, heads, layers):
    block = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.0,
                                       activation='gelu', batch_first=True, norm_first=True)
    return nn.TransformerEncoder(block, layers, norm=nn.LayerNorm(dim),
                                 enable_nested_tensor=False)


class ShortHistoryRReader(nn.Module):
    def __init__(self, cfg: dict, d_model: int, d_feat: int, n_modalities: int = 5):
        super().__init__()
        d = int(cfg['r_reader_dim'])
        heads = int(cfg['r_reader_heads'])
        self.dim, self.value_dim, self.n_modalities = d, int(d_model), int(n_modalities)
        self.random_summary = cfg.get('r_only', 'off') != 'on'
        self.n_slots = int(cfg['explicit_max']) - int(self.random_summary)
        self.history_norm = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_modalities)])
        self.history_proj = nn.ModuleList([nn.Linear(d_model, d) for _ in range(n_modalities)])
        self.modality = nn.Embedding(n_modalities, d)
        self.time_proj = nn.Linear(d, d, bias=False)
        self.state_token = nn.Parameter(torch.empty(1, 1, d))
        self.history_encoder = _encoder(d, heads, int(cfg['r_history_layers']))
        self.h_norm, self.h_proj = nn.LayerNorm(d_model), nn.Linear(d_model, d)
        self.region_norm, self.region_proj = nn.LayerNorm(d_feat), nn.Linear(d_feat, d)
        self.kind_embedding = nn.Embedding(len(KF.KINDS), d)
        self.view_embedding = nn.Embedding(2, d)
        self.order_proj = nn.Linear(d, d, bias=False)
        self.candidate_encoder = _encoder(d, heads, int(cfg['r_candidate_layers']))
        self.r_key_norm = nn.LayerNorm(d_model)
        self.key_mlp = nn.Sequential(nn.Linear(d + d_model, d), nn.GELU(), nn.Linear(d, d))
        self.key_norm = nn.LayerNorm(d)
        self.q_proj = nn.Linear(d, d)
        self.slot_queries = nn.Parameter(torch.empty(2, self.n_slots, d))
        self.null_key = nn.Parameter(torch.empty(2, 1, d))
        self.reset_parameters()

    def reset_parameters(self):
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.xavier_uniform_(mod.weight)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.MultiheadAttention):
                nn.init.xavier_uniform_(mod.in_proj_weight)
                if mod.in_proj_bias is not None:
                    nn.init.zeros_(mod.in_proj_bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, std=0.02)
        nn.init.normal_(self.state_token, std=0.02)
        if not self.random_summary and self.n_slots == 1:
            # Preserve the four-slot draw so shared null_key initialization and
            # the following RNG state remain identical in a paired comparison.
            initial_queries = self.slot_queries.new_empty(2, len(KF.EXPLICIT_KINDS), self.dim)
            nn.init.normal_(initial_queries, std=0.02)
            with torch.no_grad():
                self.slot_queries.copy_(initial_queries[:, :1])
        else:
            nn.init.normal_(self.slot_queries, std=0.02)
        nn.init.normal_(self.null_key, std=0.02)

    def zero_touch(self):
        # Empty event sets must still participate in ordinary DDP backward.
        return sum(p.reshape(-1)[0] * 0.0 for p in self.parameters() if p.requires_grad)

    def encode_history(self, features, offsets, valid):
        """features [B,L,M,D], offsets [B,L], valid [B,L] or [B,L,M]."""
        if features.ndim != 4 or features.shape[2:] != (self.n_modalities, self.value_dim):
            raise ValueError('history features must be [B,L,modalities,value_dim]')
        if valid.ndim == 2:
            valid = valid[..., None].expand(-1, -1, self.n_modalities)
        if valid.shape != features.shape[:-1] or offsets.shape != features.shape[:2]:
            raise ValueError('history masks/times do not match features')
        valid = valid.bool()
        active = valid.any(-1)
        if not active.any(-1).all() or not torch.isfinite(offsets[active]).all() or (offsets[active] > 0).any():
            raise ValueError('history requires actual, finite observations at or before the current time')
        clean = features.detach().masked_fill(~valid[..., None], 0)
        if not torch.isfinite(clean).all():
            raise ValueError('non-finite valid history feature')
        x = torch.stack([proj(norm(clean[:, :, m])) for m, (norm, proj) in
                         enumerate(zip(self.history_norm, self.history_proj))], dim=2)
        time = self.time_proj(sinusoidal(offsets.masked_fill(~active, 0), self.dim).to(x.dtype))
        x = x + self.modality.weight[None, None].to(x.dtype) + time[:, :, None]
        x = x.masked_fill(~valid[..., None], 0).flatten(1, 2)
        state = self.state_token.to(x.dtype).expand(x.shape[0], -1, -1)
        padding = torch.cat([torch.zeros(x.shape[0], 1, dtype=torch.bool, device=x.device),
                             ~valid.flatten(1, 2)], dim=1)
        return self.history_encoder(torch.cat([state, x], dim=1),
                                    src_key_padding_mask=padding)[:, 0]

    def compile_memory(self, h, region, kinds, candidate_ids, order, view: int):
        """Input rows follow this view's correspondence order, including random."""
        event = torch.zeros_like(kinds, dtype=torch.bool)
        for kind in KF.EXPLICIT_KINDS:
            event |= kinds == KF.type_index(kind)
        if not self.random_summary and not bool(event.all()):
            raise ValueError('R-only memory requires structural events only (no random/first/last)')
        rows = torch.nonzero(event).flatten()
        ids = candidate_ids[rows]
        if not len(rows):
            static = h.new_zeros((0, self.dim))
        else:
            e = (self.h_proj(self.h_norm(h[rows].detach()))
                 + self.region_proj(self.region_norm(region[rows].detach()))
                 + self.kind_embedding(kinds[rows])
                 + self.order_proj(sinusoidal(order[rows], self.dim).to(h.dtype))
                 + self.view_embedding.weight[int(view)])
            static = self.candidate_encoder(e[None])[0]
        return dict(static=static, candidate_ids=ids, corr_rows=rows,
                    order=order[rows], kinds=kinds[rows])

    def read_view(self, state, memory, r, kappa, kinds, view: int, eps: float = 1e-8):
        """Return [B,explicit_max,D] slots, validity, and attention including the null column."""
        rows = memory['corr_rows']
        selected = r[:, rows]
        kap = kappa[:, rows]
        valid = torch.isfinite(selected).all(-1) & torch.isfinite(kap) & (kap > 0)
        selected = selected.masked_fill(~valid[..., None], 0)
        B = int(r.shape[0])
        static = memory['static'][None].expand(B, -1, -1)
        keys = self.key_norm(self.key_mlp(torch.cat(
            [static, self.r_key_norm(selected.detach())], dim=-1)))
        null = self.key_norm(self.null_key[int(view)]).expand(B, -1, -1)
        keys = torch.cat([keys, null], dim=1)
        values = torch.cat([selected, r.new_zeros(B, 1, self.value_dim)], dim=1)
        allowed = torch.cat([valid, torch.ones(B, 1, dtype=torch.bool, device=r.device)], dim=1)
        queries = self.q_proj(state)[:, None] + self.slot_queries[int(view)][None]
        with torch.autocast(device_type=r.device.type, enabled=False):
            logits = torch.einsum('bsd,bcd->bsc', queries.float(), keys.float()) / math.sqrt(self.dim)
            weights = logits.masked_fill(~allowed[:, None], -torch.inf).softmax(-1)
            slots = torch.einsum('bsc,bcd->bsd', weights, values.float()).to(r.dtype)
        if not self.random_summary:
            if bool((kinds == KF.type_index('random')).any()):
                raise ValueError('R-only read received a random candidate')
            slots = slots + self.zero_touch().to(slots.dtype)
            best = weights.argmax(-1)
            chosen = (rows[best.clamp_max(len(rows) - 1)].masked_fill(best == len(rows), -1)
                      if len(rows) else torch.full_like(best, -1))
            return slots, dict(valid=valid.any(-1, keepdim=True).expand(-1, self.n_slots), chosen=chosen,
                               r_weights=weights, r_candidate_ids=memory['candidate_ids'],
                               r_order=memory['order'], r_candidate_valid=valid)
        random_rows = torch.nonzero(kinds == KF.type_index('random')).flatten()
        if len(random_rows):
            w = kappa[:, random_rows].to(r.dtype)
            random_slot = ((w[..., None] * r[:, random_rows]).sum(1)
                           / (w.sum(1, keepdim=True) + eps))
        else:
            random_slot = r.new_zeros(B, self.value_dim)
        slots = torch.cat([slots, random_slot[:, None]], dim=1) + self.zero_touch().to(r.dtype)
        slot_valid = torch.cat([valid.any(-1, keepdim=True).expand(-1, self.n_slots),
                                torch.full((B, 1), bool(len(random_rows)),
                                           dtype=torch.bool, device=r.device)], dim=1)
        best = weights.argmax(-1)
        if len(rows):
            chosen = rows[best.clamp_max(len(rows) - 1)]
            chosen = chosen.masked_fill(best == len(rows), -1)
        else:
            chosen = torch.full_like(best, -1)
        return slots, dict(valid=slot_valid, chosen=chosen, r_weights=weights,
                           r_candidate_ids=memory['candidate_ids'], r_order=memory['order'],
                           r_candidate_valid=valid)
