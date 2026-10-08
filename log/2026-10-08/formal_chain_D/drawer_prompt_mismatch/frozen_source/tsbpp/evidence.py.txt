"""Prompt-local state and effect heads (method specification M7--M9).

Inputs are features of observed history, never future query frames or labels.
Feature extraction and observation/action time alignment are caller contracts.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from behavior_prompting.train_network.model.common.transformer_decoder_with_attention import (
    TransformerDecoderLayerWithAttn, TransformerDecoderWithAttn,
)


def time_encoding(offset: Tensor, dim: int) -> Tensor:
    """Sinusoidal encoding with no learned maximum sequence length."""
    if dim % 2:
        raise ValueError("Embedding dimension must be even")
    scale = torch.exp(torch.arange(0, dim, 2, device=offset.device,
                                   dtype=torch.float32) * (-math.log(10000.0) / dim))
    angle = offset.float().unsqueeze(-1) * scale
    return torch.stack((angle.sin(), angle.cos()), dim=-1).flatten(-2)


def make_decoder(dim: int, heads: int, layers: int) -> nn.Module:
    layer = TransformerDecoderLayerWithAttn(
        dim, heads, dim_feedforward=4 * dim, dropout=0,
        activation="gelu", batch_first=True, norm_first=True,
    )
    return TransformerDecoderWithAttn(layer, layers)


class ExecutionEvidenceEncoder(nn.Module):
    def __init__(self, dim: int = 768, heads: int = 8,
                 layers: int = 2, evidence_queries: int = 4):
        super().__init__()
        self.dim = dim
        layer = nn.TransformerEncoderLayer(
            dim, heads, 4 * dim, dropout=0, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        # The last query reads persistent state; the others read execution evidence.
        self.queries = nn.Parameter(torch.randn(1, evidence_queries + 1, dim) * 0.02)
        self.readout = make_decoder(dim, heads, 1)
        self.reference_role = nn.Parameter(torch.randn(dim) * 0.02)

    def forward(self, tokens: Tensor, offsets: Tensor, valid: Tensor, reference_mask: Tensor,
                *, current_tokens: Tensor | None = None):
        """tokens[B,W,M,D], relative seconds[B,W], valid[B,W,M], reference[B,W].

        Invalid tokens are masked before attention. Empty histories
        return zero representations with usable=False, never fabricated evidence.
        The reference role conditions effect readout only. The persistent-state
        query reads the same unmarked contextual history for every attempt role.
        """
        if tokens.ndim != 4 or tokens.shape[-1] != self.dim:
            raise ValueError("Expected history tokens [B,W,M,D]")
        if offsets.shape != tokens.shape[:2] or valid.shape != tokens.shape[:3]:
            raise ValueError("History offsets/validity do not match token axes")
        if valid.dtype != torch.bool:
            raise TypeError("History validity must be bool")
        if current_tokens is not None and (current_tokens.ndim != 3
                or current_tokens.shape[0] != tokens.shape[0]
                or current_tokens.shape[-1] != self.dim or not current_tokens.shape[1]):
            raise ValueError('Current state must use native query tokens [B,N,D]')
        active_frames = valid.any(-1)
        if reference_mask.shape != tokens.shape[:2] or reference_mask.dtype != torch.bool:
            raise ValueError("Attempt reference must be explicit bool [B,W]")
        if (reference_mask & ~active_frames).any() or (reference_mask.sum(-1) > 1).any():
            raise ValueError("Each row has at most one actually observed attempt reference")
        if not torch.isfinite(offsets[active_frames]).all() or (offsets[active_frames] > 0).any():
            raise ValueError("History must contain only finite, observed offsets <= 0")
        # Mask before addition: invalid data may contain arbitrary values or NaNs.
        tokens = tokens.masked_fill(~valid.unsqueeze(-1), 0)
        clean_offsets = offsets.masked_fill(~active_frames, 0)
        encoded = tokens + time_encoding(clean_offsets, self.dim).to(tokens.dtype).unsqueeze(2)
        usable = valid.flatten(1).any(-1)
        rows = usable.nonzero(as_tuple=True)[0]
        output = (self.queries * 0).expand(tokens.shape[0], -1, -1).clone()
        if rows.numel():
            padding = ~valid.flatten(1)[rows]
            contextual = self.temporal(encoded.flatten(1, 2)[rows], src_key_padding_mask=padding)
            contextual = contextual.masked_fill(padding[..., None], 0)
            roles = reference_mask[..., None].expand_as(valid).flatten(1)[rows]
            effect_memory = contextual + roles[..., None].to(contextual.dtype) * self.reference_role.to(contextual.dtype)
            effect = self.readout(self.queries[:, :-1].expand(len(rows), -1, -1), effect_memory,
                                  memory_key_padding_mask=padding)
            state = (self.readout(self.queries[:, -1:].expand(len(rows), -1, -1), contextual,
                    memory_key_padding_mask=padding) if current_tokens is None else
                    effect.new_zeros(len(rows), 1, self.dim))
            output = output.to(effect.dtype).index_copy(0, rows, torch.cat((effect, state), 1))
        if current_tokens is not None:
            state = self.readout(self.queries[:, -1:].expand(tokens.shape[0], -1, -1), current_tokens)
            output = torch.cat((output[:, :-1], state.to(output.dtype)), 1)
        return {"evidence": output[:, :-1], "state": output[:, -1], "usable": usable}


class PromptStateLocator(nn.Module):
    def __init__(self, dim: int = 768, hidden: int = 256):
        super().__init__()
        self.compare = nn.Sequential(nn.Linear(3 * dim, dim), nn.GELU(),
                                     nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, state: Tensor, prototypes: Tensor, valid: Tensor):
        if prototypes.ndim != 3 or state.shape != (prototypes.shape[0], prototypes.shape[2]):
            raise ValueError("Expected state[B,D] and prompt states[B,J+1,D]")
        if valid.shape != prototypes.shape[:2] or valid.dtype != torch.bool:
            raise ValueError("Invalid prompt state mask")
        clean = prototypes.masked_fill(~valid.unsqueeze(-1), 0)
        query = state[:, None].expand_as(clean)
        logits = self.compare(torch.cat((query, clean, query * clean), -1)).squeeze(-1)
        usable = valid.any(-1)
        masked = logits.masked_fill(~valid, -torch.inf)
        safe = torch.where(usable[:, None], masked, torch.zeros_like(masked))
        probabilities = safe.softmax(-1).masked_fill(~valid, 0)
        return {"logits": masked, "probabilities": probabilities, "usable": usable}


class PromptEffectVerifier(nn.Module):
    def __init__(self, dim: int = 768, heads: int = 8,
                 layers: int = 2, hidden: int = 256, *,
                 interface_normalization: str = "none", normalization_eps: float = 1e-5):
        super().__init__()
        if interface_normalization not in {"none", "layer_norm"}:
            raise ValueError('Choose explicit none or layer_norm Verifier interfaces')
        if not math.isfinite(normalization_eps) or normalization_eps <= 0:
            raise ValueError('Verifier normalization epsilon must be finite and positive')
        self.interface_normalization = interface_normalization
        self.normalization_eps = float(normalization_eps)
        self.compare = make_decoder(dim, heads, layers)
        self.score = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, 1))
        # A reviewed network candidate, NOT an equivalent numerical patch.
        # Keeping names outside score preserves score.0 / score.2 provenance.
        # No logit clipping, hidden-channel deletion, new labels or new teacher.
        self.memory_norm = (nn.LayerNorm(dim, eps=normalization_eps)
            if interface_normalization == "layer_norm" else nn.Identity())
        self.score_input_norm = (nn.LayerNorm(dim, eps=normalization_eps)
            if interface_normalization == "layer_norm" else nn.Identity())

    def forward(self, interactions: Tensor, evidence: Tensor,
                transition_valid: Tensor, evidence_valid: Tensor):
        """g[B,J,K,D] queries e[B,E,D]; output logits and explicit validity."""
        if interactions.ndim != 4 or evidence.ndim != 3:
            raise ValueError("Expected g[B,J,K,D] and e[B,E,D]")
        batch, stages, count, dim = interactions.shape
        if evidence.shape[0] != batch or evidence.shape[-1] != dim:
            raise ValueError("Prompt and evidence batches/dimensions disagree")
        if transition_valid.shape != (batch, stages) or evidence_valid.shape != evidence.shape[:2]:
            raise ValueError("Invalid effect masks")
        if transition_valid.dtype != torch.bool or evidence_valid.dtype != torch.bool:
            raise TypeError("Effect masks must be bool")
        valid = transition_valid & evidence_valid.any(-1, keepdim=True)
        flat = interactions.reshape(batch * stages, count, dim)
        memory = evidence[:, None].expand(-1, stages, -1, -1).reshape(batch * stages, -1, dim)
        memory_valid = evidence_valid[:, None].expand(-1, stages, -1).reshape(batch * stages, -1)
        selected = valid.flatten().nonzero(as_tuple=True)[0]
        # Zero placeholders remain explicitly invalid and cannot be used as labels.
        logits = flat.flatten(1)[:, :0].sum(-1)
        if selected.numel():
            selected_valid = memory_valid[selected]
            memory = memory[selected].masked_fill(~selected_valid.unsqueeze(-1), 0)
            memory = self.memory_norm(memory)
            # Affine normalization must not turn padded memory into evidence.
            memory = memory.masked_fill(~selected_valid.unsqueeze(-1), 0)
            decoded = self.compare(flat[selected], memory,
                                   memory_key_padding_mask=~selected_valid)
            values = self.score(self.score_input_norm(decoded.mean(1))).squeeze(-1)
            # CUDA autocast may emit bf16 scores with fp32 residual tokens.
            # Preserve the output contract and gradient path through the cast.
            logits = logits.index_copy(0, selected, values.to(logits.dtype))
        return {"logits": logits.reshape(batch, stages), "valid": valid}
