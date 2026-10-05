"""Stage-aware bias through the existing BPP decoder's memory_mask interface."""

import math
from typing import Optional

import torch
from torch import nn

from .types import LookupResult, PromptStructure, StageBias, TokenType


def _expand_batch(tensor: torch.Tensor, batch: int) -> torch.Tensor:
    if tensor.shape[0] == 1:
        return tensor.expand(batch, *tensor.shape[1:])
    if tensor.shape[0] != batch:
        raise ValueError("prompt batch must be one or match the query batch")
    return tensor


def build_stage_bias(beta: torch.Tensor, token_type: torch.Tensor,
                     token_transition_id: torch.Tensor, padding_mask: torch.Tensor,
                     *, num_heads: int, num_queries: int, strength: float = 1.0,
                     epsilon: float = 1e-6, active_mask: Optional[torch.Tensor] = None,
                     dtype: Optional[torch.dtype] = None) -> StageBias:
    """Merge all masks into one float [B*heads, Nq, Nm] native MHA bias.

    All-invalid/inactive rows are reported explicitly. They contain -inf masks
    and must be skipped by the decoder, rather than unmasking artificial tokens.
    """
    if beta.ndim != 2 or not beta.is_floating_point():
        raise ValueError("beta must be a floating-point [B, J] tensor")
    if not torch.isfinite(beta).all() or (beta < 0).any():
        raise ValueError("beta must be finite and nonnegative")
    if num_heads < 1 or num_queries < 1 or not math.isfinite(strength) or strength < 0 or not 0 < epsilon < 1:
        raise ValueError("invalid heads, queries, bias strength, or epsilon")
    if token_type.ndim != 2 or token_type.shape != token_transition_id.shape or token_type.shape != padding_mask.shape:
        raise ValueError("token metadata must have matching [Bp, Nm] shapes")
    if token_type.dtype not in (torch.int32, torch.int64) or token_transition_id.dtype not in (torch.int32, torch.int64):
        raise ValueError("token types and transition IDs must be integer tensors")
    if padding_mask.dtype != torch.bool:
        raise ValueError("padding_mask must be bool before merging into float bias")
    batch, n_transitions = beta.shape
    types = _expand_batch(token_type.to(beta.device), batch)
    ids = _expand_batch(token_transition_id.to(beta.device), batch)
    padding = _expand_batch(padding_mask.to(beta.device), batch) | (types == TokenType.PADDING)
    if ((types < TokenType.STATE) | (types > TokenType.PADDING)).any():
        raise ValueError("unknown token type")
    transitions = (types == TokenType.TRANSITION) & ~padding
    neutral = ((types == TokenType.STATE) | (types == TokenType.SINK)) & ~padding
    if (ids[neutral] != -1).any() or ((ids[transitions] < 0) | (ids[transitions] >= n_transitions)).any():
        raise ValueError("state/sink IDs must be -1 and transition IDs must address beta")
    dtype = beta.dtype if dtype is None else dtype
    if not torch.empty((), dtype=dtype).is_floating_point():
        raise ValueError("native MHA attention bias must be floating-point")
    token_bias = torch.zeros(types.shape, device=beta.device, dtype=dtype)
    if n_transitions:
        per_transition = strength * (beta.float() + epsilon).log()
        token_bias = torch.where(transitions, per_transition.gather(1, ids.clamp(min=0, max=n_transitions - 1)).to(dtype), token_bias)
    valid_rows = transitions.any(dim=-1) & (beta.sum(dim=-1) > 0)
    if active_mask is not None:
        if active_mask.shape != (batch,) or active_mask.dtype != torch.bool:
            raise ValueError("active_mask must be a bool [B] tensor")
        valid_rows = valid_rows & active_mask.to(beta.device)
    token_bias = token_bias.masked_fill(padding | ~valid_rows[:, None], float("-inf"))
    bias = token_bias[:, None, None, :].expand(batch, num_heads, num_queries, types.shape[1])
    return StageBias(bias.reshape(batch * num_heads, num_queries, types.shape[1]), valid_rows)


class StageAwarePromptLookup(nn.Module):
    """Reuse an already constructed BPP TransformerDecoderWithAttn unchanged.

    Callers retain the original current-observation positional embedding, passing
    it as `query_position`. This module returns only lookup tokens; the original
    current tokens must still be concatenated/flattened by the observation encoder.
    Rows explicitly marked inactive by the reviewed runtime (completed/stopped,
    invalid observation/history, no legal transition payload, or exhausted
    budget) return zero tokens plus valid_rows=False. Locator/Verifier
    disagreement by itself is *not* an inactive row under the soft-progress
    contract; it keeps acting on the uncommitted requirement distribution.
    """

    def __init__(self, decoder: nn.Module, num_heads: int, *, strength: float = 1.0,
                 epsilon: float = 1e-6, stop_gradient_beta: bool = True):
        super().__init__()
        self.decoder = decoder
        self.num_heads = num_heads
        self.strength = strength
        self.epsilon = epsilon
        self.stop_gradient_beta = stop_gradient_beta
        if any(layer.multihead_attn.num_heads != num_heads for layer in decoder.layers):
            raise ValueError("num_heads must match every native decoder layer")

    def forward(self, current_tokens: torch.Tensor, structure: PromptStructure, beta: torch.Tensor,
                *, query_position: Optional[torch.Tensor] = None,
                active_mask: Optional[torch.Tensor] = None, need_weights: bool = False,
                average_attn_weights: bool = False) -> LookupResult:
        if current_tokens.ndim != 3 or structure.memory.ndim != 3:
            raise ValueError("current tokens and structure memory must be [B, N, D]")
        batch, n_queries, dim = current_tokens.shape
        memory = _expand_batch(structure.memory, batch)
        if beta.shape[0] != batch or memory.shape[-1] != dim or memory.shape[1] != structure.token_type.shape[1]:
            raise ValueError("incompatible query, beta, or memory dimensions")
        if memory.device != current_tokens.device or memory.dtype != current_tokens.dtype:
            raise ValueError("memory and query must have the same device and dtype")
        if beta.device != current_tokens.device:
            raise ValueError("beta must be on the query device")
        if query_position is not None and query_position.shape not in ((1, n_queries, dim), current_tokens.shape):
            raise ValueError("query_position must have shape [1 or B, Nq, D]")
        query = current_tokens if query_position is None else current_tokens + query_position
        beta = beta.detach() if self.stop_gradient_beta else beta
        bias = build_stage_bias(
            beta, structure.token_type, structure.token_transition_id,
            structure.memory_key_padding_mask, num_heads=self.num_heads,
            num_queries=n_queries, strength=self.strength, epsilon=self.epsilon,
            active_mask=active_mask, dtype=current_tokens.dtype,
        )
        output = torch.zeros_like(current_tokens)
        weights = None
        if need_weights:
            weight_shape = (len(self.decoder.layers), batch)
            if not average_attn_weights:
                weight_shape += (self.num_heads,)
            weights = current_tokens.new_zeros(weight_shape + (n_queries, memory.shape[1]))
        rows = bias.valid_rows.nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            return LookupResult(output, bias.valid_rows, weights)
        padding = _expand_batch(structure.memory_key_padding_mask.to(memory.device), batch)
        padding = padding | (_expand_batch(structure.token_type.to(memory.device), batch) == TokenType.PADDING)
        # Padding payloads may be arbitrary; zero them before both K and V products.
        memory = memory.masked_fill(padding[..., None], 0)
        if not torch.isfinite(memory[rows]).all() or not torch.isfinite(query[rows]).all():
            raise ValueError("valid memory/query tokens must be finite")
        mask = bias.attention_mask.reshape(batch, self.num_heads, n_queries, memory.shape[1])[rows]
        result = self.decoder(
            tgt=query[rows], memory=memory[rows],
            memory_mask=mask.reshape(-1, n_queries, memory.shape[1]),
            memory_key_padding_mask=None, need_weights=need_weights,
            average_attn_weights=average_attn_weights,
        )
        if need_weights:
            encoded, selected_weights = result
            weights = weights.index_copy(1, rows, selected_weights)
        else:
            encoded = result
        output = output.index_copy(0, rows, encoded)
        return LookupResult(output, bias.valid_rows, weights)
