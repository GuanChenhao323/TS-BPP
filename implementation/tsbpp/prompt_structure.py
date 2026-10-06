"""Predicted boundaries and ordered selected-evidence pooling (M5/M6/M11).

One unpadded prompt is encoded at a time. Contextual features only determine
gates/boundaries: cross-attention values are gated LOCAL payloads. Discrete peak
extraction is shared by training and inference and carries no actor gradient.
This module does not create boundary labels, effect labels, or a complete policy.
Only the final lookup memory receives s/g type and predicted structural-order
embeddings (M10.6); matching heads retain the unmodified pooled content tensors.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence

from .evidence import time_encoding
from .selection import AlternatingChunkGlobalEncoder, ContextEvidenceSelector, selection_loss
from .state_evidence_windows import select_state_evidence_windows
from .types import PromptStructure, TokenType


VISION, PROPRIO, ACTION = 0, 1, 2


@dataclass
class StructureEncoding:
    structure: PromptStructure
    diagnostics: dict


def predicted_boundaries(logits: Tensor, action_times: Tensor, start: Tensor, end: Tensor,
                         *, threshold: float, min_interval: float,
                         candidate_state_support: Tensor, endpoint_state_support: Tensor):
    """Local maxima, score-priority separation, then chronological ordering.

    Tied plateaus nominate their first sample. Fixed endpoints do not compete
    in peak NMS. Candidates need selected real state evidence and nonempty
    action support on both sides; no inferred endpoint or label is consulted.
    """
    probabilities = logits.detach().float().sigmoid().cpu().tolist()
    times = action_times.detach().double().cpu().tolist()
    lo, hi = float(start), float(end)
    if (candidate_state_support.shape != action_times.shape
            or candidate_state_support.dtype != torch.bool
            or endpoint_state_support.shape != (2,) or endpoint_state_support.dtype != torch.bool):
        raise ValueError("Boundary feasibility requires actual candidate/endpoint evidence support")
    support = candidate_state_support.detach().cpu().tolist()
    endpoints_supported = bool(endpoint_state_support.all())
    candidates = []
    for i, (score, time) in enumerate(zip(probabilities, times)):
        left = probabilities[i - 1] if i else -math.inf
        right = probabilities[i + 1] if i + 1 < len(probabilities) else -math.inf
        if (score >= threshold and score > left and score >= right and lo < time < hi
                and support[i] and endpoints_supported
                and any(lo <= t < time for t in times) and any(time <= t < hi for t in times)):
            candidates.append(i)
    chosen = []
    for i in sorted(candidates, key=lambda i: (-probabilities[i], times[i], i)):
        if all(abs(times[i] - times[j]) >= min_interval - 1e-9 for j in chosen):
            chosen.append(i)
    indices = torch.tensor(sorted(chosen), dtype=torch.long, device=action_times.device)
    boundaries = torch.cat((start.reshape(1), action_times[indices], end.reshape(1))).detach()
    return boundaries, indices


class _EvidenceCrossAttention(nn.Module):
    """Native PyTorch MHA with separate keys and strictly gated local values."""

    def __init__(self, dim, heads):
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=0, bias=False, batch_first=True)
        self.ff_norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.output_norm = nn.LayerNorm(dim)

    def forward(self, queries, keys, values, log_gate):
        bias = log_gate[:, None].expand(-1, queries.shape[1], -1).to(queries.dtype)
        bias = bias.repeat_interleave(self.attention.num_heads, dim=0)
        read, _ = self.attention(self.query_norm(queries), keys,
                                 values, attn_mask=bias, need_weights=False)
        result = queries + read
        return self.output_norm(result + self.ff(self.ff_norm(result)))


class OrderedPromptStructureEncoder(nn.Module):
    def __init__(self, dim=768, heads=8, interaction_queries=8, *,
                 boundary_threshold=0.5, min_boundary_interval=0.2,
                 state_pre_seconds=0.1, state_post_seconds=0.1,
                 min_coverage=1.0, coverage_weight=1.0,
                 local_layers=2, alternating_pairs=3, gradient_checkpointing=False,
                 state_window_mode="fixed", state_max_distance_seconds=1.0):
        super().__init__()
        values = (boundary_threshold, min_boundary_interval, state_pre_seconds,
                  state_post_seconds, min_coverage, coverage_weight)
        if not all(math.isfinite(v) for v in values) or not 0 <= boundary_threshold <= 1:
            raise ValueError("Boundary/window/coverage parameters must be finite; threshold in [0,1]")
        if min(values[1:]) < 0 or dim % 2 or heads < 1 or dim % heads or interaction_queries < 1:
            raise ValueError("Invalid time windows, dimensions, heads, queries, or coverage parameters")
        if (state_window_mode not in {"fixed", "nearest_observed"}
                or not math.isfinite(state_max_distance_seconds) or state_max_distance_seconds <= 0):
            raise ValueError("State windows require an explicit mode and positive finite source-distance bound")
        self.dim, self.interaction_queries = dim, interaction_queries
        self.boundary_threshold, self.min_boundary_interval = boundary_threshold, min_boundary_interval
        self.state_pre_seconds, self.state_post_seconds = state_pre_seconds, state_post_seconds
        self.state_window_mode = state_window_mode
        self.state_max_distance_seconds = state_max_distance_seconds
        self.min_coverage, self.coverage_weight = min_coverage, coverage_weight
        self.encoder = AlternatingChunkGlobalEncoder(dim, heads, local_layers, alternating_pairs,
                                                      gradient_checkpointing)
        self.selector = ContextEvidenceSelector(dim)
        self.boundary_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 256), nn.GELU(), nn.Linear(256, 1))
        self.state_query = nn.Parameter(torch.randn(1, dim) * 0.02)
        self.transition_queries = nn.Parameter(torch.randn(interaction_queries, dim) * 0.02)
        self.modality_keys = nn.Embedding(3, dim)
        self.state_side_keys = nn.Embedding(2, dim)  # before / at-or-after the boundary
        self.state_pool = _EvidenceCrossAttention(dim, heads)
        self.transition_pool = nn.ModuleList([_EvidenceCrossAttention(dim, heads) for _ in range(2)])
        self.memory_type_embedding = nn.Embedding(2, dim)
        nn.init.normal_(self.memory_type_embedding.weight, std=0.02)

    def _position_memory(self, memory, token_types, node_indices, padding):
        """Encode predicted s0,g0,s1,... slots, with no learned length limit.

        All Kg tokens of g_i share slot 2*i+1; their within-transition order is
        already represented by the pooling queries. s_i uses slot 2*i. These
        are prompt-local predicted positions, never labels or query timestamps.
        Missing evidence remains zero even though the embeddings are nonzero.
        """
        position = time_encoding(node_indices, self.dim).to(memory.dtype)
        types = self.memory_type_embedding(token_types).to(memory.dtype)
        return (memory + position + types).masked_fill(padding.unsqueeze(-1), 0)

    def _metadata(self, chunks, modality_ids, token_times, action_indices, action_times, terminal_chunk_index):
        if not chunks or not (len(chunks) == len(modality_ids) == len(token_times) == len(action_indices)):
            raise ValueError("Supply aligned, nonempty ragged chunk/metadata lists")
        if action_times.ndim != 1 or not action_times.is_floating_point() or not len(action_times):
            raise ValueError("action_times must be a nonempty real [T] time axis")
        device = chunks[0].device
        for tokens, mods, times, indices in zip(chunks, modality_ids, token_times, action_indices):
            if tokens.ndim != 2 or tokens.shape[-1] != self.dim or not len(tokens):
                raise ValueError("Chunks must be unpadded nonempty [Nj,D]")
            if any(x.shape != tokens.shape[:1] for x in (mods, times, indices)):
                raise ValueError("Each chunk needs token-aligned modality/time/action-index metadata")
            if tokens.device != device or any(x.device != device for x in (mods, times, indices)):
                raise ValueError("All chunks and metadata must share a device")
            if mods.dtype not in (torch.int32, torch.int64) or indices.dtype not in (torch.int32, torch.int64):
                raise TypeError("Modality IDs and action indices must be integers")
            if not times.is_floating_point() or not torch.isfinite(times).all() or not torch.isfinite(tokens).all():
                raise ValueError("Valid tokens and real source times must be finite")
            if ((mods < VISION) | (mods > ACTION)).any() or (indices[mods != ACTION] != -1).any():
                raise ValueError("Unknown modality or non-action token with an action index")
        mods, times, indices = torch.cat(modality_ids), torch.cat(token_times).detach(), torch.cat(action_indices)
        if action_times.device != device or not torch.isfinite(action_times).all() or (action_times[1:] <= action_times[:-1]).any():
            raise ValueError("action_times must be finite, strictly increasing and on the token device")
        selected_actions = (mods == ACTION).nonzero(as_tuple=True)[0]
        ids = indices[selected_actions]
        if not torch.equal(ids.sort().values, torch.arange(len(action_times), device=device)):
            raise ValueError("Valid action tokens must cover each action index exactly once")
        ordered_actions = selected_actions[ids.argsort()]
        if not torch.allclose(times[ordered_actions].double(), action_times.detach().double(), rtol=0, atol=1e-7):
            raise ValueError("Action token source times disagree with the real action axis")
        terminal = torch.zeros(len(mods), dtype=torch.bool, device=device)
        if terminal_chunk_index is not None:
            if terminal_chunk_index != len(chunks) - 1 or terminal_chunk_index == 0:
                raise ValueError("Real terminal observation must be an independent final chunk")
            if (modality_ids[-1] == ACTION).any():
                raise ValueError("Terminal observation chunk must not contain fabricated actions")
            terminal[-len(chunks[-1]):] = True
            if not torch.all(times[terminal] == times[terminal][0]):
                raise ValueError("Terminal observation tokens need one explicit real terminal time")
            end = times[terminal][0]
            if (times[~terminal] > end).any():
                raise ValueError("Terminal time precedes another source token")
        else:
            end = times.max()  # Observed end only; the final state stays explicitly invalid.
        start = times.min()
        if not end > start:
            raise ValueError("Prompt endpoints must span a positive observed time interval")
        return mods, times, ordered_actions, terminal, start, end

    def _read(self, queries, layers, local, gate, mask, key_position):
        keep = mask & (gate > 0)
        if not keep.any():
            # Empty evidence cannot be replaced by a learned query/prior or full context.
            return queries * 0 + local.reshape(-1)[:0].sum() + gate[:0].sum(), False
        keys = local[keep] + key_position[keep]
        values = gate[keep, None] * local[keep]
        log_gate = gate[keep].float().log()
        result = queries
        for layer in layers:
            result = layer(result.unsqueeze(0), keys.unsqueeze(0), values.unsqueeze(0),
                           log_gate.unsqueeze(0))[0]
        return result, True

    def _read_grouped(self, queries, layers, local, gate, masks, positions):
        """Batch equal-support reads with positions already gathered in token order."""
        keep = torch.stack(masks) & (gate > 0)[None]
        counts = keep.sum(-1).tolist()
        coordinates = keep.nonzero()
        token_ids = coordinates[:, 1]
        keys = local[token_ids] + torch.cat(positions)
        values = gate[token_ids, None] * local[token_ids]
        log_gate = gate[token_ids].float().log()
        outputs = [None] * len(masks)
        groups = {}
        offset = 0
        for index, count in enumerate(counts):
            if count:
                groups.setdefault(count, []).append((index, offset))
            else:
                outputs[index] = queries * 0 + local.reshape(-1)[:0].sum() + gate[:0].sum()
            offset += count
        for count, rows in groups.items():
            selected = torch.tensor([position for _, start in rows
                                     for position in range(start, start + count)],
                                    device=local.device, dtype=torch.long)
            group_keys = keys[selected].reshape(len(rows), count, self.dim)
            group_values = values[selected].reshape(len(rows), count, self.dim)
            group_log_gate = log_gate[selected].reshape(len(rows), count)
            result = queries.unsqueeze(0).expand(len(rows), -1, -1)
            for layer in layers:
                result = layer(result, group_keys, group_values, group_log_gate)
            for (index, _), output in zip(rows, result.unbind(0)):
                outputs[index] = output
        valid = torch.tensor([count > 0 for count in counts], device=local.device, dtype=torch.bool)
        return torch.stack(outputs), valid

    def forward(self, chunks, modality_ids, token_times, action_indices, action_times, *,
                terminal_chunk_index, generator=None, source_ids=None, source_names=()):
        mods, times, action_rows, terminal, start, end = self._metadata(
            chunks, modality_ids, token_times, action_indices, action_times, terminal_chunk_index)
        token_chunk_indices = torch.cat([
            torch.full((len(chunk),), index, dtype=torch.long, device=chunk.device)
            for index, chunk in enumerate(chunks)
        ])
        if token_chunk_indices.shape != times.shape:
            raise ValueError("Prompt token/chunk source map is not token aligned")
        chunk_action_masks = []
        for indices in action_indices:
            mask = torch.zeros(len(action_times), dtype=torch.bool, device=action_times.device)
            selected_ids = indices[indices >= 0]
            if len(selected_ids):
                mask[selected_ids] = True
            chunk_action_masks.append(mask)
        chunk_action_masks = torch.stack(chunk_action_masks)
        sources = None
        if source_ids is not None:
            if len(source_ids) != len(chunks) or any(
                    item.shape != chunk.shape[:1] or item.dtype != torch.long or item.device != chunk.device
                    for item, chunk in zip(source_ids, chunks)):
                raise ValueError("Source IDs must be token-aligned long tensors for every ragged chunk")
            sources = torch.cat(source_ids)
            if (sources[mods == ACTION] != -1).any() or (sources[mods != ACTION] < 0).any():
                raise ValueError("Observation sources require explicit IDs; action source must be -1")
        if self.state_window_mode not in {"fixed", "nearest_observed"}:
            raise ValueError("Unknown state window mode")
        if self.state_window_mode == "nearest_observed" and sources is None:
            raise ValueError("Nearest observed state windows require explicit per-camera/proprio source IDs")
        local, context = self.encoder(chunks)
        selected = self.selector(context, generator=generator)
        gate, probability = selected["gate"], selected["expected_nonzero"]
        if gate.shape != times.shape or probability.shape != times.shape or not torch.isfinite(gate).all() or not torch.isfinite(probability).all():
            raise ValueError("Selector output must be finite and token aligned")
        if ((gate < 0) | (gate > 1) | (probability < 0) | (probability > 1)).any():
            raise ValueError("Selector gates and probabilities must be in [0,1]")
        summaries = torch.cat([part.mean(0, keepdim=True).expand(len(part), -1)
                               for part in context.split([len(x) for x in chunks])])
        boundary_logits = self.boundary_head(context[action_rows] + summaries[action_rows]).squeeze(-1)
        if boundary_logits.shape != action_times.shape or not torch.isfinite(boundary_logits).all():
            raise ValueError("Boundary head must return finite logits on the real action axis")
        interior = ((action_times > start) & (action_times < end)).nonzero(as_tuple=True)[0]
        trial = torch.cat((start.reshape(1), action_times[interior], end.reshape(1))).detach()
        if self.state_window_mode == "nearest_observed":
            trial_masks = select_state_evidence_windows(trial, times, mods, sources, terminal,
                max_distance_seconds=self.state_max_distance_seconds).candidate_mask
        else:
            observation = (mods != ACTION).unsqueeze(0)
            trial_masks = observation & (times[None] >= trial[:, None] - self.state_pre_seconds)
            trial_masks &= times[None] <= trial[:, None] + self.state_post_seconds
            trial_masks[-1] &= terminal
            trial_masks[:-1] &= ~terminal
        trial_support = (trial_masks & (gate > 0)[None]).any(-1)
        candidate_support = torch.zeros_like(action_times, dtype=torch.bool)
        candidate_support[interior] = trial_support[1:-1]
        boundaries, boundary_indices = predicted_boundaries(
            boundary_logits, action_times.detach(), start, end,
            threshold=self.boundary_threshold, min_interval=self.min_boundary_interval,
            candidate_state_support=candidate_support, endpoint_state_support=trial_support[[0, -1]])
        observation = mods != ACTION
        evidence_windows = None
        if self.state_window_mode == "nearest_observed":
            evidence_windows = select_state_evidence_windows(
                boundaries, times, mods, sources, terminal,
                max_distance_seconds=self.state_max_distance_seconds)
        state_masks, state_windows, selected_time_bounds, state_positions = [], [], [], []
        modality_position = self.modality_keys(mods).to(local.dtype)
        for i, boundary in enumerate(boundaries):
            if evidence_windows is not None:
                mask = evidence_windows.candidate_mask[i]
                before = evidence_windows.before_mask[i]
            else:
                mask = observation & (times >= boundary - self.state_pre_seconds) & (times <= boundary + self.state_post_seconds)
                if i == len(boundaries) - 1:
                    mask &= terminal  # Last state always reads the independent terminal observation.
                else:
                    mask &= ~terminal
                before = mask & (times < boundary)
            after = mask & ~before
            windows = []
            for side in (before, after):
                rows = side.nonzero(as_tuple=True)[0]
                windows.append(torch.stack((rows[0], rows[-1] + 1)) if len(rows) else torch.full((2,), -1, device=local.device, dtype=torch.long))
            position = (time_encoding(times - boundary, self.dim).to(local.dtype) + modality_position
                        + self.state_side_keys((~before).long()).to(local.dtype))
            state_positions.append(position[mask & (gate > 0)])
            state_masks.append(mask); state_windows.append(torch.stack(windows))
            kept_times = times[mask & (gate > 0)]
            # Empty states use an explicitly invalid boundary-point placeholder,
            # never a fictitious interval of observed evidence for W matching.
            selected_time_bounds.append(torch.stack((kept_times.min(), kept_times.max()))
                                        if len(kept_times) else boundary.expand(2))
        states, state_valid = self._read_grouped(self.state_query, [self.state_pool],
                                               local, gate, state_masks, state_positions)
        states = states[:, 0]
        transition_masks, transition_positions = [], []
        order = torch.linspace(0, 1, self.interaction_queries, device=local.device)
        queries = self.transition_queries + time_encoding(order, self.dim).to(local.dtype)
        for i, (left, right) in enumerate(zip(boundaries[:-1], boundaries[1:])):
            mask = (times >= left) & (times < right) & ~terminal
            if i == len(boundaries) - 2:
                mask |= (times == right) & ~terminal
            position = time_encoding((times - left) / (right - left), self.dim).to(local.dtype) + modality_position
            transition_positions.append(position[mask & (gate > 0)])
            transition_masks.append(mask)
        transitions, transition_valid = self._read_grouped(queries, self.transition_pool,
            local, gate, transition_masks, transition_positions)
        frame_diagnostics = None
        if sources is not None:
            with torch.no_grad():
                selected_observations = torch.stack(state_masks)[:, observation] & (gate[observation] > 0)[None]
                frame_ids, frame_inverse = torch.unique(torch.stack((sources[observation].double(),
                    times[observation].double()), -1), dim=0, return_inverse=True)
                frame_sets = torch.stack([selected_observations[:, frame_inverse == i].any(-1)
                    for i in range(len(frame_ids))], -1) if len(frame_ids) else state_valid.new_zeros(len(states), 0)
                used_frames = frame_sets.any(0)
                adjacent_reuse = (frame_sets[:-1] & frame_sets[1:]).any(0)
                valid_pairs = state_valid[:-1] & state_valid[1:]
                identical_pairs = (frame_sets[:-1] == frame_sets[1:]).all(-1) & valid_pairs
                frame_diagnostics = dict(
                    used_source_frame_count=int(used_frames.sum()),
                    adjacent_reused_source_frame_count=int(adjacent_reuse.sum()),
                    adjacent_source_frame_reuse_rate=float(adjacent_reuse.sum() / used_frames.sum().clamp_min(1)),
                    adjacent_valid_state_pairs=int(valid_pairs.sum()),
                    adjacent_state_identical_source_set_rate=float(identical_pairs.sum() / valid_pairs.sum().clamp_min(1)),
                    selected_source_frames=[frame_ids[mask].cpu().tolist() for mask in frame_sets],
                    adjacent_state_payload_cosine_similarity=torch.nn.functional.cosine_similarity(
                        states[:-1].float(), states[1:].float(), dim=-1).cpu().tolist(),
                    adjacent_state_pair_valid=valid_pairs.cpu().tolist())
        memory, kinds, ids, nodes, padding = [], [], [], [], []
        for i in range(len(transitions)):
            memory.extend((states[i:i + 1], transitions[i]))
            kinds.extend([TokenType.STATE] + [TokenType.TRANSITION] * self.interaction_queries)
            ids.extend([-1] + [i] * self.interaction_queries)
            nodes.extend([2 * i] + [2 * i + 1] * self.interaction_queries)
            padding.extend([~state_valid[i:i + 1], ~transition_valid[i:i + 1].expand(self.interaction_queries)])
        memory.append(states[-1:]); kinds.append(TokenType.STATE); ids.append(-1); padding.append(~state_valid[-1:])
        nodes.append(2 * len(transitions))
        kinds = torch.tensor(kinds, device=local.device, dtype=torch.long)
        nodes = torch.tensor(nodes, device=local.device, dtype=torch.long)
        padding = torch.cat(padding)
        memory = self._position_memory(torch.cat(memory), kinds, nodes, padding)
        structure = PromptStructure(memory.unsqueeze(0), kinds.unsqueeze(0),
                                    torch.tensor([ids], device=local.device, dtype=torch.long),
                                    padding.unsqueeze(0), states.unsqueeze(0), transitions.unsqueeze(0))
        windows = state_masks + transition_masks
        def coverage(masks):
            count = torch.stack([probability[mask].sum() for mask in masks])
            observed = torch.stack([mask.any() for mask in masks])
            loss = (self.min_coverage - count[observed]).clamp_min(0).square()
            return count, observed, loss.mean() if len(loss) else probability[:0].sum()
        state_coverage, state_observed, state_coverage_loss = coverage(state_masks)
        transition_coverage, transition_observed, transition_coverage_loss = coverage(transition_masks)

        # Expected chunk support is derived only from this prompt's predicted
        # windows and selector probabilities. It is never supplied by W/P
        # labels.  Normalized support lets CRPA project prompt-relative progress
        # onto predicted s/g slots without assuming one chunk == one stage.
        def chunk_support(masks, valid):
            rows = []
            for mask, is_valid in zip(masks, valid):
                mass = torch.stack([
                    probability[mask & (token_chunk_indices == chunk)].sum()
                    for chunk in range(len(chunks))
                ])
                normalized = mass / mass.sum().clamp_min(1e-8)
                rows.append(normalized * is_valid.to(normalized.dtype))
            return torch.stack(rows)
        state_chunk_support = chunk_support(state_masks, state_valid)
        transition_chunk_support = chunk_support(transition_masks, transition_valid)
        def chain_support(supported_states, supported_transitions):
            edges = supported_states[:-1] & supported_transitions & supported_states[1:]
            path = torch.cat((edges, supported_states[-1:])).flip(0).long().cumprod(0).flip(0).bool()
            return edges, path
        source_edges, source_path = chain_support(state_observed, transition_observed)
        selected_edges, selected_path = chain_support(state_valid, transition_valid)
        diagnostics = {**selected, "state_valid": state_valid.unsqueeze(0),
                       "transition_valid": transition_valid.unsqueeze(0), "boundary_logits": boundary_logits,
                       "memory_node_indices": nodes.unsqueeze(0),
                       "memory_position_encoding": "sinusoidal predicted s_i=2i, g_i=2i+1; shared across g subtokens",
                       "action_times": action_times.detach(), "boundary_times": boundaries,
                       "internal_boundary_action_indices": boundary_indices,
                       "boundary_candidate_state_support": candidate_support,
                       "boundary_endpoint_state_support": trial_support[[0, -1]],
                       "transition_action_support_counts": torch.stack([
                           ((action_times >= left) & (action_times < right)).sum()
                           for left, right in zip(boundaries[:-1], boundaries[1:])]),
                       "state_source_windows": torch.stack(state_windows),
                       "state_source_masks": torch.stack(state_masks),
                       "transition_source_masks": torch.stack(transition_masks),
                       "token_chunk_indices": token_chunk_indices,
                       "chunk_action_masks": chunk_action_masks,
                       "state_chunk_support": state_chunk_support.unsqueeze(0),
                       "transition_chunk_support": transition_chunk_support.unsqueeze(0),
                       "chunk_support_semantics": "model-predicted windows x expected selector mass; never label-provided",
                       "source_window_index_space": "bounding flattened token ranges; exact membership in source_masks",
                       "state_window_seconds": (self.state_pre_seconds, self.state_post_seconds),
                       "state_window_mode": self.state_window_mode,
                       "state_evidence_windows": None if evidence_windows is None else evidence_windows.diagnostics,
                       "state_evidence_reuse": frame_diagnostics,
                       "state_selected_time_bounds": torch.stack(selected_time_bounds).detach(),
                       "token_source_ids": sources, "token_source_names": tuple(source_names),
                       "token_source_times": times,
                       "source_chain_edge_valid": source_edges,
                       "postselection_chain_edge_valid": selected_edges,
                       "source_path_to_terminal": source_path,
                       "postselection_path_to_terminal": selected_path,
                       "chain_support_semantics": "necessary source/readout support only; not a completion or success prediction",
                       "terminal_observation_present": bool(terminal.any()),
                       "selection_loss": selection_loss(probability, mods, windows, self.min_coverage, self.coverage_weight),
                       "state_expected_evidence_count": state_coverage,
                       "transition_expected_evidence_count": transition_coverage,
                       "state_source_window_valid": state_observed,
                       "transition_source_window_valid": transition_observed,
                       "state_coverage_loss": state_coverage_loss,
                       "transition_coverage_loss": transition_coverage_loss,
                       "local_payload": local, "selector_context": context,
                       "selected_fraction_by_modality": {int(group): (gate[mods == group] > 0).float().mean() for group in mods.unique()},
                       "expected_fraction_by_modality": {int(group): probability[mods == group].mean() for group in mods.unique()},
                       "actor_gradient_to_discrete_boundary": False}
        return StructureEncoding(structure, diagnostics)

    def forward_tokens(self, prompt, *, generator=None):
        """Accept the tokenizer's PromptTokens without an import cycle."""
        return self(prompt.chunks, prompt.modality_ids, prompt.token_times, prompt.action_indices,
                    prompt.action_times, terminal_chunk_index=prompt.terminal_chunk_index, generator=generator,
                    source_ids=getattr(prompt, "source_ids", None), source_names=getattr(prompt, "source_names", ()))

    def forward_batch(self, prompts, *, generator=None):
        """Independent unpadded encoding followed by padding; no cross-prompt context."""
        results = [self.forward_tokens(prompt, generator=generator) for prompt in prompts]
        return pad_structure_encodings(results)


def pad_structure_encodings(results: list[StructureEncoding]):
    if not results:
        raise ValueError("Cannot pad an empty prompt batch")
    def pad(field, fill=0):
        return pad_sequence([getattr(result.structure, field)[0] for result in results], batch_first=True, padding_value=fill)
    structure = PromptStructure(pad("memory"), pad("token_type", int(TokenType.PADDING)),
                                pad("token_transition_id", -1), pad("memory_key_padding_mask", True),
                                pad("states"), pad("transition_tokens"))
    diagnostics = {"per_prompt": [x.diagnostics for x in results],
                   "state_valid": pad_sequence([x.diagnostics["state_valid"][0] for x in results], batch_first=True, padding_value=False),
                   "transition_valid": pad_sequence([x.diagnostics["transition_valid"][0] for x in results], batch_first=True, padding_value=False),
                   "memory_node_indices": pad_sequence([x.diagnostics["memory_node_indices"][0] for x in results], batch_first=True, padding_value=-1),
                   "boundary_times": [x.diagnostics["boundary_times"] for x in results],
                   "selection_loss": torch.stack([x.diagnostics["selection_loss"] for x in results]).mean(),
                   "state_chunk_support": [x.diagnostics["state_chunk_support"] for x in results],
                   "transition_chunk_support": [x.diagnostics["transition_chunk_support"] for x in results],
                   "progress_embeddings": [x.diagnostics.get("progress_embeddings") for x in results]}
    return StructureEncoding(structure, diagnostics)
