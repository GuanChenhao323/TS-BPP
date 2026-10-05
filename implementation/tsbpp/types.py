"""Data contracts for TS-BPP; no task identities or oracle stage labels."""

from dataclasses import asdict, dataclass, field
from enum import IntEnum
from typing import Optional

import torch


class TokenType(IntEnum):
    STATE = 0
    TRANSITION = 1
    SINK = 2
    PADDING = 3


@dataclass
class PromptStructure:
    """The tensor-only, torch.save-compatible memory contract used by lookup.

    A shared prompt may have batch size one. Token types and transition IDs have
    shape [Bp, Nm]; IDs are -1 for states/sinks and local indices for transitions.
    Optional unflattened tensors belong to the structure encoder, not lookup.
    """

    memory: torch.Tensor
    token_type: torch.Tensor
    token_transition_id: torch.Tensor
    memory_key_padding_mask: torch.Tensor
    states: Optional[torch.Tensor] = None
    transition_tokens: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class EffectEvidence:
    """One model-scored, already observed window for one particular attempt."""

    attempt_id: int
    transition_id: int
    start_observation_index: int
    end_observation_index: int
    support: float
    quality: float


@dataclass
class CompletionRecord:
    observation_index: int
    transition_id: int
    attempt_id: int
    support: float
    evidence_window_end: int


@dataclass
class RuntimeState:
    """JSON-compatible rollout state, detached from the training autograd graph.

    `belief` is soft current-state evidence. `committed_state` and
    `active_transition` change only on a confirmed event or relocalization.
    Completion history records events, never permanently true world conditions.
    """

    prompt_uid: str
    model_version: str
    belief: list[float]
    status: str
    active_attempt_id: int
    active_transition: Optional[int]
    committed_state: Optional[int]
    attempt_start_observation_index: int
    reference_evidence: list[float]
    last_consumed_effect_window_end: int
    completion_log: list[CompletionRecord]
    recent_locator_window: list[list[float]]
    retry_budget_remaining: int
    elapsed_budget_remaining: int
    current_observation_index: int
    pending_completion_transition: Optional[int] = None
    pending_completion_count: int = 0
    pending_rollback_state: Optional[int] = None
    pending_rollback_count: int = 0
    uncertain_updates: int = 0
    attempt_updates: int = 0
    reason: Optional[str] = None
    valid_states: list[bool] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RuntimeState":
        data = dict(data)
        data["completion_log"] = [CompletionRecord(**item) for item in data["completion_log"]]
        return cls(**data)


@dataclass
class StageBias:
    attention_mask: torch.Tensor
    valid_rows: torch.Tensor


@dataclass
class LookupResult:
    tokens: torch.Tensor
    valid_rows: torch.Tensor
    attention_weights: Optional[torch.Tensor] = None
