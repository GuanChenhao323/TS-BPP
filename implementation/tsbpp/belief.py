"""M10 state fusion and explicit per-environment execution bookkeeping.

Calibration and rollout budgets are mandatory inputs: this implementation does
not silently turn uncalibrated numerical guesses into scientific defaults.
The registry intentionally detaches scores. `fuse_belief` remains differentiable
for training unrolls; actor callers must detach the resulting beta per M10.7.
"""

from copy import deepcopy
from dataclasses import dataclass
import math
from typing import Hashable, Iterable, Optional

import torch

from .types import CompletionRecord, EffectEvidence, RuntimeState


@dataclass(frozen=True)
class BeliefConfig:
    min_quality: float
    min_locator_probability: float
    max_locator_entropy: float
    min_completion_support: float
    min_candidate_mass: float
    max_uncertain_steps: int
    max_attempt_steps: int
    max_elapsed_observations: int
    retry_budget: int
    confirmation_steps: int = 2
    epsilon: float = 1e-6

    def __post_init__(self):
        for name in ("min_quality", "min_locator_probability", "max_locator_entropy", "min_completion_support"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must lie in [0, 1]")
        if not 0 < self.min_candidate_mass <= 1 or not 0 < self.epsilon < 1:
            raise ValueError("candidate mass and epsilon must be positive and at most one")
        for name in ("max_uncertain_steps", "max_attempt_steps", "max_elapsed_observations", "confirmation_steps"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.retry_budget < 0:
            raise ValueError("retry_budget cannot be negative")
        if self.max_uncertain_steps < self.confirmation_steps:
            raise ValueError("uncertainty budget must allow the required rollback confirmations")


def fuse_belief(prior: torch.Tensor, locator: torch.Tensor,
                effect_support: torch.Tensor, eligible: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return normalized M10.3 soft fusion and its pre-normalization mass.

    Supports arbitrary matching leading batch dimensions. `eligible` has shape
    [..., J] and opens only the current attempt with genuinely new evidence.
    Zero-mass rows remain zero so callers can reject them, rather than fabricating
    a uniform or one-hot posterior. The terminal state has only a self-loop.
    """
    if prior.shape != locator.shape or effect_support.shape != prior.shape[:-1] + (prior.shape[-1] - 1,):
        raise ValueError("expected prior/locator [..., J+1] and support [..., J]")
    if eligible.shape != effect_support.shape or eligible.dtype != torch.bool:
        raise ValueError("eligible must be a bool tensor matching effect_support")
    for value in (prior, locator, effect_support):
        if not torch.isfinite(value).all() or (value < 0).any():
            raise ValueError("fusion inputs must be finite and nonnegative")
    if (effect_support > 1).any():
        raise ValueError("effect support must lie in [0, 1]")
    u = torch.where(eligible, effect_support, torch.zeros_like(effect_support))
    stay = locator * prior * torch.cat((1 - u, torch.ones_like(prior[..., -1:])), dim=-1)
    advance = locator[..., 1:] * prior[..., :-1] * u
    weights = stay + torch.cat((torch.zeros_like(prior[..., :1]), advance), dim=-1)
    mass = weights.sum(dim=-1, keepdim=True)
    denominator = torch.where(mass > 0, mass, torch.ones_like(mass))
    return weights / denominator, mass.squeeze(-1)


def next_transition_weights(state: RuntimeState, *, device=None, dtype=torch.float32,
                            epsilon: float = 1e-6) -> torch.Tensor:
    """Beta weights the *next* transition; it is never the verifier support u."""
    belief = torch.tensor(state.belief[:-1], device=device, dtype=dtype)
    if state.status != "active":
        return torch.zeros_like(belief)
    return belief / (belief.sum() + epsilon)


class BeliefUpdater:
    def __init__(self, config: BeliefConfig):
        self.config = config
        self._states: dict[Hashable, RuntimeState] = {}

    def state(self, env_id: Hashable) -> RuntimeState:
        """Return a snapshot: callers cannot mutate another rollout accidentally."""
        return deepcopy(self._states[env_id])

    def reset(self, env_ids: Optional[Iterable[Hashable]] = None) -> None:
        if env_ids is None:
            self._states.clear()
        else:
            for env_id in env_ids:
                self._states.pop(env_id, None)

    def _locator(self, locator, valid_states):
        p = torch.as_tensor(locator, dtype=torch.float64).detach().cpu()
        valid = torch.as_tensor(valid_states, dtype=torch.bool).cpu()
        if p.ndim != 1 or p.shape != valid.shape or p.numel() < 2:
            raise ValueError("locator and valid_states must have matching [J+1] shapes with J >= 1")
        if not torch.isfinite(p).all() or (p < 0).any():
            return None
        p = p.masked_fill(~valid, 0)
        if p.sum() <= self.config.min_candidate_mass:
            return None
        p = p / p.sum()
        count = int(valid.sum())
        entropy = -(p * p.clamp_min(self.config.epsilon).log()).sum()
        entropy = float(entropy / math.log(count)) if count > 1 else 0.0
        if float(p.max()) < self.config.min_locator_probability or entropy > self.config.max_locator_entropy:
            return None
        return p

    def initialize(self, env_id: Hashable, prompt_uid: str, model_version: str, locator,
                   *, observation_index: int, quality: float, history_sufficient: bool,
                   valid_states=None, recoverable: bool = True) -> RuntimeState:
        """Initialize from predicted current state, allowing a visible middle state.

        `history_sufficient` is an online evidence decision, never an oracle event
        marker. Process-constrained tasks must pass False when history is unknown.
        """
        p = torch.as_tensor(locator)
        if p.ndim != 1 or p.numel() < 2 or observation_index < 0:
            raise ValueError("initial locator must be [J+1], J >= 1, with a nonnegative index")
        valid_states = torch.ones_like(p, dtype=torch.bool) if valid_states is None else valid_states
        valid = torch.as_tensor(valid_states, dtype=torch.bool).cpu().tolist()
        normalized = self._locator(p, valid)
        state = RuntimeState(
            prompt_uid=prompt_uid, model_version=model_version,
            belief=[0.0] * p.numel(), status="uncertain", active_attempt_id=0,
            active_transition=None, committed_state=None,
            attempt_start_observation_index=observation_index, reference_evidence=[],
            last_consumed_effect_window_end=observation_index, completion_log=[],
            recent_locator_window=[], retry_budget_remaining=self.config.retry_budget,
            elapsed_budget_remaining=self.config.max_elapsed_observations,
            current_observation_index=observation_index, valid_states=valid,
        )
        if normalized is not None and self._quality_ok(quality) and history_sufficient and recoverable:
            self._set_location(state, normalized, observation_index)
        else:
            state.reason = "initial_state_unknown"
        self._states[env_id] = state
        return self.state(env_id)

    def _quality_ok(self, quality):
        return math.isfinite(float(quality)) and self.config.min_quality <= quality <= 1

    def _set_location(self, state, p, observation_index):
        state.belief = p.tolist()
        state.committed_state = int(p.argmax())
        terminal = len(state.belief) - 1
        state.active_transition = state.committed_state if state.committed_state < terminal else None
        state.status = "active" if state.active_transition is not None else "completed"
        state.attempt_start_observation_index = observation_index
        state.last_consumed_effect_window_end = max(state.last_consumed_effect_window_end, observation_index)
        state.reference_evidence = []
        state.attempt_updates = 0
        state.uncertain_updates = 0
        state.reason = None
        self._clear_completion(state)
        state.pending_rollback_state = None
        state.pending_rollback_count = 0

    @staticmethod
    def _clear_completion(state):
        state.pending_completion_transition = None
        state.pending_completion_count = 0

    def _uncertain(self, state, reason):
        state.status = "uncertain"
        state.reason = reason
        state.uncertain_updates += 1
        self._clear_completion(state)
        if state.uncertain_updates >= self.config.max_uncertain_steps:
            state.status = "stopped"
            state.reason = "uncertainty_budget_exhausted"

    def update(self, env_id: Hashable, locator, *, observation_index: int, quality: float,
               history_sufficient: bool, effect: Optional[EffectEvidence] = None,
               condition_check_supports_rollback: bool = False,
               recoverable: bool = True, reference_evidence=None) -> RuntimeState:
        """Consume one causal inference point, with at most one transition event.

        Rollback needs both two confident locator observations and independent
        current-condition support derived from allowed online observations.
        Retried calls at the same observation index are strictly idempotent.
        """
        state = deepcopy(self._states[env_id])
        if observation_index < state.current_observation_index:
            raise ValueError("observation indices must be monotone within one rollout")
        if state.status == "stopped" or observation_index == state.current_observation_index:
            return self.state(env_id)
        if effect is not None:
            if not 0 <= effect.start_observation_index <= effect.end_observation_index <= observation_index:
                raise ValueError("effect window must consist of already observed indices")
            if not math.isfinite(float(effect.support)) or not 0 <= effect.support <= 1:
                raise ValueError("effect support must lie in [0, 1]")
        state.elapsed_budget_remaining -= observation_index - state.current_observation_index
        state.current_observation_index = observation_index
        state.attempt_updates += 1
        if state.elapsed_budget_remaining <= 0 or state.attempt_updates > self.config.max_attempt_steps:
            state.status = "stopped"
            state.reason = "elapsed_budget_exhausted" if state.elapsed_budget_remaining <= 0 else "attempt_budget_exhausted"
            self._states[env_id] = state
            return self.state(env_id)

        p = self._locator(locator, state.valid_states)
        if p is None or not self._quality_ok(quality) or not history_sufficient or not recoverable:
            state.pending_rollback_count = 0
            state.pending_rollback_state = None
            self._uncertain(state, "insufficient_or_unrecoverable_state_evidence")
        elif state.committed_state is None:
            self._set_location(state, p, observation_index)
        else:
            state.recent_locator_window = (state.recent_locator_window + [p.tolist()])[-self.config.confirmation_steps:]
            self._update_located(state, p, effect, observation_index,
                                 condition_check_supports_rollback, reference_evidence)
        self._states[env_id] = state
        return self.state(env_id)

    def _update_located(self, state, p, effect, observation_index, rollback_supported, reference_evidence):
        located = int(p.argmax())
        if located < state.committed_state:
            if not rollback_supported:
                state.pending_rollback_state = None
                state.pending_rollback_count = 0
                self._uncertain(state, "rollback_condition_not_supported")
                return
            if state.pending_rollback_state == located:
                state.pending_rollback_count += 1
            else:
                state.pending_rollback_state, state.pending_rollback_count = located, 1
            if state.pending_rollback_count < self.config.confirmation_steps:
                self._uncertain(state, "awaiting_rollback_confirmation")
                return
            if state.retry_budget_remaining == 0:
                state.status, state.reason = "stopped", "retry_budget_exhausted"
                return
            state.retry_budget_remaining -= 1
            state.active_attempt_id += 1
            self._set_location(state, p, observation_index)
            return

        state.pending_rollback_state, state.pending_rollback_count = None, 0
        if state.active_transition is None:
            state.belief = p.tolist()
            state.status, state.reason = "completed", None
            state.uncertain_updates = 0
            return
        transition = state.active_transition
        eligible = (
            effect is not None and effect.attempt_id == state.active_attempt_id
            and effect.transition_id == transition
            and effect.start_observation_index >= state.attempt_start_observation_index
            and effect.end_observation_index > state.last_consumed_effect_window_end
            and self._quality_ok(effect.quality)
        )
        support = effect.support if eligible else 0.0
        # A low-quality new window cannot be treated as evidence of non-completion.
        if effect is not None and not self._quality_ok(effect.quality):
            self._uncertain(state, "insufficient_effect_evidence")
            return
        conflict = located > transition + 1 or (
            eligible and ((support >= self.config.min_completion_support and located == transition)
                         or (support < self.config.min_completion_support and located == transition + 1))
        )
        if eligible:
            # Consume even rejected/conflicting new evidence: repeating the same
            # observation must not accumulate confidence or multiple completions.
            state.last_consumed_effect_window_end = effect.end_observation_index
        if conflict:
            self._uncertain(state, "locator_verifier_conflict")
            return

        prior = torch.tensor(state.belief, dtype=p.dtype)
        u = torch.zeros_like(prior[:-1])
        open_transition = torch.zeros_like(u, dtype=torch.bool)
        u[transition] = support
        open_transition[transition] = eligible
        candidate, mass = fuse_belief(prior, p, u, open_transition)
        if float(mass) <= self.config.min_candidate_mass:
            self._uncertain(state, "candidate_mass_too_small")
            return
        state.belief = candidate.tolist()
        state.status, state.reason = "active", None
        state.uncertain_updates = 0
        if reference_evidence is not None and eligible:
            values = torch.as_tensor(reference_evidence).detach().cpu().flatten()
            if not torch.isfinite(values).all():
                raise ValueError("reference evidence must be finite")
            state.reference_evidence = values.tolist()

        consistent = eligible and support >= self.config.min_completion_support and located == transition + 1
        if not consistent:
            self._clear_completion(state)
            return
        if state.pending_completion_transition == transition:
            state.pending_completion_count += 1
        else:
            state.pending_completion_transition, state.pending_completion_count = transition, 1
        if state.pending_completion_count < self.config.confirmation_steps:
            return
        state.completion_log.append(CompletionRecord(
            observation_index=observation_index, transition_id=transition,
            attempt_id=state.active_attempt_id, support=float(support),
            evidence_window_end=effect.end_observation_index,
        ))
        state.committed_state = transition + 1
        state.active_transition = transition + 1 if transition + 1 < len(state.belief) - 1 else None
        state.active_attempt_id += 1
        state.attempt_start_observation_index = observation_index
        state.reference_evidence = []
        state.attempt_updates = 0
        self._clear_completion(state)
        if state.active_transition is None:
            state.status = "completed"
