"""Effect-grounded progress fusion and per-environment execution bookkeeping.

The runtime distinguishes soft task-progress belief used to bias prompt lookup
from committed_state / active_transition, which are discrete bookkeeping states
and change only after qualified evidence is confirmed.

A disagreement between the learned locator and verifier therefore does not by
itself veto the actor. It withholds a discrete progress commit while the soft
belief continues to guide the policy. Hard blocking is reserved for unusable
observations/history, explicit unrecoverability, exhausted budgets, or a
completed/stopped task.

Calibration thresholds are still required for discrete commitment decisions;
they are not interpreted as universal scientific constants.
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
        for name in ("min_quality", "min_locator_probability", "max_locator_entropy",
                     "min_completion_support"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must lie in [0, 1]")
        if not 0 < self.min_candidate_mass <= 1 or not 0 < self.epsilon < 1:
            raise ValueError("candidate mass and epsilon must be positive and at most one")
        for name in ("max_uncertain_steps", "max_attempt_steps",
                     "max_elapsed_observations", "confirmation_steps"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.retry_budget < 0:
            raise ValueError("retry_budget cannot be negative")
        if self.max_uncertain_steps < self.confirmation_steps:
            raise ValueError("uncertainty budget must allow the required confirmations")


def fuse_belief(prior: torch.Tensor, locator: torch.Tensor,
                effect_support: torch.Tensor, eligible: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse current-state and directed effect evidence without stage skipping."""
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
    """Return soft lookup weights over requirements, not verifier probabilities."""
    belief = torch.tensor(state.belief[:-1], device=device, dtype=dtype)
    if state.status != "active":
        return torch.zeros_like(belief)
    return belief / (belief.sum() + epsilon)


class BeliefUpdater:
    def __init__(self, config: BeliefConfig):
        self.config = config
        self._states: dict[Hashable, RuntimeState] = {}

    def state(self, env_id: Hashable) -> RuntimeState:
        return deepcopy(self._states[env_id])

    def reset(self, env_ids: Optional[Iterable[Hashable]] = None) -> None:
        if env_ids is None:
            self._states.clear()
        else:
            for env_id in env_ids:
                self._states.pop(env_id, None)

    def _soft_locator(self, locator, valid_states):
        """Normalize finite prediction-owned support without confidence gating."""
        p = torch.as_tensor(locator, dtype=torch.float64).detach().cpu()
        valid = torch.as_tensor(valid_states, dtype=torch.bool).cpu()
        if p.ndim != 1 or p.shape != valid.shape or p.numel() < 2:
            raise ValueError("locator and valid_states must have matching [J+1] shapes with J >= 1")
        if not torch.isfinite(p).all() or (p < 0).any():
            return None
        p = p.masked_fill(~valid, 0)
        if p.sum() <= self.config.min_candidate_mass:
            return None
        return p / p.sum()

    def _qualified_locator(self, locator, valid_states):
        """Return a locator distribution qualified for a discrete progress commit."""
        p = self._soft_locator(locator, valid_states)
        if p is None:
            return None
        valid = torch.as_tensor(valid_states, dtype=torch.bool).cpu()
        count = int(valid.sum())
        entropy = -(p * p.clamp_min(self.config.epsilon).log()).sum()
        entropy = float(entropy / math.log(count)) if count > 1 else 0.0
        if float(p.max()) < self.config.min_locator_probability or entropy > self.config.max_locator_entropy:
            return None
        return p

    def _locator(self, locator, valid_states):
        return self._qualified_locator(locator, valid_states)

    def initialize(self, env_id: Hashable, prompt_uid: str, model_version: str, locator,
                   *, observation_index: int, quality: float, history_sufficient: bool,
                   valid_states=None, recoverable: bool = True) -> RuntimeState:
        """Initialize soft guidance immediately; commit only qualified progress."""
        raw = torch.as_tensor(locator)
        if raw.ndim != 1 or raw.numel() < 2 or observation_index < 0:
            raise ValueError("initial locator must be [J+1], J >= 1, with a nonnegative index")
        valid_states = torch.ones_like(raw, dtype=torch.bool) if valid_states is None else valid_states
        valid = torch.as_tensor(valid_states, dtype=torch.bool).cpu().tolist()
        soft = self._soft_locator(raw, valid)
        qualified = self._qualified_locator(raw, valid)
        state = RuntimeState(
            prompt_uid=prompt_uid, model_version=model_version,
            belief=([0.0] * raw.numel() if soft is None else soft.tolist()),
            status="uncertain", active_attempt_id=0, active_transition=None,
            committed_state=None, attempt_start_observation_index=observation_index,
            reference_evidence=[], last_consumed_effect_window_end=observation_index,
            completion_log=[], recent_locator_window=[],
            retry_budget_remaining=self.config.retry_budget,
            elapsed_budget_remaining=self.config.max_elapsed_observations,
            current_observation_index=observation_index, valid_states=valid,
        )
        if soft is None or not self._quality_ok(quality) or not history_sufficient or not recoverable:
            self._uncertain(state, "initial_state_unknown")
        elif qualified is not None:
            self._set_location(state, qualified, observation_index)
        else:
            state.status = "active"
            state.reason = "initial_progress_uncommitted"
            state.uncertain_updates = 0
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
        state.last_consumed_effect_window_end = max(state.last_consumed_effect_window_end,
                                                    observation_index)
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
        """Hard uncertainty: no trustworthy actor guidance can be justified."""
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
        """Consume one causal inference point and update task progress.

        Forward progress is committed only after mutually consistent locator and
        effect evidence. Backward re-anchoring is a current-state inference and
        therefore uses repeated qualified locator observations; it does not
        require a privileged rollback label. The legacy rollback-support argument
        is retained for API compatibility/provenance but is not an oracle gate.

        Learned-head disagreement is not hard uncertainty: the actor keeps a
        soft requirement prior while the discrete commit is withheld.
        """
        del condition_check_supports_rollback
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
            state.reason = ("elapsed_budget_exhausted" if state.elapsed_budget_remaining <= 0
                            else "attempt_budget_exhausted")
            self._states[env_id] = state
            return self.state(env_id)

        soft = self._soft_locator(locator, state.valid_states)
        qualified = self._qualified_locator(locator, state.valid_states)
        if soft is None or not self._quality_ok(quality) or not history_sufficient or not recoverable:
            state.pending_rollback_count = 0
            state.pending_rollback_state = None
            reason = ("insufficient_or_unrecoverable_state_evidence" if recoverable
                      else "explicitly_unrecoverable")
            self._uncertain(state, reason)
        elif state.committed_state is None:
            state.belief = soft.tolist()
            if qualified is not None:
                self._set_location(state, qualified, observation_index)
            else:
                state.status = "active"
                state.reason = "progress_uncommitted"
                state.uncertain_updates = 0
                self._clear_completion(state)
        else:
            state.recent_locator_window = (state.recent_locator_window + [soft.tolist()])[-self.config.confirmation_steps:]
            self._update_located(state, soft, qualified, effect, observation_index,
                                 reference_evidence)
        self._states[env_id] = state
        return self.state(env_id)

    def _backward_guidance(self, p, committed_state):
        """Use strong current-state evidence to re-read unfinished earlier requirements."""
        guidance = p.clone()
        guidance[committed_state + 1:] = 0
        mass = guidance.sum()
        return guidance / mass if mass > self.config.min_candidate_mass else None

    def _update_located(self, state, soft, qualified, effect, observation_index,
                        reference_evidence):
        committed = state.committed_state
        located = None if qualified is None else int(qualified.argmax())

        if located is not None and located < committed:
            guidance = self._backward_guidance(qualified, committed)
            if guidance is None:
                self._uncertain(state, "candidate_mass_too_small")
                return
            state.belief = guidance.tolist()
            self._clear_completion(state)
            state.status = "active"
            state.reason = "awaiting_reanchor_confirmation"
            state.uncertain_updates = 0
            if state.pending_rollback_state == located:
                state.pending_rollback_count += 1
            else:
                state.pending_rollback_state, state.pending_rollback_count = located, 1
            if state.pending_rollback_count < self.config.confirmation_steps:
                return
            if state.retry_budget_remaining == 0:
                state.status, state.reason = "stopped", "retry_budget_exhausted"
                return
            state.retry_budget_remaining -= 1
            state.active_attempt_id += 1
            self._set_location(state, qualified, observation_index)
            return

        state.pending_rollback_state, state.pending_rollback_count = None, 0
        if state.active_transition is None:
            state.belief = soft.tolist()
            state.status, state.reason = "completed", None
            state.uncertain_updates = 0
            return

        transition = state.active_transition
        window_matches_attempt = (
            effect is not None
            and effect.attempt_id == state.active_attempt_id
            and effect.transition_id == transition
            and effect.start_observation_index >= state.attempt_start_observation_index
            and effect.end_observation_index > state.last_consumed_effect_window_end
        )
        eligible = window_matches_attempt and self._quality_ok(effect.quality)
        support = effect.support if eligible else 0.0
        if window_matches_attempt:
            state.last_consumed_effect_window_end = effect.end_observation_index

        prior = torch.tensor(state.belief, dtype=soft.dtype)
        u = torch.zeros_like(prior[:-1])
        opened = torch.zeros_like(u, dtype=torch.bool)
        u[transition] = support
        opened[transition] = eligible
        candidate, mass = fuse_belief(prior, soft, u, opened)
        if float(mass) <= self.config.min_candidate_mass:
            state.status, state.reason = "active", "candidate_mass_too_small_hold_progress"
            state.uncertain_updates = 0
            self._clear_completion(state)
            return

        state.belief = candidate.tolist()
        state.status = "active"
        state.reason = None
        state.uncertain_updates = 0
        if reference_evidence is not None and eligible:
            values = torch.as_tensor(reference_evidence).detach().cpu().flatten()
            if not torch.isfinite(values).all():
                raise ValueError("reference evidence must be finite")
            state.reference_evidence = values.tolist()

        next_state = transition + 1
        consistent = (eligible and support >= self.config.min_completion_support
                      and located == next_state)
        if not consistent:
            self._clear_completion(state)
            if eligible and support >= self.config.min_completion_support and located == transition:
                state.reason = "effect_support_without_state_advance"
            elif (eligible and support < self.config.min_completion_support
                  and located == next_state):
                state.reason = "state_advance_without_effect_support"
            elif located is not None and located > next_state:
                state.reason = "forward_skip_not_committed"
            elif effect is not None and window_matches_attempt and not eligible:
                state.reason = "effect_evidence_not_qualified"
            return

        if state.pending_completion_transition == transition:
            state.pending_completion_count += 1
        else:
            state.pending_completion_transition, state.pending_completion_count = transition, 1
        if state.pending_completion_count < self.config.confirmation_steps:
            state.reason = "awaiting_progress_confirmation"
            return

        state.completion_log.append(CompletionRecord(
            observation_index=observation_index, transition_id=transition,
            attempt_id=state.active_attempt_id, support=float(support),
            evidence_window_end=effect.end_observation_index,
        ))
        state.committed_state = next_state
        state.active_transition = next_state if next_state < len(state.belief) - 1 else None
        state.active_attempt_id += 1
        state.attempt_start_observation_index = observation_index
        state.reference_evidence = []
        state.attempt_updates = 0
        self._clear_completion(state)
        if state.active_transition is None:
            state.status = "completed"
            state.reason = None
