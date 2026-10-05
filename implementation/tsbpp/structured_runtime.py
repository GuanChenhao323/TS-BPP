"""Shared M10/M14 runtime for online decisions and differentiable short unrolls.

Discrete commitment decisions belong to BeliefUpdater. This module retains a
parallel live tensor belief used for soft actor guidance. Locator/verifier
disagreement can withhold a progress commit without vetoing every actor call.
Thresholds are mandatory BeliefConfig inputs for commitment, not arbitrary
fallbacks or universal scientific constants.

History accepts features of ALREADY observed frames (including only executed
actions if the caller projects actions). This module checks clocks/indices; it
cannot audit the provenance of arbitrary feature tensors. Online quality,
history sufficiency and recoverability checks must come from permitted
observations, never task/stage/retry labels or simulator predicates. The legacy
rollback-support field is retained only for API/provenance compatibility; a
backward re-anchor is inferred from repeated qualified current-state evidence.

Integration order is score -> step -> lookup(decision.actor_beta). Do not pass
decision.belief as StructuredContext.prior_belief at the same inference point:
the legacy StructuredObsEncoder would fuse a second time. This module does not
call the diffusion policy, change its loss, or provide a runner/safe-pause action.
"""

from dataclasses import dataclass, field
import math
from typing import Callable, Hashable, Iterable, Optional

import torch
from torch import Tensor

from .belief import BeliefConfig, BeliefUpdater, fuse_belief
from .types import EffectEvidence, RuntimeState


class ActionBlockedError(RuntimeError):
    """No actor call was made because usable guidance was unavailable or execution ended."""


@dataclass(frozen=True)
class RuntimeStep:
    """One model prediction, with no ground-truth stage or completion argument.

    locator_probabilities [J+1], effect_logits/effect_valid [J]. The optional
    observed effect window is bound to the registry's current attempt, not to a
    supplied stage number. A caller retaining an asynchronously scored window
    must also pass its original effect_attempt_id so stale results are rejected.
    With no window, effect logits cannot advance a transition.
    """

    observation_index: int
    locator_probabilities: Tensor
    effect_logits: Tensor
    effect_valid: Tensor
    quality: float
    history_sufficient: bool
    effect_window_start: Optional[int] = None
    effect_window_end: Optional[int] = None
    effect_attempt_id: Optional[int] = None
    effect_quality: Optional[float] = None
    condition_check_supports_rollback: bool = False
    recoverable: bool = True


@dataclass(frozen=True)
class RuntimeHistory:
    """Single-env evidence-encoder/StructuredContext tensors, already batched."""

    tokens: Tensor                 # [1,W,M,D]
    offsets: Tensor                # [1,W], actual seconds relative to query
    valid: Tensor                  # [1,W,M]
    observation_indices: tuple[int, ...]
    reference_mask: Tensor         # [1,W], attempt reference vs recent history


@dataclass(frozen=True)
class RuntimeDecision:
    state: RuntimeState            # detached, serializable registry snapshot
    belief: Tensor                 # [J+1], live during training
    beta: Tensor                   # [J], live during training, zero if blocked
    actor_beta: Tensor             # [J], detached by default (M10.7)
    action_allowed: bool
    effect_eligible: Tensor        # [J], at most one current-attempt window
    evidence_consumed: bool

    def call_actor(self, actor: Callable, *args, **kwargs):
        """Only active decisions may invoke an actor; no synthetic hold action."""
        if not self.action_allowed:
            raise ActionBlockedError(f"Actor blocked: {self.state.status} ({self.state.reason})")
        return actor(*args, **kwargs)


@dataclass(frozen=True)
class _Frame:
    index: int
    time: float
    tokens: Tensor
    valid: Tensor


@dataclass
class _Environment:
    prompt_uid: str
    model_version: str
    state_valid: Tensor
    transition_valid: Tensor
    frames: list[_Frame] = field(default_factory=list)
    reference: Optional[_Frame] = None
    belief: Optional[Tensor] = None
    last_submitted_effect_end: int = -1


class StructuredRuntime:
    """No global state: create a fresh instance for each training unroll batch.

    `training` changes gradient retention only; all thresholds, confirmation,
    rollback and evidence-consumption rules are identical to inference. The
    default recent history is eight real frames over <=2s plus one attempt
    reference when that frame is outside the selected recent set (M7/M10).
    No padding or missing observations are invented. Caller batches may pad
    these tensors only with an explicit false validity mask.
    """

    def __init__(self, config: BeliefConfig, *, training=False,
                 stop_gradient_beta=True, history_steps=8,
                 history_seconds=2.0, max_history_observations=256):
        if (not isinstance(history_steps, int) or not isinstance(max_history_observations, int)
                or history_steps < 1 or max_history_observations < history_steps
                or not math.isfinite(history_seconds) or history_seconds <= 0):
            raise ValueError("History requires positive time/steps and sufficient capacity")
        self.config = config
        self.training = bool(training)
        self.stop_gradient_beta = bool(stop_gradient_beta)
        self.history_steps = history_steps
        self.history_seconds = history_seconds
        self.max_history_observations = max_history_observations
        self.registry = BeliefUpdater(config)
        self._environments: dict[Hashable, _Environment] = {}

    def bind_prompt(self, env_id, prompt_uid, model_version, *, state_valid,
                    transition_valid):
        """Bind once; changing prompt/version requires explicit reset(env_ids)."""
        if env_id in self._environments:
            raise ValueError("Environment already bound; reset before changing/rebinding a prompt")
        if not all(isinstance(x, str) and x for x in (prompt_uid, model_version)):
            raise ValueError("Prompt UID and model version must be explicit nonempty strings")
        if (not isinstance(state_valid, Tensor) or state_valid.dtype != torch.bool
                or state_valid.ndim != 1 or state_valid.numel() < 2
                or not isinstance(transition_valid, Tensor)
                or transition_valid.dtype != torch.bool
                or transition_valid.shape != (state_valid.numel() - 1,)):
            raise ValueError("Expected bool state_valid[J+1], transition_valid[J], J>=1")
        self._environments[env_id] = _Environment(
            prompt_uid, model_version, state_valid.detach().cpu().clone(),
            transition_valid.detach().cpu().clone())

    def reset(self, env_ids: Optional[Iterable[Hashable]] = None):
        ids = list(self._environments) if env_ids is None else list(env_ids)
        self.registry.reset(ids)
        for env_id in ids:
            self._environments.pop(env_id, None)

    def state(self, env_id):
        return self.registry.state(env_id)

    def has_environment(self, env_id):
        return env_id in self._environments

    def binding(self, env_id):
        """Read-only binding/clock snapshot, also before the first prediction.

        Tensor masks are cloned; callers cannot mutate the live registry or
        its history through this public preflight interface.
        """
        env = self._environments[env_id]
        last = env.frames[-1] if env.frames else None
        return dict(prompt_uid=env.prompt_uid, model_version=env.model_version,
                    state_valid=env.state_valid.clone(), transition_valid=env.transition_valid.clone(),
                    last_observation_index=None if last is None else last.index,
                    last_observation_time=None if last is None else last.time)

    def attempt_reference(self, env_id):
        """Snapshot of the model's own attempt anchor, before history mutation."""
        reference = self._environments[env_id].reference
        if reference is None:
            return None
        return dict(observation_index=reference.index, observation_time=reference.time,
                    tokens=reference.tokens.clone(), valid=reference.valid.clone())

    def append_observation(self, env_id, *, observation_index, observation_time,
                           tokens, valid):
        env = self._environments[env_id]
        if (not isinstance(observation_index, int) or observation_index < 0
                or not math.isfinite(observation_time)):
            raise ValueError("Observed frame requires a nonnegative index and finite actual time")
        if (not isinstance(tokens, Tensor) or tokens.ndim != 2 or not tokens.is_floating_point()
                or min(tokens.shape) < 1 or not isinstance(valid, Tensor)
                or valid.dtype != torch.bool or valid.shape != tokens.shape[:1]
                or valid.device != tokens.device):
            raise ValueError("Expected floating tokens[M,D] and bool valid[M] on the same device")
        if not torch.isfinite(tokens[valid]).all():
            raise ValueError("Valid observation features must be finite")
        if env.frames:
            previous = env.frames[-1]
            if observation_index <= previous.index or observation_time <= previous.time:
                raise ValueError("Observation indices and actual times must strictly increase")
            if (tokens.shape != previous.tokens.shape or tokens.device != previous.tokens.device
                    or tokens.dtype != previous.tokens.dtype):
                raise ValueError("History token shape/device/dtype cannot change within an episode")
        clean = tokens.masked_fill(~valid[:, None], 0)
        if not self.training:
            clean = clean.detach()
        env.frames.append(_Frame(observation_index, float(observation_time),
                                 clean.clone(), valid.clone()))
        del env.frames[:-self.max_history_observations]

    def _frame(self, env, observation_index):
        for frame in reversed(env.frames):
            if frame.index == observation_index:
                return frame
        raise ValueError("Query observation is absent from retained real history")

    def history(self, env_id, observation_index):
        env = self._environments[env_id]
        current = self._frame(env, observation_index)
        frames = [f for f in env.frames if f.index <= observation_index
                  and f.time >= current.time - self.history_seconds]
        if len(frames) > self.history_steps:
            indices = ([len(frames) - 1] if self.history_steps == 1 else
                       torch.linspace(0, len(frames) - 1, self.history_steps).round().long().tolist())
            frames = [frames[i] for i in indices]
        # Reference is the actual observation at the attempt boundary, not a
        # completion label. It can precede the 2s recent window by construction.
        reference = env.reference
        selected = {f.index for f in frames}
        if reference is not None and reference.index <= observation_index and reference.index not in selected:
            frames = sorted([reference, *frames], key=lambda f: f.index)
        tokens = torch.stack([f.tokens for f in frames]).unsqueeze(0)
        valid = torch.stack([f.valid for f in frames]).unsqueeze(0)
        offsets = torch.tensor([[f.time - current.time for f in frames]],
                               dtype=torch.float64, device=tokens.device)
        reference_mask = torch.tensor([[reference is not None and f.index == reference.index
                                        for f in frames]], device=tokens.device)
        return RuntimeHistory(tokens, offsets, valid, tuple(f.index for f in frames), reference_mask)

    def new_effect_window(self, env_id, observation_index):
        """Return RuntimeStep kwargs from model-derived attempt bookkeeping.

        Initialization/terminal/stopped rows return {}. Otherwise the window
        spans the last submitted/consumed observation (or attempt start) to the
        new, actually appended query. This metadata identifies newly observed
        evidence; it does not manufacture observations or a completion score.
        """
        env = self._environments[env_id]
        self._frame(env, observation_index)
        if env.belief is None:
            return {}
        state = self.registry.state(env_id)
        if state.active_transition is None or state.status == "stopped":
            return {}
        start = max(state.attempt_start_observation_index,
                    state.last_consumed_effect_window_end, env.last_submitted_effect_end)
        if observation_index <= max(start, state.current_observation_index):
            raise ValueError("Effect window requires a newly observed inference point")
        return dict(effect_window_start=start, effect_window_end=observation_index,
                    effect_attempt_id=state.active_attempt_id)

    def step(self, env_id, prediction: RuntimeStep):
        """Consume exactly one newly observed model inference point.

        Duplicate inference/window calls raise before changing the registry.
        Even a low-quality submitted window may not be resubmitted later with a
        new confidence: collect a genuinely newer observation instead.
        """
        env = self._environments[env_id]
        frame = self._frame(env, prediction.observation_index)
        old = None if env.belief is None else self.registry.state(env_id)
        if old is not None and prediction.observation_index <= old.current_observation_index:
            raise ValueError("Duplicate or out-of-order inference observation")
        p, logits, valid = (prediction.locator_probabilities, prediction.effect_logits,
                            prediction.effect_valid)
        if (not isinstance(p, Tensor) or p.shape != env.state_valid.shape or not p.is_floating_point()
                or not isinstance(logits, Tensor) or logits.shape != env.transition_valid.shape
                or not logits.is_floating_point() or logits.device != p.device
                or not isinstance(valid, Tensor) or valid.dtype != torch.bool
                or valid.shape != logits.shape or valid.device != p.device):
            raise ValueError("Model scores require p[J+1], logits[J], bool effect_valid[J]")
        if not torch.isfinite(p).all() or (p < 0).any() or not torch.isfinite(logits[valid]).all():
            raise ValueError("Model probabilities and valid effect logits must be finite/nonnegative")
        if frame.tokens.device != p.device:
            raise ValueError("History and model scores must use the same device")
        # Float32 fusion avoids half precision underflow; float64 callers retain
        # their precision. Casting preserves the gradient into the model heads.
        registry_p = p.detach()
        dtype = torch.float64 if p.dtype == torch.float64 else torch.float32
        p = p.to(dtype).masked_fill(~env.state_valid.to(p.device), 0)
        p = p / p.sum().clamp_min(torch.finfo(dtype).tiny)
        support = logits.to(dtype).masked_fill(~valid, 0).sigmoid()
        if not self.training:
            p, support = p.detach(), support.detach()
        if env.belief is not None and (env.belief.device != p.device or env.belief.dtype != p.dtype):
            raise ValueError("Belief device/dtype cannot change within an episode")
        eligible = torch.zeros_like(valid)
        effect = None
        end = prediction.effect_window_end
        if prediction.effect_window_start is None:
            if any(x is not None for x in (end, prediction.effect_attempt_id, prediction.effect_quality)):
                raise ValueError("Effect metadata requires an explicitly observed window start")
        else:
            if old is None or old.active_transition is None or old.status == "stopped":
                raise ValueError("No active attempt exists for this effect window")
            start = prediction.effect_window_start
            end = prediction.observation_index if end is None else end
            if (not isinstance(start, int) or not isinstance(end, int)
                    or not old.attempt_start_observation_index <= start < end <= prediction.observation_index):
                raise ValueError("Effect window must be observed and within the current attempt")
            known_indices = {f.index for f in env.frames}
            if env.reference is not None:
                known_indices.add(env.reference.index)
            # Registry/ledger boundaries were checked against real appended
            # frames when they were first submitted; bounded history can later
            # evict those tensors without invalidating their observed clock.
            known_indices.update((old.current_observation_index,
                                  old.last_consumed_effect_window_end,
                                  env.last_submitted_effect_end))
            if start not in known_indices or end not in known_indices:
                raise ValueError("Effect window endpoints must be actually appended observations")
            if end <= max(old.last_consumed_effect_window_end, env.last_submitted_effect_end):
                raise ValueError("Duplicate/stale effect evidence window; new observations are required")
            if (prediction.effect_attempt_id is not None
                    and prediction.effect_attempt_id != old.active_attempt_id):
                raise ValueError("Stale effect attempt ID")
            if not bool(valid[old.active_transition] & env.transition_valid[old.active_transition].to(p.device)):
                raise ValueError("Current attempt has no valid model effect score")
            quality = prediction.quality if prediction.effect_quality is None else prediction.effect_quality
            if not math.isfinite(float(quality)) or not 0 <= quality <= 1:
                raise ValueError("Effect quality must lie in [0,1]")
            eligible[old.active_transition] = quality >= self.config.min_quality
            effect = EffectEvidence(old.active_attempt_id, old.active_transition, start, end,
                                    float(support[old.active_transition].detach()), float(quality))

        if old is None:
            new = self.registry.initialize(
                env_id, env.prompt_uid, env.model_version, registry_p,
                observation_index=prediction.observation_index, quality=prediction.quality,
                history_sufficient=prediction.history_sufficient, valid_states=env.state_valid,
                recoverable=prediction.recoverable)
            # Even before a discrete state is committed, a usable locator may
            # provide soft prompt-reading guidance. A truly empty/tiny locator
            # remains zero exactly as in the detached registry.
            belief = (p if sum(new.belief) > self.config.min_candidate_mass else p * 0)
        else:
            new = self.registry.update(
                env_id, registry_p, observation_index=prediction.observation_index,
                quality=prediction.quality, history_sufficient=prediction.history_sufficient,
                effect=effect, condition_check_supports_rollback=prediction.condition_check_supports_rollback,
                recoverable=prediction.recoverable)
            if new.status == "stopped":
                belief = env.belief
            elif (not self.registry._quality_ok(prediction.quality)
                  or not prediction.history_sufficient or not prediction.recoverable):
                belief = env.belief
            elif old.committed_state is None or old.active_transition is None:
                belief = p
            elif (new.committed_state is not None
                  and new.committed_state < old.committed_state):
                belief = p
            elif new.reason == "awaiting_reanchor_confirmation":
                belief = p.clone()
                belief[old.committed_state + 1:] = 0
                mass = belief.sum()
                belief = belief / mass if float(mass.detach()) > self.config.min_candidate_mass else env.belief
            elif new.reason == "candidate_mass_too_small_hold_progress":
                belief = env.belief
            else:
                candidate, mass = fuse_belief(env.belief, p, support, eligible)
                belief = (candidate if float(mass.detach()) > self.config.min_candidate_mass
                          else env.belief)
        # Guard drift between detached bookkeeping and differentiable guidance.
        expected = belief.new_tensor(new.belief)
        if not torch.allclose(belief.detach(), expected, rtol=2e-5, atol=2e-6):
            raise RuntimeError("Differentiable belief disagrees with BeliefUpdater")
        env.belief = belief
        if effect is not None:
            env.last_submitted_effect_end = end
        if new.committed_state is not None and (old is None or old.committed_state is None
                                                or new.active_attempt_id != old.active_attempt_id):
            env.reference = frame
        beta_mass = belief[:-1] * env.transition_valid.to(device=p.device, dtype=p.dtype)
        input_usable = (self.registry._quality_ok(prediction.quality)
                        and prediction.history_sufficient and prediction.recoverable)
        # Soft guidance and discrete progress commitment are deliberately
        # separated. A learned-head disagreement may keep progress uncommitted
        # while still allowing the actor to retry/replan the unfinished
        # requirement. Completed/stopped or unusable-input rows remain blocked.
        committed_route_ok = (new.committed_state is None or
                              (new.active_transition is not None
                               and bool(env.transition_valid[new.active_transition])))
        active = (new.status not in ("completed", "stopped") and input_usable
                  and committed_route_ok
                  and float(beta_mass.sum().detach()) > self.config.min_candidate_mass)
        beta = beta_mass / (beta_mass.sum() + self.config.epsilon) if active else beta_mass * 0
        actor_beta = beta.detach() if self.stop_gradient_beta else beta
        consumed = (effect is not None
                    and new.last_consumed_effect_window_end > old.last_consumed_effect_window_end
                    and (new.committed_state == old.committed_state
                         or len(new.completion_log) > len(old.completion_log)))
        return RuntimeDecision(new, belief, beta, actor_beta, active, eligible, consumed)

    def unroll(self, env_id, predictions: Iterable[RuntimeStep]):
        """Sequential convenience API (including U=4), identical to step calls.

        The iterable can be a generator: each next prediction can read the
        preceding model-derived attempt/state before scoring its own history.
        No detaches, ground-truth initialization or per-step registry resets.
        """
        return [self.step(env_id, prediction) for prediction in predictions]
