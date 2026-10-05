"""Online model interface: one observed decision, selected native action chunks.

No simulator, runner, history reader or safe-pause command is implemented here.
The caller supplies actual causal history features and current observations,
and executes only returned env_ids/row_indices. Unknown/completed/stopped rows
have NO action row; a zero-filled replacement action is never manufactured.

The cached/shared prompt and online quality/condition checks follow the same
score -> runtime -> lookup order as JointStructuredDiffusionPolicy training.
Runtime state is caller-owned, persists by stable environment ID, and requires
explicit reset when the environment, prompt or model version changes.

Version boundary: runtime bindings check prompt UID/model version and validity
masks, NOT an encoding-content fingerprint. Although the encoder validates its
full cache key on each call, the runtime does not retain normalizer_version or
token_budget. The caller MUST reset affected envs on ANY encoding content,
normalizer or token-budget change, even with identical UID/model/masks. Explicit
encodings must remain immutable during a bound episode; matching masks cannot
prove matching memory contents. There is no cross-configuration belief reuse.
"""

from dataclasses import replace
from typing import Hashable, Sequence

import torch
from torch import Tensor

from .structured_obs_encoder import StructuredContext
from .structured_runtime import RuntimeStep, StructuredRuntime
from .structured_training import JointStructuredDiffusionPolicy


def _batch_vector(value, name, batch, *, boolean=False, integer=False):
    if not isinstance(value, Tensor) or value.shape != (batch,):
        raise ValueError(name + " must be an explicit tensor [B]")
    if boolean and value.dtype != torch.bool:
        raise ValueError(name + " must have bool dtype")
    if integer and value.dtype != torch.long:
        raise ValueError(name + " must have int64 dtype")


@torch.inference_mode()
def online_step(
    policy: JointStructuredDiffusionPolicy, runtime: StructuredRuntime, *,
    context: StructuredContext, current_obs: dict[str, Tensor],
    env_ids: Sequence[Hashable], prompt_uid: str, model_version: str,
    observation_index: Tensor, observation_time: Tensor, quality: Tensor,
    history_sufficient: Tensor, condition_check_supports_rollback: Tensor | None = None,
    recoverable: Tensor | None = None, fixed_action_prefix: Tensor | None = None,
    generator: torch.Generator | None = None, need_weights=False,
    average_attn_weights=False,
):
    """Return action/action_pred [Nactive,H,Da] and its row_indices/env_ids.

    Observations and fixed_action_prefix are UNNORMALIZED native policy values;
    context history tokens are already encoded/normalized (encode_history).
    This interface requires one real query per supplied env (no batch padding).
    context.active_mask is only a shape placeholder: the runtime predicts the
    action allow mask anew, as in joint training. No external stage/allow label
    overrides the model decision. Prompt may be an explicit shared encoding or
    an existing versioned policy.prompt cache; it is never re-encoded here.

    Prefix shape/finite checks apply even when all rows stop or native inpaint
    is disabled; a valid prefix is used only if the original policy flag is on.
    The entire native action horizon is returned. Execution-prefix slicing is
    still the caller/runner's responsibility.
    """
    if policy.training or runtime.training:
        raise ValueError("Online inference requires policy.eval() and runtime.training=False")
    if not isinstance(context, StructuredContext):
        raise TypeError("An explicit StructuredContext is required")
    env_ids = tuple(env_ids)
    batch = len(env_ids)
    if not batch or len(set(env_ids)) != batch:
        raise ValueError("Environment IDs must uniquely identify a nonempty batch")
    if not all(isinstance(x, str) and x for x in (prompt_uid, model_version)):
        raise ValueError("Prompt UID and model version must be explicit nonempty strings")
    if context.prior_belief is not None or context.effect_eligible is not None:
        raise ValueError("Online prior/attempt eligibility must come from the model runtime")
    if context.cache_key is not None and (context.cache_key.prompt_uid != prompt_uid
                                         or context.cache_key.model_version != model_version):
        raise ValueError("Prompt cache identity/version disagrees with the runtime binding")
    _batch_vector(context.active_mask, "context.active_mask", batch, boolean=True)
    for value, name in ((observation_index, "observation_index"),
                        (observation_time, "observation_time"), (quality, "quality"),
                        (history_sufficient, "history_sufficient")):
        _batch_vector(value, name, batch, integer=name == "observation_index",
                      boolean=name == "history_sufficient")
    if (not observation_time.is_floating_point() or not quality.is_floating_point()
            or not torch.isfinite(observation_time).all() or (observation_index < 0).any()
            or not torch.isfinite(quality).all() or ((quality < 0) | (quality > 1)).any()):
        raise ValueError("Require observed nonnegative indices, finite actual clocks and quality in [0,1]")
    for value, name in ((condition_check_supports_rollback, "condition_check_supports_rollback"),
                        (recoverable, "recoverable")):
        if value is not None:
            _batch_vector(value, name, batch, boolean=True)
    if (not isinstance(current_obs, dict)
            or not set(policy.obs_encoder.current_keys).issubset(current_obs)
            or set(current_obs) - set(policy.obs_encoder.current_keys) - policy.obs_encoder.ignored_keys):
        raise ValueError("Only declared native current/ignored observations are accepted")
    # Match the adapter: ignored language/goal fields can have another horizon
    # and never enter TS features, normalization or action conditioning.
    current_obs = {key: current_obs[key] for key in policy.obs_encoder.current_keys}
    for value in current_obs.values():
        if not isinstance(value, Tensor) or value.ndim < 2 or value.shape[:2] != (batch, policy.obs_encoder.current_horizon):
            raise ValueError("Current observations must have the native [B,To,...] dimensions")
    if fixed_action_prefix is not None:
        if (not isinstance(fixed_action_prefix, Tensor) or not fixed_action_prefix.is_floating_point()
                or fixed_action_prefix.ndim != 3 or fixed_action_prefix.shape[0] != batch
                or fixed_action_prefix.shape[2] != policy.action_dim
                or fixed_action_prefix.shape[1] > policy.action_horizon
                or not torch.isfinite(fixed_action_prefix).all()):
            raise ValueError("Fixed action prefix must be finite [B,L,Da] with L<=native horizon")

    tokens, offsets, valid = context.history_tokens, context.history_offsets, context.history_valid
    if (tokens.ndim != 4 or tokens.shape[0] != batch or valid.dtype != torch.bool
            or valid.shape != tokens.shape[:3] or offsets.shape != tokens.shape[:2]):
        raise ValueError("History requires tokens[B,W,M,D], offsets[B,W], bool valid[B,W,M]")
    observed = valid.any(-1)
    if (not torch.isfinite(tokens[valid]).all() or not torch.isfinite(offsets[observed]).all()
            or (offsets[observed] > 0).any() or not ((offsets == 0) & observed).any(-1).all()):
        raise ValueError("Every query needs finite past-only history and its real current anchor")
    encoding = policy.obs_encoder.resolve_encoding(context)
    state_valid = encoding.diagnostics["state_valid"]
    transition_valid = encoding.diagnostics["transition_valid"]
    if (state_valid.ndim != 2 or state_valid.shape[0] != 1 or state_valid.dtype != torch.bool
            or transition_valid.dtype != torch.bool
            or transition_valid.shape != (1, state_valid.shape[1] - 1)):
        raise ValueError("Online batch requires one shared prompt's valid state/transition masks")

    # Preflight every existing binding before any batch member is appended.
    new_envs = []
    for row, env_id in enumerate(env_ids):
        try:
            bound = runtime.binding(env_id)
        except KeyError:
            new_envs.append(env_id)
            continue
        if (bound["prompt_uid"] != prompt_uid or bound["model_version"] != model_version
                or not torch.equal(bound["state_valid"], state_valid[0].cpu())
                or not torch.equal(bound["transition_valid"], transition_valid[0].cpu())):
            raise ValueError("Prompt/model/structure changed; explicitly reset this environment before rebinding")
        if bound["last_observation_index"] is not None:
            if (int(observation_index[row]) <= bound["last_observation_index"]
                    or float(observation_time[row]) <= bound["last_observation_time"]):
                raise ValueError("Duplicate/out-of-order observation: collect a new observation")
    for env_id in new_envs:
        runtime.bind_prompt(env_id, prompt_uid, model_version,
                            state_valid=state_valid[0], transition_valid=transition_valid[0])
    query_valid = torch.ones(batch, dtype=torch.bool, device=tokens.device)
    context = replace(context, active_mask=query_valid)
    context = policy.append_runtime_history(
        runtime, context, observation_index=observation_index,
        observation_time=observation_time, query_valid=query_valid, env_ids=env_ids)
    sensor_rows = quality > 0
    normalized_current = policy.normalizer.normalize({key:value.masked_fill(
        (~sensor_rows).reshape(-1, *([1] * (value.ndim - 1))), 0) for key,value in current_obs.items()})
    current_tokens = (policy.obs_encoder.encode_current_observation(normalized_current)
        if context.current_tokens is None else context.current_tokens.masked_fill(~sensor_rows[:, None, None], 0))
    scores = policy.obs_encoder.score_context(context, current_tokens=current_tokens)
    p, effect = scores["located"]["probabilities"], scores["effect"]
    decisions = []
    for row, env_id in enumerate(env_ids):
        index = int(observation_index[row])
        window = runtime.new_effect_window(env_id, index)
        if window and not bool(effect["valid"][row, runtime.state(env_id).active_transition]):
            window = {}
        decisions.append(runtime.step(env_id, RuntimeStep(
            index, p[row], effect["logits"][row], effect["valid"][row], float(quality[row]),
            bool(history_sufficient[row] & scores["evidence"]["usable"][row]),
            condition_check_supports_rollback=(False if condition_check_supports_rollback is None
                                               else bool(condition_check_supports_rollback[row])),
            recoverable=True if recoverable is None else bool(recoverable[row]), **window)))
    belief = torch.stack([decision.belief for decision in decisions])
    active = torch.tensor([decision.action_allowed for decision in decisions], dtype=torch.bool, device=p.device)
    clean_obs = {}
    for key, value in current_obs.items():
        if not torch.isfinite(value[active]).all():
            raise ValueError("Current observations of action-eligible rows must be finite")
        clean_obs[key] = value.masked_fill((~active).reshape(-1, *([1] * (value.ndim - 1))), 0)
    normalized_obs = policy.normalizer.normalize(clean_obs)
    condition, metadata = policy.obs_encoder.condition_from_scores(
        normalized_obs, context, scores, belief=belief, belief_mass=belief.sum(-1),
        active_mask=active, actor_beta=torch.stack([d.actor_beta for d in decisions]),
        need_weights=need_weights, average_attn_weights=average_attn_weights,
        current_tokens=current_tokens.masked_fill(~active[:, None, None], 0))
    allowed = active & metadata["valid_rows"]
    indices = allowed.nonzero(as_tuple=True)[0]
    selected_ids = tuple(env_ids[row] for row in indices.cpu().tolist())
    actions = torch.empty((len(indices), policy.action_horizon, policy.action_dim),
                          device=policy.device, dtype=policy.dtype)
    if len(indices):
        # Exact native predict_action construction: zeros in raw action space,
        # prefix assignment, then whole-buffer normalization only for inpaint.
        cond_data = torch.zeros_like(actions)
        cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
        if fixed_action_prefix is not None and policy.inpaint_fixed_action_prefix:
            length = fixed_action_prefix.shape[1]
            prefix = fixed_action_prefix.to(device=cond_data.device, dtype=cond_data.dtype)
            cond_data[:, :length] = prefix[indices]
            cond_mask[:, :length] = True
            cond_data = policy.normalizer["action"].normalize(cond_data)
        sampling_kwargs = dict(policy.kwargs)
        if generator is not None:
            sampling_kwargs["generator"] = generator
        sampled = policy.conditional_sample(
            condition_data=cond_data, condition_mask=cond_mask, local_cond=None,
            global_cond=condition[indices], **sampling_kwargs)
        if sampled.shape != actions.shape or not torch.isfinite(sampled).all():
            raise RuntimeError("Native diffusion returned invalid action shape/values")
        actions = policy.normalizer["action"].unnormalize(sampled)
        if not torch.isfinite(actions).all():
            raise RuntimeError("Action unnormalization returned nonfinite values")
    return dict(row_indices=indices, env_ids=selected_ids, action=actions, action_pred=actions,
                allow_mask=allowed, runtime_decisions=tuple(decisions), obs_encoder_metadata=metadata)
