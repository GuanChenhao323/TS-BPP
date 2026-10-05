"""Engineering adapter to native BPP observation/diffusion interfaces.

This is NOT a complete TS-BPP trainer or online controller. Callers must supply
audited prompt times/terminal observations, causal history features, and an
explicit runtime active/attempt decision. There is no W-label generation,
auxiliary loss, contiguous training unroll, threshold calibration, or execution
registry here. A differentiable prior is passed per call, never read from the
detached inference registry. No original BPP source is modified.
"""

from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Optional

import torch
from torch import Tensor

from behavior_prompting.train_network.model.common.base_obs_encoder import BaseObsEncoder
from behavior_prompting.train_network.policy.diffusion_unet_policy import DiffusionUnetPolicy

from .belief import fuse_belief
from .prompt_structure import StructureEncoding, pad_structure_encodings
from .progress_alignment import ProgressStateEncoder
from .stage_lookup import StageAwarePromptLookup
from .types import TokenType


@dataclass(frozen=True)
class PromptCacheKey:
    """Caller-owned versions; change them whenever weights/normalization change."""

    prompt_uid: str
    model_version: str
    normalizer_version: str
    token_budget: str

    def __post_init__(self):
        if any(not isinstance(value, str) or not value for value in vars(self).values()):
            raise ValueError("All prompt cache identifiers must be nonempty strings")


@dataclass(frozen=True)
class StructuredContext:
    """Explicit inputs for ONE causal decision, not persistent runtime state.

    history_tokens [B,W,M,D] are already projected observation features;
    history_offsets [B,W] are real seconds relative to the current observation;
    history_valid [B,W,M] masks only actually observed tokens. Future target
    actions, task IDs, oracle stages, and elapsed-task-time features are forbidden.
    active_mask [B] comes from the caller's calibrated online decision, NOT GT.
    reference_mask [B,W] marks the runtime's own current-attempt observation;
    an all-false mask explicitly represents an uninitialized attempt.
    On initialization omit BOTH prior_belief and effect_eligible. Subsequently
    pass differentiable prior [B,J+1] and a bool [B,J] eligible mask with at most
    one genuinely new, current-attempt evidence window per row. These inputs
    cannot by themselves prove correct evidence-window accounting.

    Supply encoding for differentiable training; or cache_key for an explicitly
    cached inference prompt. Cached tensors are never used for training.
    """

    history_tokens: Tensor
    history_offsets: Tensor
    history_valid: Tensor
    active_mask: Tensor
    reference_mask: Tensor
    encoding: Optional[StructureEncoding] = None
    prior_belief: Optional[Tensor] = None
    effect_eligible: Optional[Tensor] = None
    cache_key: Optional[PromptCacheKey] = None
    current_tokens: Optional[Tensor] = None  # shared native current graph for online scoring/action


class InvalidStructuredRows(RuntimeError):
    """No action was sampled, including for valid members of a mixed batch."""

    def __init__(self, valid_rows):
        self.valid_rows = valid_rows.detach().clone()
        super().__init__("Structured conditioning has invalid rows; the entire batch was stopped before diffusion")


def _expand(value, batch):
    if value.shape[0] == 1:
        return value.expand(batch, *value.shape[1:])
    if value.shape[0] != batch:
        raise ValueError("Prompt batch must be one or equal the observation batch")
    return value


class StructuredObsEncoder(BaseObsEncoder):
    """Reuse native current vision, query positions, decoder and concatenation.

    The reviewed initial configuration requires shared prompt/current vision,
    identical current query modalities and flattened diffusion conditioning.
    Native attention sinks are shared, prepended only for lookup, and neutral to
    stage bias. Replaced native prompt pooling/positional parameters are
    not registered in this adapter. Shared visual parameters appear only once in
    optimizer groups, with their original backbone learning-rate rules.
    """

    def __init__(self, native_pair_encoder, tokenizer, structure_encoder,
                 evidence_encoder, locator, verifier, *, progress_encoder=None,
                 stage_strength=1.0, stop_gradient_beta=True, locator_source='history'):
        super().__init__()
        pair = native_pair_encoder
        native = pair.obs_encoder
        if (not pair.prompt_with_obs_decoder_enabled or not pair.flatten_output
                or pair.ignore_prompt
                or native.concat_prompt_and_receding
                or native.separate_prompt_and_receding_obs_encoders
                or not native.prompt_current_obs_has_same_keys_as_current_obs):
            raise ValueError("Unsupported native configuration for the initial structured adapter")
        if tokenizer.shared_obs_encoder is not native.receding_obs_encoder:
            raise ValueError("Prompt tokenizer must share the exact native current encoder")
        self.current_encoder = native.receding_obs_encoder
        self.current_rgb_keys = tuple(native.current_obs_rgb_keys)
        self.current_low_dim_keys = tuple(native.current_obs_low_dim_keys)
        self.current_keys = self.current_rgb_keys + self.current_low_dim_keys
        self.ignored_keys = {key for key, spec in pair.shape_meta["obs"].items()
                             if spec.get("ignore_by_policy", False)}
        self.current_horizon = native.receding_obs_horizon
        self.n_emb = native.n_emb
        self.current_token_count = self.current_horizon * native.num_modalities_current_obs
        self.query_position = pair.prompt_current_obs_pos_emb  # same Parameter
        if self.query_position.shape != (1, self.current_token_count, self.n_emb):
            raise ValueError("Native query positions disagree with current observation tokens")
        self.attention_sink_tokens = pair.attention_sink_tokens if pair.attention_sink_enabled else None
        self.num_attention_sink_tokens = pair.num_attention_sink_tokens if pair.attention_sink_enabled else 0
        if (self.attention_sink_tokens is not None
                and self.attention_sink_tokens.shape != (1, self.num_attention_sink_tokens, self.n_emb)):
            raise ValueError("Native attention sinks disagree with the decoder memory width")
        self.tokenizer = tokenizer
        self.structure_encoder = structure_encoder
        self.evidence_encoder = evidence_encoder
        self.locator = locator
        self.verifier = verifier
        self.progress_encoder = (ProgressStateEncoder(dim=self.n_emb)
                                 if progress_encoder is None else progress_encoder)
        if not isinstance(self.progress_encoder, ProgressStateEncoder):
            raise TypeError("progress_encoder must implement the reviewed CRPA ProgressStateEncoder")
        if locator_source not in ('history', 'native_current'):
            raise ValueError('Choose an explicit locator evidence source')
        self.locator_source = locator_source
        self.lookup = StageAwarePromptLookup(
            pair.prompt_with_obs_decoder, pair.prompt_with_obs_decoder_n_head,
            strength=stage_strength, stop_gradient_beta=stop_gradient_beta)
        self._call_context = None
        self._require_valid = False
        self._cache = None
        self._cache_key = None
        self._diagnostics = {}

    def output_shape(self):
        # No dummy forward, random sampling, prompt cache, or runtime mutation.
        return (1, 2 * self.current_token_count * self.n_emb)

    def encode_prompt(self, normalized_inputs):
        """One prompt, with one shared visual pass for structure and CRPA.

        The tokenizer exposes a second *view* of the already encoded prompt
        observations (progress_chunks) before action/chunk-ordinal additions.
        No second visual backbone forward is permitted here.
        """
        tokens = self.tokenizer(**normalized_inputs)
        encoded = self.structure_encoder.forward_tokens(tokens)
        if tokens.progress_chunks is None or len(tokens.progress_chunks) != len(tokens.chunks):
            raise ValueError("CRPA requires state-only progress chunks for every prompt chunk")
        progress = self.progress_encoder.encode_chunks(tokens.progress_chunks)
        progress_targets = self.progress_encoder.content_targets(tokens.progress_chunks)
        diagnostics = dict(encoded.diagnostics)
        diagnostics["progress_embeddings"] = progress.unsqueeze(0)
        diagnostics["progress_content_targets"] = progress_targets.unsqueeze(0)
        diagnostics["progress_embedding_semantics"] = (
            "observation/proprio content only; no prompt action/chunk ordinal/source time")
        diagnostics["progress_source_chunk_indices"] = tokens.source_chunk_indices.detach().clone()
        return StructureEncoding(encoded.structure, diagnostics)

    def encode_current_progress(self, current_tokens, *, valid_mask=None, native_horizon=False):
        """Map native observation tokens into the shared CRPA state space.

        Prompt progress chunks contain one physical observation.  Native current
        observations contain horizon=2 frames, so the query path uses only the
        latest frame's native modality tokens.  Historical comparison references
        already contain one observation and therefore pass native_horizon=False.
        """
        if (not isinstance(current_tokens, Tensor) or current_tokens.ndim != 3
                or current_tokens.shape[-1] != self.n_emb):
            raise ValueError("Current progress input must be native [B,N,D] tokens")
        if native_horizon:
            modalities = len(self.current_keys)
            expected = self.current_horizon * modalities
            if current_tokens.shape[1] != expected:
                raise ValueError("Native current tokens do not match horizon x modality layout")
            current_tokens = current_tokens.reshape(
                current_tokens.shape[0], self.current_horizon, modalities, self.n_emb)[:, -1]
            if valid_mask is not None:
                if valid_mask.shape != (current_tokens.shape[0], expected):
                    raise ValueError("Native progress validity mask has incompatible shape")
                valid_mask = valid_mask.reshape(
                    current_tokens.shape[0], self.current_horizon, modalities)[:, -1]
        padding = None
        if valid_mask is not None:
            if valid_mask.shape != current_tokens.shape[:2] or valid_mask.dtype != torch.bool:
                raise ValueError("Progress validity mask must be bool [B,N]")
            padding = ~valid_mask
        return self.progress_encoder.encode_current(current_tokens, padding_mask=padding)

    def _encoding_for(self, context):
        if context.encoding is not None:
            if context.cache_key is not None:
                raise ValueError("Provide explicit encoding OR a cached prompt key")
            return context.encoding
        if self.training:
            raise ValueError("Training requires a fresh differentiable prompt encoding")
        if self._cache is None or context.cache_key != self._cache_key:
            raise ValueError("No matching versioned inference prompt cache")
        return self._cache

    def resolve_encoding(self, context):
        """Read the fresh/cached encoding with the same version/training guards.

        Online setup uses its predicted validity masks before scoring history;
        callers must treat the returned encoding as immutable.
        """
        if not isinstance(context, StructuredContext):
            raise ValueError("An explicit StructuredContext is required")
        return self._encoding_for(context)

    def _prepend_native_sinks(self, structure):
        if self.attention_sink_tokens is None:
            return structure
        # Match native BPP: prepend before lookup's batch expansion, not while
        # caching/encoding the prompt. Never mutate structure or its diagnostics.
        memory = structure.memory
        sinks = self.attention_sink_tokens.to(dtype=memory.dtype).expand(memory.shape[0], -1, -1)
        shape = (memory.shape[0], self.num_attention_sink_tokens)
        return replace(
            structure,
            memory=torch.cat((sinks, memory), dim=1),
            token_type=torch.cat((structure.token_type.new_full(shape, TokenType.SINK),
                                  structure.token_type), dim=1),
            token_transition_id=torch.cat((structure.token_transition_id.new_full(shape, -1),
                                           structure.token_transition_id), dim=1),
            memory_key_padding_mask=torch.cat((structure.memory_key_padding_mask.new_zeros(shape),
                                                structure.memory_key_padding_mask), dim=1),
        )

    def score_context(self, context, *, current_tokens=None):
        """Score observed history once, before the runtime's discrete decision.

        The returned tensors remain differentiable. No labels or inference
        registry enter this path. The online runtime can consume p/u and then
        call condition_from_scores without applying belief fusion twice.
        """
        if not isinstance(context, StructuredContext):
            raise ValueError("An explicit StructuredContext is required")
        encoding = self._encoding_for(context)
        structure = encoding.structure
        if structure.states is None or structure.transition_tokens is None:
            raise ValueError("Explicit state and transition payloads are required")
        batch = context.history_tokens.shape[0]
        active = context.active_mask
        if not isinstance(active, Tensor) or active.dtype != torch.bool or active.shape != (batch,):
            raise ValueError("active_mask must be an explicit bool [B] runtime decision")
        states = _expand(structure.states, batch)
        transitions = _expand(structure.transition_tokens, batch)
        state_valid = _expand(encoding.diagnostics["state_valid"], batch)
        transition_valid = _expand(encoding.diagnostics["transition_valid"], batch)
        if (state_valid.dtype != torch.bool or transition_valid.dtype != torch.bool
                or state_valid.shape != states.shape[:2]
                or transition_valid.shape != transitions.shape[:2]
                or states.shape[1] != transitions.shape[1] + 1):
            raise ValueError("Explicit state/transition validity must match predicted structure")
        if self.locator_source == 'native_current' and current_tokens is None:
            raise ValueError('Native-current locator requires shared current query tokens')
        evidence = self.evidence_encoder(context.history_tokens, context.history_offsets,
            context.history_valid, context.reference_mask,
            current_tokens=(current_tokens + self.query_position.to(current_tokens.dtype)
                            if self.locator_source == 'native_current' else None))
        located = self.locator(evidence["state"], states, state_valid)
        effect = self.verifier(transitions, evidence["evidence"], transition_valid,
                               evidence["usable"][:, None].expand(-1, evidence["evidence"].shape[1]))
        return {"encoding": encoding, "state_valid": state_valid,
                "transition_valid": transition_valid, "evidence": evidence,
                "located": located, "effect": effect}

    def forward(self, obs_dict, need_weights=False, average_attn_weights=False,
                *, context=None):
        context = self._call_context if context is None else context
        current_tokens = self.encode_current_observation(obs_dict)
        scores = self.score_context(context, current_tokens=current_tokens)
        located, effect = scores["located"], scores["effect"]
        transition_valid = scores["transition_valid"]
        p = located["probabilities"]
        if (context.prior_belief is None) != (context.effect_eligible is None):
            raise ValueError("prior_belief and effect_eligible must be supplied together")
        if context.prior_belief is None:
            belief, mass = p, p.sum(-1)
        else:
            eligible = context.effect_eligible
            if (eligible.dtype != torch.bool or eligible.shape != transition_valid.shape
                    or (eligible.sum(-1) > 1).any() or (eligible & ~effect["valid"]).any()):
                raise ValueError("Eligibility must name at most one valid current-attempt transition")
            belief, mass = fuse_belief(context.prior_belief, p,
                                       effect["logits"].sigmoid(), eligible)
        return self.condition_from_scores(
            obs_dict, context, scores, belief=belief, belief_mass=mass,
            active_mask=context.active_mask, need_weights=need_weights,
            average_attn_weights=average_attn_weights, current_tokens=current_tokens)

    def encode_current_observation(self, obs_dict, *, rgb_features=None):
        """Encode one normalized actual query once for compatible prompt views."""
        required = self.current_keys if rgb_features is None else self.current_low_dim_keys
        if (not set(required).issubset(obs_dict)
                or set(obs_dict) - set(self.current_keys) - self.ignored_keys):
            raise ValueError("Only declared native current/ignored observation keys may enter this adapter")
        current_obs = {key: obs_dict[key] for key in self.current_keys if key in obs_dict}
        batch = next(iter(current_obs.values())).shape[0]
        if any(value.shape[:2] != (batch, self.current_horizon) for value in current_obs.values()):
            raise ValueError("Current observation horizon must equal native BPP's horizon")
        if rgb_features is None:
            current, _ = self.current_encoder(current_obs, rgb_keys=self.current_rgb_keys,
                                              low_dim_keys=self.current_low_dim_keys)
        else:
            from .temporal_visual import assemble_native_cls
            current = assemble_native_cls(self.current_encoder, current_obs, rgb_features,
                rgb_keys=self.current_rgb_keys, low_dim_keys=self.current_low_dim_keys)
        return current.reshape(batch, self.current_token_count, self.n_emb)

    def condition_from_scores(self, obs_dict, context, scores, *, belief,
                              belief_mass, active_mask, actor_beta=None, current_tokens=None, need_weights=False,
                              average_attn_weights=False):
        """Native current/lookup conditioning using an already updated belief.

        The caller supplies either predicted soft training stages or an online
        runtime decision. This method performs no fusion, threshold decision,
        or second history/head forward. Evidence and payload validity apply to
        both routes; deployment confidence is enforced by the online caller.
        """
        required = self.current_keys if current_tokens is None else self.current_low_dim_keys
        if (not set(required).issubset(obs_dict)
                or set(obs_dict) - set(self.current_keys) - self.ignored_keys):
            raise ValueError("Only declared native current/ignored observation keys may enter this adapter")
        obs_dict = {key: obs_dict[key] for key in self.current_keys if key in obs_dict}
        batch = context.history_tokens.shape[0]
        for value in obs_dict.values():
            if value.shape[:2] != (batch, self.current_horizon):
                raise ValueError("Current observation horizon must equal native BPP's horizon")
        evidence, located, effect = scores["evidence"], scores["located"], scores["effect"]
        p, transition_valid = located["probabilities"], scores["transition_valid"]
        structure = scores["encoding"].structure
        mass, active = belief_mass, active_mask
        if (belief.shape != p.shape or not torch.isfinite(belief).all()
                or (belief < 0).any() or mass.shape != (batch,)
                or not torch.isfinite(mass).all() or (mass < 0).any()
                or active.shape != (batch,) or active.dtype != torch.bool):
            raise ValueError("Runtime belief/mass/active dimensions or values are invalid")
        if (belief.masked_select(~scores["state_valid"]) != 0).any():
            raise ValueError("Runtime belief places mass on an invalid predicted state")
        beta_mass = belief[:, :-1] * transition_valid.to(belief.dtype)
        denominator = beta_mass.sum(-1, keepdim=True)
        beta = beta_mass / torch.where(denominator > 0, denominator, torch.ones_like(denominator))
        if actor_beta is not None:
            if (actor_beta.shape != transition_valid.shape
                    or not torch.isfinite(actor_beta).all() or (actor_beta < 0).any()
                    or (actor_beta.masked_select(~transition_valid) != 0).any()):
                raise ValueError("Runtime actor beta must match valid predicted transitions")
            beta = actor_beta
        active = active & evidence["usable"] & located["usable"] & (mass > 0)
        current = self.encode_current_observation(obs_dict) if current_tokens is None else current_tokens
        if (not isinstance(current, Tensor) or not current.is_floating_point()
                or current.shape != (batch, self.current_token_count, self.n_emb)
                or not torch.isfinite(current).all()):
            raise ValueError("Current query tokens must match the native encoded observation")
        looked_up = self.lookup(current, self._prepend_native_sinks(structure), beta, query_position=self.query_position,
                                active_mask=active, need_weights=need_weights,
                                average_attn_weights=average_attn_weights)
        metadata = {
            "valid_rows": looked_up.valid_rows,
            "locator_logits": located["logits"], "locator_probabilities": p,
            "effect_logits": effect["logits"], "effect_valid": effect["valid"],
            "evidence_usable": evidence["usable"], "belief": belief,
            "belief_mass": mass, "beta": beta,
        }
        if need_weights:
            # Keep the native diagnostic's columns aligned with the original
            # structure. The two slices retain their actual, unrenormalized mass.
            metadata["prompt_with_obs_transfomer_attention_weights"] = looked_up.attention_weights[..., self.num_attention_sink_tokens:]
            if self.attention_sink_tokens is not None:
                metadata["attention_sink_weights"] = looked_up.attention_weights[..., :self.num_attention_sink_tokens]
        self._diagnostics = metadata
        if self._require_valid and not bool(looked_up.valid_rows.all()):
            raise InvalidStructuredRows(looked_up.valid_rows)
        # Preserve native current-then-lookup token ordering and flattening.
        return torch.cat((current, looked_up.tokens), dim=1).reshape(batch, -1), metadata

    @contextmanager
    def use_context(self, context, *, require_valid=True):
        """Synchronous per-call bridge; cleared on success AND exceptions.

        It transports live tensors to the unchanged native policy forward. It
        is not an inference registry, cache, or cross-batch training state.
        Concurrent/reentrant calls on the same adapter are explicitly rejected.
        """
        if self._call_context is not None:
            raise RuntimeError("Structured context calls cannot be nested or concurrent")
        self._call_context, self._require_valid = context, require_valid
        try:
            yield
        finally:
            self._call_context, self._require_valid = None, False

    def get_diagnostics(self):
        """Live tensor diagnostics; auxiliary supervision is caller-owned."""
        return dict(self._diagnostics)

    def supports_prompting(self):
        return True

    def prompt(self, prompt_dict):
        """Cache a normalized native prompt with an EXPLICIT tsbpp sidecar.

        metadata['tsbpp'] must contain cache_key, action_valid [Bp,J,Ca],
        chunk_valid [Bp,J], obs_times {key:[Bp,J]}, action_times [Bp,J,Ca],
        terminal_obs {key:[Bp,*shape]}, and terminal_time [Bp]. Nothing is
        inferred from native prompt padding, eos, task ID, or timestamps absent
        from the native dataset. Terminal observations are already normalized.
        """
        if self.training or torch.is_grad_enabled():
            raise ValueError("Prompt caching is eval/no-grad only; use encode_prompt for training")
        self._cache, self._cache_key = None, None
        sidecar = prompt_dict.get("metadata", {}).get("tsbpp")
        required = {"cache_key", "action_valid", "chunk_valid", "obs_times",
                    "action_times", "terminal_obs", "terminal_time"}
        if not isinstance(sidecar, dict) or set(sidecar) != required:
            raise ValueError("A complete explicit tsbpp prompt sidecar is required")
        if not isinstance(sidecar["cache_key"], PromptCacheKey):
            raise ValueError("cache_key must be a PromptCacheKey")
        batch = prompt_dict["action"].shape[0]
        encodings = []
        for row in range(batch):
            inputs = {
                "chunk_obs": {key: value[row] for key, value in prompt_dict["obs"].items()},
                "actions": prompt_dict["action"][row],
                "obs_times": {key: value[row] for key, value in sidecar["obs_times"].items()},
                "terminal_obs": {key: value[row] for key, value in sidecar["terminal_obs"].items()},
                **{key: sidecar[key][row] for key in ("action_valid", "chunk_valid", "action_times", "terminal_time")},
            }
            encodings.append(self.encode_prompt(inputs))
        self._cache = pad_structure_encodings(encodings)
        self._cache_key = sidecar["cache_key"]

    def reset(self):
        self._cache, self._cache_key, self._diagnostics = None, None, {}
        self.current_encoder.reset()

    def train(self, mode=True):
        self.reset()
        return super().train(mode)

    def _apply(self, fn, recurse=True):
        self.reset()
        return super()._apply(fn, recurse=recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        self.reset()
        return super()._load_from_state_dict(*args, **kwargs)

    def get_optim_groups(self, lr, weight_decay):
        # Keep native visual/backbone LR rules; include each remaining parameter
        # exactly once, including frozen parameters handled by native groups.
        groups, seen = [], set()
        for group in self.current_encoder.get_optim_groups(lr, weight_decay):
            params = []
            for parameter in group["params"]:
                if id(parameter) not in seen:
                    params.append(parameter)
                    seen.add(id(parameter))
            if params:
                groups.append({**group, "params": params})
        decay, no_decay = [], []
        for name, parameter in self.named_parameters():
            if id(parameter) in seen or name == "_dummy_variable":
                continue
            seen.add(id(parameter))
            # Learned query/position/embedding tables and norms get no decay;
            # matrix-valued Linear/attention weights keep the usual decay.
            bucket = decay if parameter.ndim >= 2 and name.endswith("weight") and "embedding" not in name else no_decay
            bucket.append(parameter)
        for params, wd in ((decay, weight_decay), (no_decay, 0.0)):
            if params:
                groups.append({"params": params, "lr": lr, "weight_decay": wd})
        return groups


class StructuredDiffusionPolicy(DiffusionUnetPolicy):
    """Native diffusion engine with explicit context transport, not a trainer.

    compute_loss(batch) still returns ONLY the original scalar diffusion loss.
    batch['tsbpp_context'] is removed before native normalization. For inference,
    predict_action accepts the same native arguments plus tsbpp_context. Any
    invalid row aborts the entire batch BEFORE the UNet runs: callers may split
    valid environments into a separate explicitly audited request. No zero or
    partly valid action array is silently returned to an unchanged runner.
    """

    def compute_loss(self, batch):
        native = dict(batch)
        context = native.pop("tsbpp_context", None)
        with self.obs_encoder.use_context(context):
            return super().compute_loss(native)

    def predict_action(self, obs_dict, fixed_action_prefix=None, need_weights=False,
                       average_attn_weights=False, *, tsbpp_context=None):
        with self.obs_encoder.use_context(tsbpp_context):
            return super().predict_action(obs_dict, fixed_action_prefix, need_weights,
                                          average_attn_weights)

    @torch.inference_mode()
    def prompt(self, prompt_dict):
        # The native helper normalizes regular prompt obs/action once. Metadata
        # bypasses that helper, so normalize only the explicit terminal obs here.
        self.obs_encoder.reset()
        prompt = dict(prompt_dict)
        metadata = dict(prompt.get("metadata", {}))
        sidecar = dict(metadata.get("tsbpp", {}))
        if "terminal_obs" not in sidecar:
            raise ValueError("prompt requires an explicit real terminal observation sidecar")
        sidecar["terminal_obs"] = self.normalizer.get_prompt_normalizer().normalize(sidecar["terminal_obs"])
        metadata["tsbpp"] = sidecar
        prompt["metadata"] = metadata
        super().prompt(prompt)

    def set_normalizer(self, normalizer):
        self.obs_encoder.reset()
        return super().set_normalizer(normalizer)

    def get_diagnostics(self):
        return self.obs_encoder.get_diagnostics()
