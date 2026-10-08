"""Joint TS-BPP objectives on the native diffusion model.

Final W uses one BPP-style actor query plus sparse causal evidence and
cross-realization prompt progress. Multi-step sequence mode remains a diagnostic,
not a requirement to repeat the diffusion actor loss. P supervision is a
separately named privileged diagnostic; missing evidence stays unknown.
"""
from dataclasses import dataclass, replace
from contextlib import contextmanager
import math

import torch
from torch import Tensor

from .history_features import NativeHistoryFeatures
from .losses import masked_diffusion_mse
from .structured_obs_encoder import StructuredContext, StructuredDiffusionPolicy
from .structured_runtime import RuntimeStep, StructuredRuntime
from .structured_supervision import (map_supervision, auxiliary_supervision_losses,
                                    SUPERVISION_MODES, TrustedWindowSupervision)
from .prompt_pair_supervision import reviewed_pair_weights
from .training_reference import (
    ObservedTrainingReference, training_reference_context, validate_reference_support,
)
from .condition_event_supervision import (PredicateConditionEventSupervisionV2,
    map_condition_events, condition_event_losses)
from .instantaneous_condition_events import (InstantaneousConditionEventSupervision,
    map_instantaneous_events)
from .progress_alignment import (
    ProgressAlignmentConfig, SoftMonotoneAligner, pair_progress_loss,
    requirement_consistency_loss, shared_transition_scores, shared_transition_weights,
    progress_boundary_loss,
    weak_progress_targets, weak_locator_effect_loss, cycle_consistency_loss,
)


@dataclass(frozen=True)
class JointLossWeights:
    progress: float = 0.1
    match: float = 0.1
    boundary: float = 0.1
    locator: float = 0.1
    selection: float = 0.001
    invariance: float = 0.05
    requirement_consistency: float = 0.05

    def __post_init__(self):
        if any(not math.isfinite(v) or v < 0 for v in vars(self).values()):
            raise ValueError("Joint loss weights must be finite and nonnegative")


@dataclass(frozen=True)
class TrainingStep:
    obs: dict[str, Tensor]                 # native unnormalized current [B,2,...]
    action: Tensor                        # native unnormalized query chunk [B,H,Da]
    action_valid: Tensor                  # [B,H], known-good imitation/padding mask
    context: StructuredContext            # real projected history; no GT belief
    observation_index: Tensor             # [B], raw source index, not epoch progress
    action_index: Tensor                  # [B], raw query action start
    observation_time: Tensor              # [B], audited actual clock seconds
    query_valid: Tensor                   # [B], false for unroll-end padding
    observation_quality: Tensor           # [B], online observation check, not success
    history_sufficient: Tensor            # [B], online observability decision
    supervision: object = None            # TrustedWindowSupervision, LOSS ONLY
    condition_check_supports_rollback: Tensor | None = None  # online check [B]
    recoverable: Tensor | None = None      # online check [B], never a GT success flag
    comparison_reference: ObservedTrainingReference | None = None  # observed past, never a stage label
    current_tokens: Tensor | None = None  # explicit shared temporal visual graph, never a label


@dataclass(frozen=True)
class DiffusionRandomness:
    noise: Tensor
    perturbation: Tensor
    timesteps: Tensor


@dataclass(frozen=True)
class JointObjective:
    components: dict[str, Tensor]
    denominators: dict[str, float]
    weights: dict[str, float]


class JointStructuredDiffusionPolicy(StructuredDiffusionPolicy):
    """Use the native UNet/scheduler/optimizer plus the new jointly trained heads.

    compute_loss expects a mapping with steps (exactly U=4 by default),
    prompt_uid, query_uids, model_version, and query_stride. A fresh runtime is
    local to every call; no graph or execution state leaks between batches.
    """
    def __init__(self, *args, runtime_config, loss_weights=None,
                 approved_sidecars=None, approved_prompt_pairs=None,
                 supervision_mode="weak_obs", unroll_steps=4,
                 loss_supervision_provider=None, progress_alignment_config=None,
                 reference_progress_view="native", allow_legacy_reference_diagnostic=False, **kwargs):
        super().__init__(*args, **kwargs)
        if unroll_steps < 1:
            raise ValueError("unroll_steps must be positive")
        if supervision_mode not in SUPERVISION_MODES:
            raise ValueError("Choose W or a separately approved P diagnostic training mode")
        if (reference_progress_view not in {"native", "legacy_history_diagnostic"}
                or type(allow_legacy_reference_diagnostic) is not bool):
            raise ValueError("Require an explicit reference-progress view and diagnostic flag")
        if reference_progress_view == "legacy_history_diagnostic" and not allow_legacy_reference_diagnostic:
            raise ValueError("Legacy reference space is permitted only in an explicit bounded diagnostic")
        self.reference_progress_view = reference_progress_view
        self.allow_legacy_reference_diagnostic = allow_legacy_reference_diagnostic
        self.runtime_config = runtime_config
        self.loss_weights = loss_weights or JointLossWeights()
        self.approved_sidecars = dict(approved_sidecars or {})
        self.approved_prompt_pairs = dict(approved_prompt_pairs or {})
        self.supervision_mode = supervision_mode
        if loss_supervision_provider is not None and (
                supervision_mode != "privileged_diagnostic" or not callable(loss_supervision_provider)):
            raise ValueError("Dynamic loss-only labels require an explicit callable P diagnostic provider")
        if supervision_mode == "weak_progress" and loss_supervision_provider is not None:
            raise ValueError("W-CRPA cannot consume privileged/static target providers")
        self.loss_supervision_provider = loss_supervision_provider
        self.progress_alignment_config = ProgressAlignmentConfig(**(progress_alignment_config or {}))
        self.progress_aligner = SoftMonotoneAligner(
            self.progress_alignment_config.temperature,
            self.progress_alignment_config.drop_score,
            self.progress_alignment_config.score_mode)
        self.unroll_steps = unroll_steps
        # Register under obs_encoder: native optimizer grouping and EMA include
        # the new projection exactly once, without a second visual backbone.
        self.obs_encoder.history_features = NativeHistoryFeatures(
            self.action_dim, self.obs_encoder.n_emb, len(self.obs_encoder.current_keys))
        self._training_report = {}
        self._objective_receiver = None

    @contextmanager
    def capture_training_objective(self, receiver):
        """Expose live loss terms only within an explicit logical-batch scope."""
        if self._objective_receiver is not None or not callable(receiver):
            raise ValueError('Objective capture requires one nonnested callable receiver')
        self._objective_receiver = receiver
        try:
            yield
        finally:
            self._objective_receiver = None

    def encode_training_prompt(self, prompt):
        """One unpadded shared prompt, normalized once, including real endpoint.

        Accept LocalPromptTokenizer keyword names, with unnormalized numeric
        fields. Explicit source-time and padding metadata is never normalized.
        This remains differentiable and never writes an inference prompt cache.
        """
        inputs = dict(prompt)
        normalizer = self.normalizer.get_prompt_normalizer()
        inputs["chunk_obs"] = normalizer.normalize(inputs["chunk_obs"])
        inputs["terminal_obs"] = normalizer.normalize(inputs["terminal_obs"])
        inputs["actions"] = normalizer["action"].normalize(inputs["actions"])
        return self.obs_encoder.encode_prompt(inputs)

    def encode_history(self, history):
        """Batched read_native_history fields for ONE unroll inference point.

        The reader owns RGB flip/resize/range and raw-action conversion; this
        method owns native numeric normalization, exactly once.
        """
        normalized_obs = self.normalizer.normalize(history["history_obs"])
        normalized_actions = self.normalizer["action"].normalize(history["history_action_exec"])
        return self.obs_encoder.history_features(
            self.obs_encoder.current_encoder, normalized_obs,
            rgb_keys=self.obs_encoder.current_rgb_keys,
            low_dim_keys=self.obs_encoder.current_low_dim_keys,
            pair_valid=history["history_pair_valid"],
            observation_offsets=history["history_offsets"],
            executed_actions=normalized_actions,
            action_valid=history["history_action_valid"],
            action_offsets=history["history_action_offsets"], rgb_features=history.get('rgb_features'),
            rgb_valid=history.get('history_rgb_valid'))

    def encode_history_views(self, history):
        """Normalize once and expose both views from one native observation call.

        The original encode_history execution entry remains unchanged, including
        its module forward hooks. Only this explicit dual-view producer is used
        to construct a W comparison reference. It does not call encode_history
        followed by another visual pass.
        """
        normalized_obs = self.normalizer.normalize(history["history_obs"])
        normalized_actions = self.normalizer["action"].normalize(history["history_action_exec"])
        return self.obs_encoder.history_features.encode_views(
            self.obs_encoder.current_encoder, normalized_obs,
            rgb_keys=self.obs_encoder.current_rgb_keys,
            low_dim_keys=self.obs_encoder.current_low_dim_keys,
            pair_valid=history["history_pair_valid"],
            observation_offsets=history["history_offsets"],
            executed_actions=normalized_actions,
            action_valid=history["history_action_valid"],
            action_offsets=history["history_action_offsets"], rgb_features=history.get('rgb_features'),
            rgb_valid=history.get('history_rgb_valid'))

    def prepare_training_batch(self, batch, *, encoding=None):
        """collate_causal_unroll -> shared prompt -> real history -> U steps.

        Call this INSIDE the policy forward's autocast/DDP scope. Prompt inputs
        use the unbatched tokenizer keyword contract. Online quality and history
        sufficiency are mandatory [U,B] tensors; there is no default success or
        recoverability label. Native full action chunks come from the collator.
        """
        if encoding is None:
            encoding = self.encode_training_prompt(batch["prompt"])
        raw_steps, size = batch["steps"], len(batch["query_uids"])
        for name in ("observation_quality", "history_sufficient"):
            if batch[name].shape != (len(raw_steps), size):
                raise ValueError(name + " must explicitly cover [U,B]")
        supervision = batch.get("supervision", [None] * len(raw_steps))
        if len(supervision) != len(raw_steps):
            raise ValueError("Supervision must align with actual unroll queries")
        reference = None
        if 'comparison_reference' in batch:
            from .canonical_joint_batch import ObservedComparisonReference
            raw_reference = batch['comparison_reference']
            if tuple(raw_reference['source_uids']) != tuple(batch['query_uids']):
                raise ValueError('Comparison reference belongs to a different query source')
            if (raw_reference['valid'].dtype != torch.bool
                    or raw_reference['observation_index'].dtype != torch.long
                    or any(raw_reference[name].shape != (size,) for name in (
                        'valid', 'observation_index', 'observation_time'))):
                raise ValueError('Comparison reference metadata must identify each query row')
            views = self.encode_history_views(raw_reference['history'])
            if raw_reference['history']['history_pair_valid'].shape[1] != 1:
                raise ValueError('Require one actual observed comparison anchor per row')
            identities = (raw_reference['identities'] if 'identities' in raw_reference else tuple(ObservedComparisonReference(int(raw_reference['observation_index'][row]),
                float(raw_reference['observation_time'][row])) if bool(raw_reference['valid'][row]) else None
                for row in range(size)))
            reference = ObservedTrainingReference(identities,
                views.tokens[:, 0], views.valid[:, 0],
                native_tokens=views.native_observations[:, 0],
                native_valid=views.native_valid[:, 0])
            reference_present = validate_reference_support(reference,
                observation_index=raw_steps[0]['meta']['observation_index'],
                observation_time=raw_steps[0]['meta']['observation_time'])
            if bool((reference_present != raw_reference['valid']).any()):
                rows = (reference_present != raw_reference['valid']).nonzero(as_tuple=True)[0].tolist()
                raise ValueError('Comparison reference metadata disagrees with observed source rows: ' + str([
                    dict(row=row, query_uid=batch['query_uids'][row],
                         reference_identity=None if identities[row] is None else vars(identities[row]),
                         reference_valid=bool(raw_reference['valid'][row])) for row in rows]))
        steps = []
        for index, raw in enumerate(raw_steps):
            tokens, offsets, valid = self.encode_history(raw["history"])
            metadata = raw["meta"]
            context = StructuredContext(tokens, offsets, valid, metadata["query_valid"],
                                        torch.zeros_like(offsets, dtype=torch.bool), encoding=encoding)
            checks = {name: None if name not in batch else batch[name][index]
                      for name in ("condition_check_supports_rollback", "recoverable")}
            current_tokens = None
            if 'rgb_features' in raw:
                clean = {key:value.masked_fill((~metadata['query_valid']).reshape(
                    -1, *([1] * (value.ndim - 1))), 0) for key,value in raw['obs'].items()}
                current_tokens = self.obs_encoder.encode_current_observation(
                    self.normalizer.normalize(clean), rgb_features=raw['rgb_features'])
            steps.append(TrainingStep(
                obs=raw["obs"], action=raw["action"], action_valid=raw["action_valid"], context=context,
                observation_index=metadata["observation_index"], action_index=metadata["action_index"],
                observation_time=metadata["observation_time"], query_valid=metadata["query_valid"],
                observation_quality=batch["observation_quality"][index],
                history_sufficient=batch["history_sufficient"][index], comparison_reference=reference,
                supervision=supervision[index], current_tokens=current_tokens, **checks))
        return {**batch, "steps": steps}

    def diffusion_prediction(self, condition, normalized_actions, *, randomness=None):
        """Exact native input perturbation/epsilon convention; expose shared RNG.

        The caller repeats condition/actions for train_diffusion_n_samples.
        Returning the randomness lets compatible prompts use identical noisy
        query actions AND timesteps for the optional invariance objective.
        """
        trajectory = normalized_actions
        if trajectory.ndim != 3 or trajectory.shape[1:] != (self.action_horizon, self.action_dim):
            raise ValueError("A full native query action chunk is required")
        if randomness is None:
            randomness = DiffusionRandomness(
                torch.randn(trajectory.shape, device=trajectory.device),
                torch.randn(trajectory.shape, device=trajectory.device),
                torch.randint(0, self.noise_scheduler.config.num_train_timesteps,
                              (trajectory.shape[0],), device=trajectory.device).long())
        if (randomness.noise.shape != trajectory.shape or randomness.perturbation.shape != trajectory.shape
                or randomness.timesteps.shape != trajectory.shape[:1]
                or randomness.timesteps.dtype != torch.long
                or (randomness.timesteps < 0).any()
                or (randomness.timesteps >= self.noise_scheduler.config.num_train_timesteps).any()):
            raise ValueError("Shared diffusion randomness has incompatible dimensions/timesteps")
        noisy = self.noise_scheduler.add_noise(
            trajectory, randomness.noise + self.input_pertub * randomness.perturbation,
            randomness.timesteps)
        prediction = self.model(noisy, randomness.timesteps, local_cond=None, global_cond=condition)
        prediction_type = self.noise_scheduler.config.prediction_type
        if prediction_type not in ("epsilon", "sample"):
            raise ValueError(f"Unsupported prediction type {prediction_type}")
        target = randomness.noise if prediction_type == "epsilon" else trajectory
        return prediction, target, randomness

    def invariance_loss(self, condition_a, condition_b, normalized_actions, action_valid,
                        pair_weights, *, randomness=None):
        """Optional primitive for already-reviewed compatible prompt pairs.

        A single query tensor is shared by both predictions. Unknown pairing
        must carry weight zero; task identity alone is not a compatibility test.
        Both predictions receive gradients. This optional primitive is NOT
        implicitly enabled for unreviewed pairs in compute_loss.
        """
        if (pair_weights.shape != normalized_actions.shape[:1]
                or not torch.isfinite(pair_weights).all() or (pair_weights < 0).any()
                or action_valid.dtype != torch.bool or action_valid.shape != normalized_actions.shape[:2]):
            raise ValueError("Compatibility weights and action validity must match query rows")
        mask = action_valid & (pair_weights.detach()[:, None] > 0)
        if not bool(mask.any()):
            return condition_a.flatten()[:0].sum() + condition_b.flatten()[:0].sum()
        rows = mask.any(-1)
        clean = normalized_actions[rows].masked_fill(~action_valid[rows, :, None], 0)
        if randomness is not None:
            randomness = DiffusionRandomness(randomness.noise[rows], randomness.perturbation[rows],
                                             randomness.timesteps[rows])
        pred_a, _, randomness = self.diffusion_prediction(condition_a[rows], clean, randomness=randomness)
        pred_b, _, _ = self.diffusion_prediction(condition_b[rows], clean, randomness=randomness)
        weights = pair_weights.detach()[rows, None].expand_as(action_valid[rows])[mask[rows]]
        return ((pred_a[mask[rows]] - pred_b[mask[rows]]).square().mean(-1) * weights).sum() / weights.sum()

    def _progress_pair_objective(self, primary, paired, *, alignment=None):
        """CRPA + requirement/boundary consistency for two reviewed success prompts."""
        za = primary.diagnostics.get("progress_embeddings")
        zb = paired.diagnostics.get("progress_embeddings")
        if (za is None or zb is None or za.shape[0] != 1 or zb.shape[0] != 1):
            raise ValueError("CRPA requires one unpadded progress embedding sequence per prompt")
        za, zb = za[0], zb[0]
        if alignment is None:
            alignment = self.progress_aligner(za, zb)
        # A supplied alignment is the same-step differentiable result owned by
        # the triplet caller. Never cache it across updates or detach it here.
        cfg = self.progress_alignment_config
        progress, parts = pair_progress_loss(
            za, zb, alignment,
            contrastive_temperature=cfg.contrastive_temperature,
            min_match_mass=cfg.min_match_mass,
            nce_weight=cfg.nce_weight,
            mass_weight=cfg.mass_weight,
            terminal_weight=cfg.terminal_weight)
        target_a = primary.diagnostics.get("progress_content_targets")
        target_b = paired.diagnostics.get("progress_content_targets")
        if (target_a is None or target_b is None
                or target_a.shape[0] != 1 or target_b.shape[0] != 1):
            raise ValueError("CRPA content-anchor targets are missing")
        anchor = .5 * (
            self.obs_encoder.progress_encoder.content_anchor_loss(za, target_a[0])
            + self.obs_encoder.progress_encoder.content_anchor_loss(zb, target_b[0]))
        progress = progress + cfg.content_anchor_weight * anchor
        parts["content_anchor"] = anchor

        requirement, req_mass = requirement_consistency_loss(
            primary.structure.states[0], paired.structure.states[0],
            primary.structure.transition_tokens[0], paired.structure.transition_tokens[0],
            primary.diagnostics["state_chunk_support"][0],
            paired.diagnostics["state_chunk_support"][0],
            primary.diagnostics["transition_chunk_support"][0],
            paired.diagnostics["transition_chunk_support"][0],
            alignment)

        shared_a, shared_b = shared_transition_scores(alignment, za, zb)
        weight_a, weight_b = shared_transition_weights(alignment)
        boundary_a, boundary_den_a = progress_boundary_loss(
            primary.diagnostics["boundary_logits"],
            primary.diagnostics["chunk_action_masks"],
            shared_a, target_weight=weight_a)
        boundary_b, boundary_den_b = progress_boundary_loss(
            paired.diagnostics["boundary_logits"],
            paired.diagnostics["chunk_action_masks"],
            shared_b, target_weight=weight_b)
        boundary_den = boundary_den_a + boundary_den_b
        boundary = ((boundary_a * boundary_den_a + boundary_b * boundary_den_b)
                    / boundary_den if boundary_den > 0 else
                    boundary_a + boundary_b)
        return {
            "progress": progress,
            "requirement_consistency": requirement,
            "boundary": boundary,
        }, {
            "progress": 1.,
            "requirement_consistency": req_mass["state_mass"] + req_mass["transition_mass"],
            "boundary": boundary_den,
            "left_match_mass_mean": float(alignment.left_match_mass.detach().mean()),
            "right_match_mass_mean": float(alignment.right_match_mass.detach().mean()),
            "left_drop_mean": float(alignment.left_drop_posterior.detach().mean()),
            "right_drop_mean": float(alignment.right_drop_posterior.detach().mean()),
            "nce": float(parts["nce"].detach()),
            "mass": float(parts["mass"].detach()),
            "terminal": float(parts["terminal"].detach()),
            "content_anchor": float(parts["content_anchor"].detach()),
        }

    def _progress_triplet_objective(self, primary, paired, third):
        """Average all pair objectives and add transitive CRPA cycle consistency."""
        za = primary.diagnostics["progress_embeddings"][0]
        zb = paired.diagnostics["progress_embeddings"][0]
        zc = third.diagnostics["progress_embeddings"][0]
        # Exactly three pair-HMM calls, shared by pair losses and cycle. This
        # keeps all original objectives and all their gradient contributions.
        ab = self.progress_aligner(za, zb)
        ac = self.progress_aligner(za, zc)
        bc = self.progress_aligner(zb, zc)
        pair_ab, report_ab = self._progress_pair_objective(primary, paired, alignment=ab)
        pair_ac, report_ac = self._progress_pair_objective(primary, third, alignment=ac)
        pair_bc, report_bc = self._progress_pair_objective(paired, third, alignment=bc)
        cycle = cycle_consistency_loss(ab, bc, ac)
        cfg = self.progress_alignment_config
        return {
            "progress": ((pair_ab["progress"] + pair_ac["progress"] + pair_bc["progress"]) / 3
                         + cfg.cycle_weight * cycle),
            "requirement_consistency": (
                pair_ab["requirement_consistency"] + pair_ac["requirement_consistency"]
                + pair_bc["requirement_consistency"]) / 3,
            "boundary": (pair_ab["boundary"] + pair_ac["boundary"] + pair_bc["boundary"]) / 3,
        }, {
            "progress": 1.,
            "requirement_consistency": (
                report_ab["requirement_consistency"] + report_ac["requirement_consistency"]
                + report_bc["requirement_consistency"]) / 3,
            "boundary": (
                report_ab["boundary"] + report_ac["boundary"] + report_bc["boundary"]) / 3,
            "cycle": float(cycle.detach()),
            "pair_reports": {"ab": report_ab, "ac": report_ac, "bc": report_bc},
            "status": "active_triplet",
        }

    def _weak_progress_auxiliary(self, step, encoding, scores, current_tokens):
        """Final-W locator/effect targets from detached learned progress posteriors."""
        prompt_progress = encoding.diagnostics.get("progress_embeddings")
        state_support = encoding.diagnostics.get("state_chunk_support")
        state_weight = encoding.diagnostics.get("state_expected_evidence_count")
        transition_weight = encoding.diagnostics.get("transition_expected_evidence_count")
        if (prompt_progress is None or state_support is None
                or state_weight is None or transition_weight is None
                or prompt_progress.shape[0] != 1 or state_support.shape[0] != 1):
            raise ValueError("W-CRPA requires progress embeddings and predicted state/transition support")
        current_progress = self.obs_encoder.encode_current_progress(
            current_tokens, native_horizon=True)
        target_options = dict(
            temperature=self.progress_alignment_config.target_temperature,
            state_support_weight=state_weight,
            transition_support_weight=transition_weight)
        targets = weak_progress_targets(
            current_progress, prompt_progress[0], state_support[0], **target_options)
        reference_valid = current_progress.new_zeros(len(current_progress), dtype=torch.bool)
        if step.comparison_reference is not None:
            reference = step.comparison_reference
            reference_valid = validate_reference_support(reference,
                observation_index=step.observation_index, observation_time=step.observation_time,
                require_native=True)
            progress_tokens, progress_valid = reference.progress_view(
                mode=self.reference_progress_view,
                allow_legacy_diagnostic=self.allow_legacy_reference_diagnostic)
            reference_rows = reference_valid.nonzero(as_tuple=True)[0]
            if len(reference_rows):
                # Encode only actual observations. Absent rows never enter the
                # progress projector or become synthetic reference posteriors.
                reference_progress = self.obs_encoder.encode_current_progress(
                    progress_tokens[reference_rows], valid_mask=progress_valid[reference_rows])
                reference_targets = weak_progress_targets(
                    current_progress[reference_rows], prompt_progress[0], state_support[0],
                    reference_progress=reference_progress,
                    reference_valid=reference_valid[reference_rows], **target_options)
                for key in ('reference_state_posterior', 'effect_target', 'effect_weight'):
                    value = reference_targets[key]
                    # Shape-only storage: absent rows have no effect weight and
                    # are excluded from statistics and calibration below.
                    targets[key] = value.new_zeros((len(current_progress), *value.shape[1:])).index_copy(
                        0, reference_rows, value)
        # Match P's existing real-query/evidence eligibility. Prediction-owned
        # prompt validity alone cannot make a padded query a supervised state.
        query_supported = step.query_valid & scores["evidence"]["usable"]
        targets["locator_weight"] = (targets["locator_weight"]
                                     * query_supported.to(targets["locator_weight"].dtype))
        if "effect_weight" in targets:
            targets["effect_weight"] = (targets["effect_weight"]
                * query_supported[:, None].to(targets["effect_weight"].dtype))
        losses, denominators = weak_locator_effect_loss(
            scores["located"]["logits"], scores["effect"]["logits"], targets,
            locator_valid=scores["state_valid"],
            effect_valid=scores["effect"]["valid"])
        locator_probability = scores["located"]["probabilities"].detach().float()
        # Calibration must use the same retained target support as the loss.
        locator_target = targets["locator_target"].masked_fill(~scores["state_valid"], 0)
        retained_mass = locator_target.sum(-1)
        locator_target = locator_target / retained_mass[:, None].clamp_min(1e-8)
        locator_prediction = locator_probability.argmax(-1)
        locator_truth = locator_target.argmax(-1)
        locator_known = ((targets["locator_weight"] > 0)
                         & scores["state_valid"].any(-1) & (retained_mass > 1e-8))
        valid_count = scores["state_valid"].sum(-1).clamp_min(1)
        entropy = -(locator_probability * locator_probability.clamp_min(1e-8).log()).sum(-1)
        entropy = entropy / valid_count.float().log().clamp_min(1.0)

        diagnostics = {
            "source": "learned_cross_realization_progress",
            "reference_progress_view": self.reference_progress_view,
            "reference_native_contract": "native_observation_before_history_decoration_v2",
            "locator_weight_sum": denominators["locator"],
            "effect_weight_sum": denominators["match"],
            "mean_locator_confidence": float(targets["locator_weight"].mean().detach()),
            "mean_state_support_weight": float(state_weight.detach().float().clamp(max=1).mean()),
            "mean_transition_support_weight": float(
                transition_weight.detach().float().clamp(max=1).mean()) if len(transition_weight) else 0.,
            "effect_target_mean": (None if "effect_target" not in targets else
                                   float(targets["effect_target"][reference_valid].mean().detach())),
            "reference_support": {
                "rows": len(reference_valid), "present": int(reference_valid.sum()),
                "missing": int((~reference_valid).sum()),
            },
            "target_stop_gradient": True,
            "uses_simulator_predicate": False,
            "locator_calibration": {
                "condition_compatible": (locator_prediction[locator_known]
                                          == locator_truth[locator_known]).cpu().tolist(),
                "max_probability": locator_probability[locator_known].max(-1).values.cpu().tolist(),
                "normalized_entropy": entropy[locator_known].cpu().tolist(),
                "weights": targets["locator_weight"][locator_known].detach().float().cpu().tolist(),
                "target_semantics": "argmax_of_detached_CRPA_soft_state_target",
            },
        }
        # Full source-indexed raw rows are needed for calibration, not for each
        # training update. Do not add B x J CPU transfers to the hot path.
        if not self.training:
            diagnostics["locator_calibration"].update(
                query_row_indices=locator_known.nonzero(as_tuple=True)[0].cpu().tolist(),
                soft_targets=locator_target[locator_known].detach().float().cpu().tolist())
        if "effect_target" in targets:
            y = targets["effect_target"]
            w = targets["effect_weight"]
            eligible = scores["effect"]["valid"] & (w > 0)
            # CRPA crossing is a soft probability. Runtime calibration receives
            # a binary weak decision only where it has distance from 0.5; the
            # continuous distance becomes sample weight rather than a hidden
            # threshold tuned on TEST success.
            weak_binary = y >= .5
            calibration_weight = w * (2 * (y - .5).abs())
            eligible &= calibration_weight > 0
            diagnostics["admitted_effect_predictions"] = {
                "targets": weak_binary[eligible].detach().long().cpu().tolist(),
                "probabilities": scores["effect"]["logits"][eligible].detach().float().sigmoid().cpu().tolist(),
                "weights": calibration_weight[eligible].detach().float().cpu().tolist(),
                "target_semantics": "detached_CRPA_crossing>=0.5_weighted_by_distance_from_ambiguity",
            }
            if not self.training:
                diagnostics["admitted_effect_predictions"].update(
                    query_transition_indices=eligible.nonzero(as_tuple=False).cpu().tolist(),
                    logits=scores["effect"]["logits"][eligible].detach().float().cpu().tolist(),
                    soft_targets=y[eligible].detach().float().cpu().tolist(),
                    loss_weights=w[eligible].detach().float().cpu().tolist())
        return losses, denominators, diagnostics

    def _validate_batch(self, batch):
        steps, uids = batch["steps"], tuple(batch["query_uids"])
        if len(steps) != self.unroll_steps or not all(isinstance(s, TrainingStep) for s in steps):
            raise ValueError("Require the configured number of contiguous TrainingStep objects")
        if not uids or any(not isinstance(uid, str) or not uid for uid in uids):
            raise ValueError("Each row requires an explicit query episode UID")
        if batch["prompt_uid"] in uids:
            raise ValueError("Cross-episode prompting cannot reuse the query UID")
        stride = batch["query_stride"]
        if not isinstance(stride, int) or stride < 1:
            raise ValueError("query_stride must be an explicit positive source-index stride")
        encoding = steps[0].context.encoding
        if encoding is None or "per_prompt" in encoding.diagnostics:
            raise ValueError("Initial joint interface requires one unpadded shared differentiable prompt")
        previous, ended = None, torch.zeros(len(uids), dtype=torch.bool, device=steps[0].query_valid.device)
        for step in steps:
            if step.context.encoding is not encoding or step.context.cache_key is not None:
                raise ValueError("All unroll steps must share the same fresh prompt encoding")
            if step.context.prior_belief is not None or step.context.effect_eligible is not None:
                raise ValueError("Training belief/attempt eligibility must come from the model runtime")
            for name in ("observation_index", "action_index", "observation_time", "query_valid",
                         "observation_quality", "history_sufficient"):
                if getattr(step, name).shape != (len(uids),):
                    raise ValueError(name + " must have one entry per query episode")
            if (step.query_valid.dtype != torch.bool or step.history_sufficient.dtype != torch.bool
                    or step.observation_index.dtype != torch.long or step.action_index.dtype != torch.long
                    or step.action.shape != (len(uids), self.action_horizon, self.action_dim)
                    or step.action_valid.shape != step.action.shape[:2] or step.action_valid.dtype != torch.bool):
                raise ValueError("Unroll validity/source indices/action chunk have invalid shapes or dtypes")
            valid = step.query_valid
            for checks in (step.condition_check_supports_rollback, step.recoverable):
                if checks is not None and (checks.dtype != torch.bool or checks.shape != valid.shape):
                    raise ValueError("Online rollback/recoverability checks must be bool [B]")
            if (ended & valid).any():
                raise ValueError("Unroll cannot resume across an end/reset padding boundary")
            if (not torch.isfinite(step.observation_time[valid]).all()
                    or not torch.isfinite(step.observation_quality[valid]).all()
                    or ((step.observation_quality[valid] < 0) | (step.observation_quality[valid] > 1)).any()):
                raise ValueError("Observation clock/quality must be finite and quality in [0,1]")
            if previous is not None:
                if ((step.observation_index[valid] != previous.observation_index[valid] + stride).any()
                        or (step.action_index[valid] != previous.action_index[valid] + stride).any()
                        or (step.observation_time[valid] <= previous.observation_time[valid]).any()):
                    raise ValueError("Unroll must contain consecutive source indices and increasing actual clocks")
            ended |= ~valid
            previous = step
        return steps, uids, encoding

    @staticmethod
    def append_runtime_history(runtime, context, *, observation_index,
                               observation_time, query_valid, env_ids=None, include_attempt_reference=True):
        """Retain a real predicted-attempt reference even outside recent 2s.

        Every stored token is an actually observed query anchor, with its real
        clock. An anchor already present in the supplied history is not copied.
        """
        batch, _, modalities, dim = context.history_tokens.shape
        env_ids = tuple(range(batch)) if env_ids is None else tuple(env_ids)
        if len(env_ids) != batch or len(set(env_ids)) != batch:
            raise ValueError("Runtime environment IDs must identify each batch row uniquely")
        references = context.history_tokens.new_zeros(batch, 1, modalities, dim)
        reference_mask = (torch.zeros_like(context.history_offsets, dtype=torch.bool)
                          if include_attempt_reference else context.reference_mask.clone())
        offsets = torch.zeros(batch, 1, dtype=torch.float64, device=context.history_offsets.device)
        valid = context.history_valid.new_zeros(batch, 1, modalities)
        pending = []
        for row in range(batch):
            if not bool(query_valid[row]):
                continue
            anchors = ((context.history_offsets[row] == 0)
                       & context.history_valid[row].any(-1)).nonzero().flatten()
            if not len(anchors):
                raise ValueError("Every valid query requires its real current history anchor")
            anchor, index = int(anchors[0]), int(observation_index[row])
            time = float(observation_time[row])
            binding = runtime.binding(env_ids[row])
            previous_index, previous_time = binding["last_observation_index"], binding["last_observation_time"]
            if previous_index is not None and (index <= previous_index or time <= previous_time):
                raise ValueError("Observation indices and actual times must strictly increase")
            pending.append((env_ids[row], index, time, anchor, row))
            reference = runtime.attempt_reference(env_ids[row]) if include_attempt_reference else None
            if reference is None:
                continue
            offset = torch.tensor(reference["observation_time"] - time,
                                  dtype=torch.float64, device=context.history_offsets.device)
            mask = reference["valid"]
            present = (torch.isclose(context.history_offsets[row].double(), offset.double(), atol=1e-7, rtol=0)
                       & (context.history_valid[row] == mask).all(-1)).nonzero().flatten()
            if len(present) > 1:
                raise ValueError("Attempt reference has ambiguous observed source slots")
            if len(present):
                reference_mask[row, int(present[0])] = True
                continue
            references[row, 0] = reference["tokens"]
            offsets[row, 0] = offset
            valid[row, 0] = mask
        for env_id, index, time, anchor, row in pending:
            runtime.append_observation(env_id, observation_index=index, observation_time=time,
                tokens=context.history_tokens[row, anchor], valid=context.history_valid[row, anchor])
        if not bool(valid.any()):
            return replace(context, reference_mask=reference_mask)
        return replace(context, history_tokens=torch.cat((context.history_tokens, references), 1),
                       history_offsets=torch.cat((context.history_offsets, offsets), 1),
                       history_valid=torch.cat((context.history_valid, valid), 1),
                       reference_mask=torch.cat((reference_mask, valid.any(-1)), 1))

    def _training_runtime(self, prompt_uid, model_version, encoding, batch_size):
        runtime = StructuredRuntime(self.runtime_config, training=True,
                                    stop_gradient_beta=self.obs_encoder.lookup.stop_gradient_beta)
        for row in range(batch_size):
            runtime.bind_prompt(row, prompt_uid, model_version,
                                state_valid=encoding.diagnostics['state_valid'][0],
                                transition_valid=encoding.diagnostics['transition_valid'][0])
        return runtime

    def _training_step_scores(self, runtime, step, context, *, sampled_reference=False):
        from .canonical_joint_batch import ScoredAttemptReference
        attempt_references = []
        for row in range(len(step.query_valid)):
            reference = runtime.attempt_reference(row) if bool(step.query_valid[row]) else None
            attempt_references.append(None if reference is None else ScoredAttemptReference(
                reference['observation_index'], reference['observation_time'],
                runtime.state(row).active_attempt_id))
        context = replace(context,
                          history_valid=context.history_valid & step.query_valid[:, None, None],
                          active_mask=context.active_mask & step.query_valid)
        context = self.append_runtime_history(
            runtime, context, observation_index=step.observation_index,
            observation_time=step.observation_time, query_valid=step.query_valid,
            include_attempt_reference=not sampled_reference)
        scores = self.obs_encoder.score_context(context)
        p, effect = scores['located']['probabilities'], scores['effect']
        allowed, decisions = [], []
        for row in range(len(step.query_valid)):
            if not bool(step.query_valid[row]):
                allowed.append(False); decisions.append(None)
                continue
            index = int(step.observation_index[row])
            window = runtime.new_effect_window(row, index)
            if window and not bool(effect['valid'][row, runtime.state(row).active_transition]):
                window = {}
            decision = runtime.step(row, RuntimeStep(
                index, p[row], effect['logits'][row], effect['valid'][row],
                float(step.observation_quality[row]),
                bool(step.history_sufficient[row] & scores['evidence']['usable'][row]),
                condition_check_supports_rollback=(False if step.condition_check_supports_rollback is None
                                                   else bool(step.condition_check_supports_rollback[row])),
                recoverable=True if step.recoverable is None else bool(step.recoverable[row]), **window))
            decisions.append(decision)
            allowed.append(decision.action_allowed)
        active = torch.tensor(allowed, dtype=torch.bool, device=p.device) & step.query_valid
        return context, scores, decisions, active, tuple(attempt_references)

    def _soft_training_condition(self, step, context, scores, normalized_obs, current_tokens):
        p = scores['located']['probabilities']
        stage_mass = p[:, :-1] * scores['transition_valid'].to(p.dtype)
        denominator = stage_mass.sum(-1, keepdim=True)
        soft_beta = stage_mass / torch.where(denominator > 0, denominator, torch.ones_like(denominator))
        return self.obs_encoder.condition_from_scores(
            normalized_obs, context, scores, belief=p, belief_mass=p.sum(-1),
            active_mask=step.query_valid, actor_beta=soft_beta, current_tokens=current_tokens)

    def map_training_supervision(self, batch, encoding, step, query_windows,
                                 comparison_references, attempt_references):
        """Loss-only mapping from this prompt forward and real observation clocks."""
        uids = tuple(batch['query_uids'])
        supervision = step.supervision
        if self.loss_supervision_provider is not None:
            from .canonical_joint_batch import SupervisionRequest
            if supervision is not None:
                raise ValueError("Choose one loss supervision source, never replace supplied labels")
            source = batch["adapter_diagnostics"]
            if source["role"] not in {"train", "val"}:
                raise ValueError("Dynamic loss labels cannot access TEST")
            request = SupervisionRequest(batch["prompt_uid"], uids, source["role"],
                source["time_contract_sha256"], tuple(step.observation_index.detach().cpu().tolist()),
                tuple(tuple(value) for value in query_windows.detach().cpu().tolist()),
                attempt_references=attempt_references,
                comparison_references=comparison_references)
            # The provider receives only actual source-time metadata. Logical
            # support planning can call it without any query neural forward;
            # the policy consumes its targets only after actor prediction.
            # No predicted stage, feature, logit or belief enters the provider.
            # Physical effect targets bind the independently sampled observed
            # comparison; runtime attempt IDs never choose training anchors.
            supervision = self.loss_supervision_provider(request)
            if supervision is not None:
                if not isinstance(supervision, (TrustedWindowSupervision, PredicateConditionEventSupervisionV2)):
                    raise TypeError("Dynamic provider must return typed supervision or None")
                if (supervision.provenance.time_audit_sha256 != source["time_contract_sha256"]
                        or supervision.provenance.split != {"train": "train", "val": "validation"}[source["role"]]):
                    raise ValueError("Dynamic labels belong to another source role/time contract")
        if supervision is not None:
            provenance = supervision.provenance
            if provenance.prompt_uid != batch["prompt_uid"] or provenance.query_uids != uids:
                raise ValueError("Supervision belongs to a different prompt/query batch")
        condition_events = isinstance(supervision, PredicateConditionEventSupervisionV2)
        if isinstance(supervision, InstantaneousConditionEventSupervision):
            mapper = map_instantaneous_events
        else:
            mapper = map_condition_events if condition_events else map_supervision
        mapped = mapper(encoding.diagnostics, supervision, batch_size=len(uids),
                        approved_sidecars=self.approved_sidecars,
                        observed_query_windows=query_windows,
                        supervision_mode=self.supervision_mode)
        return mapped, condition_events

    def compute_loss(self, batch):
        raw_steps = bool(batch['steps']) and isinstance(batch['steps'][0], dict)
        if raw_steps:
            batch = self.prepare_training_batch(batch, encoding=batch.get('training_prompt_encoding'))
        steps, uids, encoding = self._validate_batch(batch)
        pointwise = self.unroll_steps == 1 and self.obs_encoder.locator_source == 'native_current'
        runtime = (None if pointwise else self._training_runtime(
            batch['prompt_uid'], batch['model_version'], encoding, len(uids)))
        pair_keys = {'paired_prompt_uid', 'pair_supervision'}
        supplied = pair_keys.intersection(batch)
        if supplied and supplied != pair_keys:
            raise ValueError('Paired training requires both prompt identity and reviewed supervision')
        third_keys = {'third_prompt_uid', 'third_pair_supervision'}
        third_supplied = third_keys.intersection(batch)
        if third_supplied and third_supplied != third_keys:
            raise ValueError('CRPA triplet requires third prompt identity and reviewed pair supervision')
        if third_supplied and not supplied:
            raise ValueError('A third CRPA prompt requires the primary paired prompt')
        if supplied and not raw_steps and batch.get('paired_training_prompt_encoding') is None:
            raise ValueError('Preencoded paired steps require one explicit shared second prompt encoding')
        if third_supplied and not raw_steps and batch.get('third_training_prompt_encoding') is None:
            raise ValueError('Preencoded CRPA triplet requires one explicit shared third prompt encoding')
        paired_encoding, paired_runtime, third_encoding = None, None, None
        pair_weights = steps[0].action.new_zeros(len(steps), len(uids))
        if supplied:
            paired_encoding = batch.get('paired_training_prompt_encoding')
            if paired_encoding is None:
                paired_encoding = self.encode_training_prompt(batch['paired_prompt'])
            if paired_encoding is encoding or 'per_prompt' in paired_encoding.diagnostics:
                raise ValueError('Each paired prompt requires its own complete fresh encoding')
            pair_weights = reviewed_pair_weights(batch['pair_supervision'], batch,
                (encoding, paired_encoding), approved_pairs=self.approved_prompt_pairs,
                supervision_mode=self.supervision_mode, alternate_role='paired')
            if bool((pair_weights > 0).any()):
                paired_runtime = (True if pointwise else self._training_runtime(batch['paired_prompt_uid'],
                    batch['model_version'], paired_encoding, len(uids)))
        if third_supplied:
            third_encoding = batch.get('third_training_prompt_encoding')
            if third_encoding is None:
                third_encoding = self.encode_training_prompt(batch['third_prompt'])
            if (third_encoding is encoding or third_encoding is paired_encoding
                    or 'per_prompt' in third_encoding.diagnostics):
                raise ValueError('Third CRPA prompt requires its own fresh complete encoding')
            third_weights = reviewed_pair_weights(
                batch['third_pair_supervision'], batch, (encoding, third_encoding),
                approved_pairs=self.approved_prompt_pairs,
                supervision_mode=self.supervision_mode, alternate_role='third')
            if self.supervision_mode == 'weak_progress' and not bool((third_weights > 0).any()):
                raise ValueError('Third CRPA prompt has no reviewed support for this batch')

        zero = encoding.structure.memory.reshape(-1)[:0].sum()
        progress_pair = {
            'progress': zero,
            'requirement_consistency': zero,
            'boundary': zero,
        }
        progress_pair_report = {
            'progress': 0., 'requirement_consistency': 0., 'boundary': 0.,
            'status': 'not_used',
        }
        if self.supervision_mode == 'weak_progress':
            if paired_encoding is None:
                raise ValueError('Final W-CRPA requires a reviewed distinct successful prompt pair')
            if third_encoding is None:
                progress_pair, progress_pair_report = self._progress_pair_objective(
                    encoding, paired_encoding)
                progress_pair_report = {**progress_pair_report, 'status': 'active_pair'}
            else:
                progress_pair, progress_pair_report = self._progress_triplet_objective(
                    encoding, paired_encoding, third_encoding)
        losses, records = [], []
        for step_index, step in enumerate(steps):
            required = (self.obs_encoder.current_low_dim_keys if step.current_tokens is not None
                        else self.obs_encoder.current_keys)
            if (not set(required).issubset(step.obs)
                    or set(step.obs) - set(self.obs_encoder.current_keys) - self.obs_encoder.ignored_keys):
                raise ValueError('Only declared native observation inputs may enter training')
            clean_obs = {key:value.masked_fill((~step.query_valid).reshape(
                -1, *([1] * (value.ndim - 1))), 0) for key,value in step.obs.items()
                if key in self.obs_encoder.current_keys}
            normalized_obs = self.normalizer.normalize(clean_obs)
            current_tokens = (self.obs_encoder.encode_current_observation(normalized_obs)
                if step.current_tokens is None else step.current_tokens)
            comparison_context, comparison_references, effect_changed = training_reference_context(step, step.context)
            if pointwise:
                context = comparison_context
                scores = self.obs_encoder.score_context(context, current_tokens=current_tokens)
                decisions, runtime_active = [None] * len(uids), step.query_valid
                attempt_references = (None,) * len(uids)
            else:
                context, scores, decisions, runtime_active, attempt_references = self._training_step_scores(
                    runtime, step, comparison_context, sampled_reference=step.comparison_reference is not None)
            # One observed comparison context feeds locator, verifier and lookup.
            # An absent past reference cannot supervise a directed event.
            effect_context = context
            scores = {**scores, 'effect': {**scores['effect'],
                'valid': scores['effect']['valid'] & effect_changed[:, None]}}
            p, effect = scores["located"]["probabilities"], scores["effect"]
            # Offline learning uses the model's own soft stage distribution.
            # Deployment confidence decisions are still recorded, but cannot
            # cut off the prompt-to-action learning route. No label enters here.
            # Mask before normalization/vision: NaN padding can otherwise poison
            # shared weight gradients even when its final loss weight is zero.
            condition, metadata = self._soft_training_condition(
                step, context, scores, normalized_obs, current_tokens)
            paired_condition, paired_metadata, paired_decisions = None, None, None
            if paired_runtime is not None:
                # Same actual Hq, separate prediction-owned attempts/references.
                # Never reuse primary prior, stage IDs, effect scores or cache.
                paired_context = replace(comparison_context, encoding=paired_encoding)
                if pointwise:
                    paired_scores = self.obs_encoder.score_context(paired_context, current_tokens=current_tokens)
                    paired_scores = {**paired_scores, 'effect': {**paired_scores['effect'],
                        'valid': paired_scores['effect']['valid'] & effect_changed[:, None]}}
                    paired_decisions = [None] * len(uids)
                else:
                    paired_context, paired_scores, paired_decisions, _, _ = self._training_step_scores(
                        paired_runtime, step, paired_context, sampled_reference=step.comparison_reference is not None)
                paired_condition, paired_metadata = self._soft_training_condition(
                    step, paired_context, paired_scores, normalized_obs, current_tokens)
            # M11.1: a prediction that blocks ONLINE execution cannot erase a
            # valid OFFLINE demonstration target. Soft lookup is learning-only;
            # it does not change runtime decisions or online execution permission.
            mask = step.action_valid & step.query_valid[:, None]
            rows = mask.any(-1)
            count = int(mask.sum())
            invariance_denominator = 0.
            invariance = condition.flatten()[:0].sum()
            if bool(rows.any()):
                actions = self.normalizer["action"].normalize(step.action.masked_fill(~mask[..., None], 0))
                actions = actions.masked_fill(~mask[..., None], 0)
                repeats = self.train_diffusion_n_samples
                prediction, target, randomness = self.diffusion_prediction(
                    condition[rows].repeat_interleave(repeats, dim=0),
                    actions[rows].repeat_interleave(repeats, dim=0))
                action_loss = masked_diffusion_mse(prediction, target, mask[rows].repeat_interleave(repeats, dim=0))
                if paired_condition is not None:
                    # Compatibility is loss-only. Unsupported prompt lookup
                    # cannot become a spurious all-zero conditioning target.
                    eligible = metadata['valid_rows'] & paired_metadata['valid_rows']
                    weights = (pair_weights[step_index] * eligible)[rows].repeat_interleave(repeats)
                    supported = weights > 0
                    paired_mask = mask[rows].repeat_interleave(repeats, dim=0)
                    invariance_denominator = float((weights[:, None] * paired_mask).sum())
                    if bool(supported.any()):
                        shared = DiffusionRandomness(randomness.noise[supported],
                            randomness.perturbation[supported], randomness.timesteps[supported])
                        alternate, _, _ = self.diffusion_prediction(
                            paired_condition[rows].repeat_interleave(repeats, dim=0)[supported],
                            actions[rows].repeat_interleave(repeats, dim=0)[supported], randomness=shared)
                        error = (prediction[supported] - alternate).square().mean(-1)
                        weighted_mask = weights[supported, None] * paired_mask[supported]
                        invariance = (error * weighted_mask).sum() / invariance_denominator
            else:
                action_loss = condition.flatten()[:0].sum()
            observed_offsets = effect_context.history_offsets.masked_fill(~effect_context.history_valid.any(-1), torch.inf)
            start_offset = observed_offsets.min(-1).values
            start_offset = torch.where(torch.isfinite(start_offset), start_offset, torch.zeros_like(start_offset))
            query_windows = torch.stack((step.observation_time + start_offset, step.observation_time), -1)
            if self.supervision_mode == 'weak_progress':
                if step.supervision is not None:
                    raise ValueError('W-CRPA forbids fixed W/P supervision sidecars')
                weak_losses, weak_denominators, weak_diagnostics = self._weak_progress_auxiliary(
                    step, encoding, scores, current_tokens)
                auxiliary = {
                    'locator': weak_losses['locator'],
                    'match': weak_losses['match'],
                    # Boundary is a prompt-level cross-realization interval loss,
                    # accounted exactly once outside the per-query loop below.
                    'boundary': zero,
                    'selection': encoding.diagnostics['selection_loss'],
                }
                denominators = {
                    'locator': weak_denominators['locator'],
                    'match': weak_denominators['match'],
                    'boundary': 0.,
                    'invariance': invariance_denominator,
                }
                supervision_diagnostics = weak_diagnostics
            else:
                mapped, condition_events = self.map_training_supervision(
                    batch, encoding, step, query_windows, comparison_references, attempt_references)
                objective = condition_event_losses if condition_events else auxiliary_supervision_losses
                auxiliary = objective(scores["located"]["logits"], effect["logits"], encoding.diagnostics, mapped,
                    query_valid=step.query_valid & scores["evidence"]["usable"], effect_valid=effect["valid"])
                supervised_queries = step.query_valid & scores["evidence"]["usable"]
                denominators = {
                    "locator": float((mapped.locator_weights * supervised_queries).sum()),
                    "match": float((mapped.effect_weights * supervised_queries[:, None]
                                    * effect["valid"] * mapped.transition_valid).sum()),
                    "boundary": float(mapped.boundary_weights.sum()),
                    'invariance': invariance_denominator,
                }
                supervision_diagnostics = mapped.diagnostics
            losses.append({"action": action_loss, 'invariance': invariance, **auxiliary})
            records.append({"valid_action_steps": count, "declared_action_steps": int(mask.sum()),
                            'query_observation_indices': step.observation_index.detach().cpu().tolist(),
                            'query_observation_times': step.observation_time.detach().cpu().tolist(),
                            "action_steps_without_lookup": int((mask & ~metadata["valid_rows"][:, None]).sum()),
                            "runtime_blocked_rows": int((step.query_valid & ~runtime_active).sum()),
                            "lookup_unavailable_rows": int((step.query_valid & ~metadata["valid_rows"]).sum()),
                            "valid_query_rows": int(step.query_valid.sum()),
                            "runtime_status": [None if d is None else d.state.status for d in decisions],
                            'effect_reference_policy': 'sampled_observed_past_short_long',
                            'comparison_references': [None if r is None else vars(r)
                                                      for r in comparison_references],
                            'effect_changed_rows': int(effect_changed.sum()),
                            'paired_runtime_status': (None if paired_decisions is None else
                                [None if d is None else d.state.status for d in paired_decisions]),
                            "supervision_weight_sums": denominators,
                            "supervision": supervision_diagnostics})
        total_actions = sum(r["valid_action_steps"] for r in records)
        actions_without_lookup = sum(r["action_steps_without_lookup"] for r in records)
        components = {"selection": torch.stack([item["selection"] for item in losses]).mean()}
        for key in ("match", "boundary", "locator", 'invariance'):
            denominator = sum(r["supervision_weight_sums"][key] for r in records)
            components[key] = sum(item[key] * record["supervision_weight_sums"][key]
                                  for item, record in zip(losses, records)) / (denominator if denominator > 0 else 1)
        if self.supervision_mode == 'weak_progress':
            # The W boundary target is defined by cross-realization progress and
            # belongs to the prompt, not repeated once per query row.
            components['boundary'] = progress_pair['boundary']
            components['progress'] = progress_pair['progress']
            components['requirement_consistency'] = progress_pair['requirement_consistency']
        else:
            components['progress'] = zero
            components['requirement_consistency'] = zero
        components["action"] = sum(item["action"] * record["valid_action_steps"]
                                   for item, record in zip(losses, records)) / max(total_actions, 1)
        total = components["action"] + sum(getattr(self.loss_weights, k) * v
                                           for k, v in components.items() if k != "action")
        final_denominators = {
            key: sum(record['supervision_weight_sums'][key] for record in records)
            for key in ('match', 'boundary', 'locator', 'invariance')}
        if self.supervision_mode == 'weak_progress':
            final_denominators['boundary'] = progress_pair_report['boundary']
            final_denominators['progress'] = progress_pair_report['progress']
            final_denominators['requirement_consistency'] = progress_pair_report['requirement_consistency']
        else:
            final_denominators.update(progress=0., requirement_consistency=0.)
        final_denominators.update(action=float(total_actions), selection=1.)

        self._training_report = {"supervision_mode": self.supervision_mode,
                                 "effect_reference_progress_view": self.reference_progress_view,
                                 "effect_verifier_interface_normalization":
                                     self.obs_encoder.verifier.interface_normalization,
                                 "effect_reference_legacy_diagnostic": self.allow_legacy_reference_diagnostic,
                                 "prompt_uid": batch["prompt_uid"],
                                 "query_uids": list(uids),
                                 "model_version": batch["model_version"],
                                 "actor_conditioning": "predicted_soft_stage_training",
                                 'training_organization': ('single_query_sparse_causal' if pointwise else 'sequence_diagnostic'),
                                 "inference_conditioning": "soft_progress_guidance_with_calibrated_discrete_commit",
                                 "losses": {k: float(v.detach()) for k, v in components.items()},
                                 "denominators": final_denominators,
                                 "progress_alignment": progress_pair_report,
                                 "steps": records, "valid_action_steps": total_actions,
                                 "action_steps_without_lookup": actions_without_lookup,
                                 "action_fraction_without_lookup": (actions_without_lookup / total_actions
                                                                    if total_actions else None),
                                 "action_loss_skipped": total_actions == 0,
                                 "invariance_status": ('no_reviewed_pair_supplied' if not supplied else
                                     'reviewed_pair_active' if sum(r['supervision_weight_sums']['invariance'] for r in records) > 0
                                     else 'reviewed_pair_without_supported_query'),
                                 'paired_prompt_uid': batch.get('paired_prompt_uid'),
                                 'third_prompt_uid': batch.get('third_prompt_uid')}
        if self._objective_receiver is not None:
            weights = {'action': 1., **vars(self.loss_weights)}
            self._objective_receiver(JointObjective(components, final_denominators, weights))
        return total

    def get_training_report(self):
        return self._training_report
