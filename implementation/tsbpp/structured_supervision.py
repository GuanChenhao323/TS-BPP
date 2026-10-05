"""Loss-only mapping from explicitly sourced windows to predicted nodes.

No stage ID indexes a prediction. Matching uses detached prompt-source seconds,
permits drops on both sides, and rejects nonunique optimal pairs. Temporal
overlap changes supervision weight, never manufactures an effect/completion
target. W and separately approved P diagnostics have distinct provenance types
and explicit training modes. A caller-owned approval registry is required.
The caller must verify sidecar/source hashes before constructing these tensors.
Effect labels additionally require both directed endpoint conditions to match
the prediction-owned states. Reference condition indices are loss-only metadata.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import re
from typing import Mapping

import torch
from torch import Tensor

from .losses import soft_locator_loss, weighted_bce
from .state_evidence_windows import TIME_TOLERANCE_SECONDS


@dataclass(frozen=True)
class WindowSupervisionProvenance:
    prompt_uid: str
    query_uids: tuple[str, ...]
    prompt_source_sha256: str
    query_source_sha256: tuple[str, ...]
    sidecar_sha256: str
    time_audit_sha256: str
    approval_id: str
    split: str
    time_convention: str
    label_source: str


@dataclass(frozen=True)
class WeakObservationProvenance(WindowSupervisionProvenance):
    label_source: str = "weak_obs"


@dataclass(frozen=True)
class PrivilegedObservationProvenance(WindowSupervisionProvenance):
    """Separate P diagnostic labels; no oracle inputs or main W substitution."""
    physical_reference_sha256: str = field(kw_only=True)
    annotation_protocol_sha256: str = field(kw_only=True)
    diagnostic_id: str = field(kw_only=True)
    label_source: str = "privileged_offline"


SUPERVISION_MODES = ("weak_obs", "weak_progress", "privileged_diagnostic")


@dataclass(frozen=True)
class TrustedWindowSupervision:
    provenance: WeakObservationProvenance | PrivilegedObservationProvenance
    query_windows: Tensor             # [B,2], exact observed query-source evidence windows
    prompt_state_windows: Tensor       # [K,2], prompt-source seconds
    state_confidence: Tensor           # [K], 0 means unknown
    prompt_transition_windows: Tensor  # [L,2], prompt-source seconds
    transition_confidence: Tensor      # [L], 0 means unknown
    locator_targets: Tensor           # [B,K], soft distributions where weight>0
    locator_weights: Tensor           # [B]
    effect_targets: Tensor            # [B,L], independently reviewed 0/1/soft
    effect_weights: Tensor            # [B,L], 0 means unknown
    boundary_windows: Tensor          # [Q,2], ONLY annotated prompt-time regions
    boundary_targets: Tensor          # [Q], explicit 0/1/soft, no background fill
    boundary_weights: Tensor          # [Q], includes any externally fixed class weights
    transition_state_pairs: Tensor = field(kw_only=True)  # [L,2] int64 before/after reference conditions; -1 unknown


@dataclass(frozen=True)
class WindowAssignment:
    predicted_to_reference: Tensor     # [N], -1 for unknown/unmatched
    overlap: Tensor                    # [N], zero where unmatched
    diagnostics: dict


@dataclass(frozen=True)
class MappedSupervision:
    locator_targets: Tensor            # [B,J+1]
    locator_weights: Tensor            # [B]
    effect_targets: Tensor             # [B,J]
    effect_weights: Tensor             # [B,J]
    boundary_targets: Tensor           # [T]
    boundary_weights: Tensor           # [T]
    state_valid: Tensor                # [B,J+1], prediction-owned
    transition_valid: Tensor           # [B,J], prediction-owned
    diagnostics: dict


def _windows(value, name, *, ordered=True):
    if not isinstance(value, Tensor) or value.ndim != 2 or value.shape[1] != 2 or not value.is_floating_point():
        raise ValueError(name + " must be floating [N,2] source-time windows")
    clean = value.detach().double().cpu()
    if not torch.isfinite(clean).all() or (clean[:, 1] < clean[:, 0]).any():
        raise ValueError(name + " must contain finite, non-reversed source-time windows")
    centers = clean.mean(-1)
    if ordered and (centers[1:] < centers[:-1]).any():
        raise ValueError(name + " must be chronologically ordered; never sort labels silently")
    return clean


def _mask(value, length, name):
    if not isinstance(value, Tensor) or value.dtype != torch.bool or value.shape != (length,):
        raise ValueError(name + " must be bool [N]")
    return value.detach().cpu()


def _best_path(scores, eligible, forbidden=None):
    rows, columns = scores.shape
    values = [[0.0] * (columns + 1) for _ in range(rows + 1)]
    moves = [[0] * (columns + 1) for _ in range(rows + 1)]
    for i in range(1, rows + 1):
        for j in range(1, columns + 1):
            best, move = values[i - 1][j], 1
            if values[i][j - 1] > best:
                best, move = values[i][j - 1], 2
            if eligible[i - 1, j - 1] and forbidden != (i - 1, j - 1):
                matched = values[i - 1][j - 1] + float(scores[i - 1, j - 1])
                if matched > best:
                    best, move = matched, 3
            values[i][j], moves[i][j] = best, move
    pairs, i, j = [], rows, columns
    while i and j:
        if moves[i][j] == 3:
            pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif moves[i][j] == 1:
            i -= 1
        else:
            j -= 1
    return values[-1][-1], list(reversed(pairs))


def monotonic_window_match(predicted_windows, reference_windows, predicted_valid, reference_valid,
                           *, min_overlap=0.1, tie_tolerance=1e-9, pair_allowed=None):
    """Maximum-total-IoU monotone one-to-one assignment, allowing both-side drops.

    A zero-duration point scores 1 only when contained in the other window.
    Removing each selected edge tests whether an equally good assignment exists;
    such edges are unknown rather than resolved by arbitrary index tie-breaking.
    The threshold is an explicit engineering parameter, not quality validation.
    Optional bool [N,K] pair_allowed removes unsupported edges BEFORE assignment.
    """
    if not math.isfinite(min_overlap) or not 0 < min_overlap <= 1 or not math.isfinite(tie_tolerance) or tie_tolerance < 0:
        raise ValueError("Require min_overlap in (0,1] and nonnegative finite tie tolerance")
    predicted = _windows(predicted_windows, "predicted_windows")
    reference = _windows(reference_windows, "reference_windows")
    pv = _mask(predicted_valid, len(predicted), "predicted_valid")
    rv = _mask(reference_valid, len(reference), "reference_valid")
    scores = torch.zeros((len(predicted), len(reference)), dtype=torch.float64)
    for i, (a, b) in enumerate(predicted.tolist()):
        for j, (c, d) in enumerate(reference.tolist()):
            if a == b or c == d:
                scores[i, j] = float(max(a, c) <= min(b, d))
            else:
                scores[i, j] = max(0., min(b, d) - max(a, c)) / (max(b, d) - min(a, c))
    eligible = (scores >= min_overlap) & pv[:, None] & rv[None, :]
    rejected_pairs = 0
    if pair_allowed is not None:
        if (not isinstance(pair_allowed, Tensor) or pair_allowed.dtype != torch.bool
                or pair_allowed.shape != scores.shape):
            raise ValueError("pair_allowed must be bool [N,K] matching prediction/reference windows")
        allowed = pair_allowed.detach().cpu()
        rejected_pairs = int((eligible & ~allowed).sum())
        eligible &= allowed
    optimum, selected = _best_path(scores, eligible)
    accepted, ambiguous = [], []
    for pair in selected:
        alternative, _ = _best_path(scores, eligible, forbidden=pair)
        (ambiguous if optimum - alternative <= tie_tolerance else accepted).append(pair)
    indices = torch.full((len(predicted),), -1, dtype=torch.long, device=predicted_windows.device)
    overlap = torch.zeros(len(predicted), dtype=torch.float32, device=predicted_windows.device)
    for i, j in accepted:
        indices[i], overlap[i] = j, scores[i, j]
    n_pred, n_ref = int(pv.sum()), int(rv.sum())
    diagnostics = {"matched_pairs": accepted, "ambiguous_selected_pairs": ambiguous,
                   "predicted_count": len(predicted), "reference_count": len(reference),
                   "valid_predicted_count": n_pred, "valid_reference_count": n_ref,
                   "matched_count": len(accepted), "min_overlap": min_overlap,
                   "pair_constraint_applied": pair_allowed is not None,
                   "pair_constraint_rejected_eligible_pairs": rejected_pairs,
                   "reference_unmatched_rate": 1 - len(accepted) / n_ref if n_ref else None,
                   "predicted_unmatched_rate": 1 - len(accepted) / n_pred if n_pred else None,
                   "score_semantics": "temporal overlap only, never a physical completion label"}
    return WindowAssignment(indices.detach(), overlap.detach(), diagnostics)


def _provenance(value, batch, approved_sidecars, supervision_mode):
    if supervision_mode == "weak_obs":
        if not isinstance(value, WeakObservationProvenance) or value.label_source != "weak_obs":
            raise ValueError("W supervision accepts only reviewed weak_obs provenance, never privileged/human-eval labels")
        extra_hashes = ()
    elif supervision_mode == "privileged_diagnostic":
        if not isinstance(value, PrivilegedObservationProvenance) or value.label_source != "privileged_offline":
            raise ValueError("P diagnostic supervision requires explicit privileged provenance, never W/human-eval labels")
        if not isinstance(value.diagnostic_id, str) or not value.diagnostic_id.strip():
            raise ValueError("P labels require a separately named diagnostic run")
        extra_hashes = (value.physical_reference_sha256, value.annotation_protocol_sha256)
    else:
        raise ValueError("Unknown supervision mode")
    if value.split not in {"train", "validation"}:
        raise ValueError("TEST or unknown-role supervision is forbidden")
    if value.time_convention not in {"obs_before_action", "obs_after_action", "verified_custom"}:
        raise ValueError("Require an explicitly audited source-time convention")
    if (not value.prompt_uid or len(value.query_uids) != batch or any(not uid for uid in value.query_uids)
            or len(value.query_source_sha256) != batch):
        raise ValueError("Require explicit prompt/query source identities aligned with B")
    hashes = (value.prompt_source_sha256, value.sidecar_sha256, value.time_audit_sha256,
              *value.query_source_sha256, *extra_hashes)
    if any(not isinstance(h, str) or not re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes):
        raise ValueError("Require complete SHA256 source, sidecar and time-audit receipts")
    if not value.approval_id or approved_sidecars.get(value.sidecar_sha256) != value.approval_id:
        raise ValueError("Sidecar lacks a matching caller-supplied user-review approval receipt")


def _weighted_targets(targets, weights, shape, name, device):
    if not isinstance(targets, Tensor) or not isinstance(weights, Tensor) or targets.shape != shape or weights.shape != shape:
        raise ValueError(name + " targets/weights have incompatible dimensions")
    values, weight = targets.detach().to(device=device, dtype=torch.float32), weights.detach().to(device=device, dtype=torch.float32)
    if not torch.isfinite(weight).all() or (weight < 0).any():
        raise ValueError(name + " weights must be finite and nonnegative")
    active = weight > 0
    if not torch.isfinite(values[active]).all() or ((values[active] < 0) | (values[active] > 1)).any():
        raise ValueError(name + " active targets must be finite in [0,1]")
    return values.masked_fill(~active, 0), weight


def _confidence(value, length, name, device):
    if not isinstance(value, Tensor) or value.shape != (length,):
        raise ValueError(name + " must align with its source windows")
    result = value.detach().to(device=device, dtype=torch.float32)
    if not torch.isfinite(result).all() or ((result < 0) | (result > 1)).any():
        raise ValueError(name + " must be finite confidence in [0,1]")
    return result


def _predicted_windows(diagnostics):
    boundaries = diagnostics["boundary_times"].detach()
    times = diagnostics["action_times"].detach()
    if (boundaries.ndim != 1 or not boundaries.is_floating_point() or len(boundaries) < 2 or not torch.isfinite(boundaries).all()
            or (boundaries[1:] <= boundaries[:-1]).any() or times.ndim != 1
            or not times.is_floating_point()
            or not torch.isfinite(times).all() or (times[1:] <= times[:-1]).any()):
        raise ValueError("Require a single unpadded prompt's finite strictly increasing source times")
    logits = diagnostics["boundary_logits"]
    if logits.shape != times.shape or logits.device != boundaries.device:
        raise ValueError("Boundary logits must align with the real action-time axis")
    sv, tv = diagnostics["state_valid"], diagnostics["transition_valid"]
    if sv.shape != (1, len(boundaries)) or tv.shape != (1, len(boundaries) - 1) or sv.dtype != torch.bool or tv.dtype != torch.bool:
        raise ValueError("Prediction-owned valid masks must match J+1 states and J transitions")
    mode = diagnostics.get("state_window_mode", "fixed")
    if mode == "nearest_observed":
        states = diagnostics.get("state_selected_time_bounds")
        if (not isinstance(states, Tensor) or states.shape != (len(boundaries), 2)
                or states.device != boundaries.device):
            raise ValueError("Nearest observed supervision requires actual selected state-time bounds")
        _windows(states, "selected_state_time_bounds")
        if (states < boundaries[0] - 1e-9).any() or (states > boundaries[-1] + 1e-9).any():
            raise ValueError("Selected state evidence lies outside the observed prompt")
        states = states.detach().clone()
    elif mode == "fixed":
        pre, post = diagnostics["state_window_seconds"]
        if not all(math.isfinite(x) and x >= 0 for x in (pre, post)):
            raise ValueError("Predicted state-window widths must be explicit finite seconds")
        states = torch.stack(((boundaries - pre).clamp_min(boundaries[0]),
                              (boundaries + post).clamp_max(boundaries[-1])), -1)
    else:
        raise ValueError("Unknown state window mode in supervision")
    if diagnostics["terminal_observation_present"] and mode == "fixed":
        states[-1] = boundaries[-1]  # Fixed mode retains its explicit endpoint-only readout.
    elif not diagnostics["terminal_observation_present"] and bool(sv[0, -1]):
        raise ValueError("A valid terminal state requires independent real terminal evidence")
    transitions = torch.stack((boundaries[:-1], boundaries[1:]), -1)
    return states.detach(), transitions.detach(), sv.detach(), tv.detach(), times


def _selected_state_pairs(diagnostics, reference_windows):
    """Require a real gate-positive observation inside each candidate W window.

    The selected-time hull is useful for overlap scoring but does not make its
    unsampled interior observable. This is a loss-only necessary support check,
    not a claim that the retained observation proves the labelled state.
    """
    masks = diagnostics.get("state_source_masks")
    times = diagnostics.get("token_source_times")
    gate = diagnostics.get("gate")
    states = diagnostics["state_valid"][0]
    if (not isinstance(times, Tensor) or times.ndim != 1 or not times.is_floating_point()
            or not isinstance(gate, Tensor) or gate.shape != times.shape or not gate.is_floating_point()
            or not isinstance(masks, Tensor) or masks.dtype != torch.bool
            or masks.shape != (len(states), len(times))):
        raise ValueError("Nearest W mapping requires exact selected observation masks, token times and gates")
    times, gate, masks = times.detach().double().cpu(), gate.detach().cpu(), masks.detach().cpu()
    if (not torch.isfinite(times).all() or not torch.isfinite(gate).all()
            or ((gate < 0) | (gate > 1)).any()):
        raise ValueError("Selected observation times/gates must be finite and gates in [0,1]")
    selected = masks & (gate > 0).unsqueeze(0)
    if not torch.equal(selected.any(-1), states.detach().cpu()):
        raise ValueError("Selected observation support disagrees with prediction-owned state validity")
    allowed = torch.zeros((len(states), len(reference_windows)), dtype=torch.bool)
    for index, (start, end) in enumerate(reference_windows):
        inside = (times >= start - TIME_TOLERANCE_SECONDS) & (times <= end + TIME_TOLERANCE_SECONDS)
        allowed[:, index] = selected[:, inside].any(-1)
    return allowed


def _directed_transition_pairs(state_assignment, reference_pairs, state_count, transition_count):
    """Require independently annotated before/after conditions, not IoU alone.

    Each prediction transition connects its own adjacent state readouts. Both
    readouts must have unambiguous correspondence to the declared conditions.
    Unknown endpoint indices remain unsupported. This never changes segmentation
    or exposes reference condition indices to the model forward.
    """
    if (not isinstance(reference_pairs, Tensor) or reference_pairs.dtype != torch.long
            or reference_pairs.shape != (transition_count, 2)):
        raise ValueError("transition_state_pairs must be int64 [L,2]")
    pairs = reference_pairs.detach().cpu()
    if ((pairs < -1) | (pairs >= state_count)).any():
        raise ValueError("Transition endpoint condition indices escape the reference states")
    complete = (pairs >= 0).all(-1)
    if (pairs[complete, 1] <= pairs[complete, 0]).any():
        raise ValueError("Known transition conditions must be directed before then after")
    assignment = state_assignment.predicted_to_reference.detach().cpu()
    before, after = assignment[:-1, None], assignment[1:, None]
    return ((before >= 0) & (after >= 0) & complete[None, :]
            & (before == pairs[None, :, 0]) & (after == pairs[None, :, 1]))


def map_supervision(diagnostics, sidecar, *, batch_size, approved_sidecars: Mapping[str, str],
                    observed_query_windows=None, min_overlap=0.1, supervision_mode="weak_obs"):
    """Map one prompt's reviewed labels onto its predicted, variable-size chain.

    Any positive locator mass on an unmatched reference masks the ENTIRE query
    target; partial mass is not renormalized into invented certainty. No supplied
    sidecar yields explicit unknown masks, not negative labels.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Require a positive explicit query batch_size")
    if supervision_mode not in SUPERVISION_MODES:
        raise ValueError("Require an explicit W or separate P diagnostic supervision mode")
    states, transitions, state_valid, transition_valid, times = _predicted_windows(diagnostics)
    device, count = states.device, len(states)
    loc = torch.zeros((batch_size, count), device=device)
    lw = torch.zeros(batch_size, device=device)
    effect = torch.zeros((batch_size, count - 1), device=device)
    ew = torch.zeros_like(effect)
    boundary = torch.zeros(len(times), device=device)
    bw = torch.zeros_like(boundary)
    valid_s = state_valid.expand(batch_size, -1).clone()
    valid_t = transition_valid.expand(batch_size, -1).clone()
    report = {"label_status": "unknown_no_sidecar", "supervision_mode": supervision_mode,
              "forward_structure_modified": False,
              "prediction_state_windows": states.detach().cpu().tolist(),
              "prediction_transition_windows": transitions.detach().cpu().tolist(),
              "states": None, "transitions": None,
              "locator_source_active_rows": 0, "locator_mapped_active_rows": 0,
              "locator_unmatched_mass": [], "effect_source_active_pairs": 0,
              "effect_mapped_active_pairs": 0, "boundary_conflicting_time_count": 0,
              "boundary_supervised_time_count": 0}
    if sidecar is not None:
        if not isinstance(sidecar, TrustedWindowSupervision):
            raise TypeError("Use the explicit TrustedWindowSupervision contract")
        _provenance(sidecar.provenance, batch_size, approved_sidecars, supervision_mode)
        for value, name in ((sidecar.query_windows, "sidecar.query_windows"),
                            (observed_query_windows, "observed_query_windows")):
            if not isinstance(value, Tensor) or value.shape != (batch_size, 2) or not value.is_floating_point():
                raise ValueError(name + " must identify exact observed query-source windows [B,2]")
        if (sidecar.locator_weights.shape != (batch_size,) or sidecar.effect_weights.ndim != 2
                or sidecar.effect_weights.shape[0] != batch_size):
            raise ValueError("Query supervision weights must align with B")
        query_supervised = ((sidecar.locator_weights > 0).detach().cpu()
                            | (sidecar.effect_weights > 0).any(-1).detach().cpu())
        # Unlabelled/padded rows may have unknown NaN clocks. Do not manufacture
        # a finite clock for them, or require it to train another valid row.
        annotated_query = sidecar.query_windows.detach().double().cpu()
        observed_query = observed_query_windows.detach().double().cpu()
        _windows(annotated_query[query_supervised], "sidecar.query_windows", ordered=False)
        _windows(observed_query[query_supervised], "observed_query_windows", ordered=False)
        if not torch.allclose(annotated_query[query_supervised], observed_query[query_supervised], atol=1e-7, rtol=0):
            raise ValueError("Sidecar labels must bind to the exact observed query-source windows")
        source_s = _windows(sidecar.prompt_state_windows, "prompt_state_windows")
        source_t = _windows(sidecar.prompt_transition_windows, "prompt_transition_windows")
        sc = _confidence(sidecar.state_confidence, len(source_s), "state_confidence", device)
        tc = _confidence(sidecar.transition_confidence, len(source_t), "transition_confidence", device)
        state_pairs = (_selected_state_pairs(diagnostics, source_s)
                       if diagnostics.get("state_window_mode", "fixed") == "nearest_observed" else None)
        sm = monotonic_window_match(states, sidecar.prompt_state_windows, state_valid[0], sc > 0,
                                    min_overlap=min_overlap, pair_allowed=state_pairs)
        effect_pairs = _directed_transition_pairs(sm, sidecar.transition_state_pairs,
                                                 len(source_s), len(source_t))
        tm = monotonic_window_match(transitions, sidecar.prompt_transition_windows, transition_valid[0], tc > 0,
                                    min_overlap=min_overlap, pair_allowed=effect_pairs)
        if sidecar.locator_weights.shape != (batch_size,) or sidecar.locator_targets.shape != (batch_size, len(source_s)):
            raise ValueError("Locator labels must be [B,K] and weights [B]")
        source_lw = sidecar.locator_weights.detach().to(device=device, dtype=torch.float32)
        source_loc = sidecar.locator_targets.detach().to(device=device, dtype=torch.float32)
        if not torch.isfinite(source_lw).all() or (source_lw < 0).any():
            raise ValueError("Locator weights must be finite and nonnegative")
        active = source_lw > 0
        if (not torch.isfinite(source_loc[active]).all() or (source_loc[active] < 0).any()
                or not torch.allclose(source_loc[active].sum(-1), torch.ones_like(source_lw[active]), atol=1e-5, rtol=0)):
            raise ValueError("Active source locator targets must be normalized nonnegative distributions")
        source_loc = source_loc.masked_fill(~active[:, None], 0)
        reliability = torch.zeros_like(lw)
        for pred, ref in sm.diagnostics["matched_pairs"]:
            loc[:, pred] = source_loc[:, ref]
            reliability += source_loc[:, ref] * sc[ref] * sm.overlap[pred]
        mass = loc.sum(-1)
        complete = torch.isclose(mass, torch.ones_like(mass), atol=1e-5, rtol=0)
        lw = source_lw * reliability * complete
        loc.masked_fill_(~complete[:, None], 0)
        source_effect, source_ew = _weighted_targets(sidecar.effect_targets, sidecar.effect_weights,
                                                    (batch_size, len(source_t)), "Effect", device)
        for pred, ref in tm.diagnostics["matched_pairs"]:
            effect[:, pred] = source_effect[:, ref]
            before, after = sidecar.transition_state_pairs[ref].detach().cpu().tolist()
            condition_confidence = torch.minimum(sc[before], sc[after])
            ew[:, pred] = source_ew[:, ref] * tc[ref] * condition_confidence * tm.overlap[pred]
        regions = _windows(sidecar.boundary_windows, "boundary_windows", ordered=False).to(device)
        source_boundary, source_bw = _weighted_targets(sidecar.boundary_targets, sidecar.boundary_weights,
                                                       (len(regions),), "Boundary", device)
        conflicts = 0
        for i, time in enumerate(times.detach().to(device)):
            covered = (regions[:, 0] <= time) & (time <= regions[:, 1]) & (source_bw > 0)
            targets = source_boundary[covered]
            if len(targets):
                if bool((targets.max() - targets.min()) > 1e-6):
                    conflicts += 1  # Conflicting annotation is unknown, not an averaged label.
                else:
                    boundary[i], bw[i] = targets[0], source_bw[covered].max()
        report.update(label_status="reviewed_" + supervision_mode, provenance=asdict(sidecar.provenance),
                      query_windows=[window.tolist() if supervised else None
                                     for window, supervised in zip(observed_query, query_supervised)],
                      coverage_stage="after_prompt_mapping_before_runtime_history_mask",
                      states=sm.diagnostics, transitions=tm.diagnostics,
                      effect_correspondence="both_directed_endpoint_conditions_required",
                      locator_source_active_rows=int(active.sum()), locator_mapped_active_rows=int((lw > 0).sum()),
                      locator_unmatched_mass=(1 - mass[active]).clamp_min(0).detach().cpu().tolist(),
                      effect_source_active_pairs=int((source_ew > 0).sum()), effect_mapped_active_pairs=int((ew > 0).sum()),
                      boundary_conflicting_time_count=conflicts, boundary_supervised_time_count=int((bw > 0).sum()))
    return MappedSupervision(loc.detach(), lw.detach(), effect.detach(), ew.detach(), boundary.detach(), bw.detach(),
                             valid_s, valid_t, report)


def auxiliary_supervision_losses(locator_logits, effect_logits, diagnostics, mapped, *, query_valid, effect_valid):
    """Return raw normalized losses; the policy owns explicit lambda weights.

    Runtime history/head validity intersects prediction-owned validity. It is
    never ground truth. The return keys are boundary, locator, match, selection.
    """
    if (locator_logits.shape != mapped.locator_targets.shape or effect_logits.shape != mapped.effect_targets.shape
            or query_valid.shape != locator_logits.shape[:1] or query_valid.dtype != torch.bool
            or effect_valid.shape != effect_logits.shape or effect_valid.dtype != torch.bool):
        raise ValueError("Auxiliary logits and runtime validity must match mapped prediction dimensions")
    states, transitions, sv, tv, _ = _predicted_windows(diagnostics)
    if (not torch.equal(mapped.state_valid, sv.expand_as(mapped.state_valid))
            or not torch.equal(mapped.transition_valid, tv.expand_as(mapped.transition_valid))):
        raise ValueError("Mapped labels belong to different prediction-owned validity masks")
    if (mapped.diagnostics["prediction_state_windows"] != states.detach().cpu().tolist()
            or mapped.diagnostics["prediction_transition_windows"] != transitions.detach().cpu().tolist()):
        raise ValueError("Mapped labels belong to different predicted time windows")
    selection = diagnostics["selection_loss"]
    if selection.ndim != 0 or not torch.isfinite(selection):
        raise ValueError("Require the existing scalar finite structure selection loss")
    return {"boundary": weighted_bce(diagnostics["boundary_logits"], mapped.boundary_targets, mapped.boundary_weights),
            "locator": soft_locator_loss(locator_logits, mapped.locator_targets,
                                           mapped.locator_weights * query_valid, mapped.state_valid),
            "match": weighted_bce(effect_logits, mapped.effect_targets,
                                   mapped.effect_weights * query_valid[:, None] * effect_valid * mapped.transition_valid),
            "selection": selection}
