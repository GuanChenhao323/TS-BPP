"""Offline observation-window correspondence candidates, never effect labels.

Independent NumPy implementation of one-to-one monotone matching with drops on
both sides. This is NOT the one-to-many Drop-DTW algorithm or its soft loss.
No BPP, tokenizer, simulator, file I/O, network, torch, or learned scores enter
this module. See research/weak_alignment_core_20261001.md for provenance/limits.
"""

from dataclasses import asdict, dataclass
import hashlib
from itertools import combinations
from numbers import Integral
from typing import Mapping, Optional

import numpy as np


ALGORITHM = "tsbpp-window-monotone-drop-1"


@dataclass(frozen=True)
class WindowSequence:
    """Ordered candidate intervals on ONE source episode's observation axis.

    features[channel]: NumPy [N,3,D], in BEFORE/CHANGE/AFTER order. Channels name
    cameras or measured proprioception (vision/name, proprio/name); callers must
    use a fixed observation encoder and deterministic preprocessing, not learned
    TS-BPP g/action tokens or positional embeddings. Standardization provenance
    belongs in feature_source_id. Each camera is compared only to the same key.

    obs_intervals are inclusive source-index ranges, NOT predicted precise event
    times. No timestamps are invented. time_convention/time_source_id refer to
    the audited indexing contract. Different realization_uid strings do not
    prove independence: group filtering also needs source_group_id (audited
    origin group or trajectory fingerprint) and independence_evidence_id. Views,
    crops, or relabeled copies of the same collection must share that group.
    task_group must include prescribed process compatibility, not just endpoint.
    success_evidence is optional externally reviewed observation/collection
    provenance, never source done/reward=1 or a match score. None stays unknown.
    visibility=0 is ineligible (unknown or no visible evidence), regardless of
    min_visibility. Positive values still need upstream provenance; this scalar
    interface cannot itself prove that visibility was actually reviewed.
    """

    source_uid: str
    realization_uid: str
    source_hash: str
    split: str
    task_group: str
    feature_source_id: str
    time_convention: str
    time_source_id: str
    raw_length: int
    obs_intervals: np.ndarray
    features: Mapping[str, np.ndarray]
    visibility: np.ndarray
    success_evidence: Optional[str] = None
    source_group_id: Optional[str] = None
    independence_evidence_id: Optional[str] = None

    def __post_init__(self):
        for name in ("source_uid", "realization_uid", "source_hash", "task_group",
                     "feature_source_id", "time_source_id"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must identify actual source provenance")
        if self.split not in ("train", "validation"):
            raise ValueError("Only train or validation inputs are allowed; test is forbidden")
        if self.time_convention not in ("obs_after_action", "obs_before_action", "verified_custom"):
            raise ValueError("An explicit audited time convention is required")
        if isinstance(self.raw_length, bool) or not isinstance(self.raw_length, Integral) or self.raw_length < 1:
            raise ValueError("raw_length must be a positive integer")
        intervals = self.obs_intervals
        if (not isinstance(intervals, np.ndarray) or intervals.ndim != 2 or intervals.shape[1] != 2
                or not np.issubdtype(intervals.dtype, np.integer)):
            raise ValueError("obs_intervals must be an integer NumPy [N,2] array")
        if (np.any(intervals < 0) or np.any(intervals >= self.raw_length)
                or np.any(intervals[:, 0] > intervals[:, 1])
                or np.any(np.diff(intervals[:, 0]) <= 0) or np.any(np.diff(intervals[:, 1]) < 0)):
            raise ValueError("Source intervals must be in range and ordered; duplicates are forbidden")
        n = len(intervals)
        if (not isinstance(self.visibility, np.ndarray) or self.visibility.shape != (n,)
                or not np.isfinite(self.visibility).all()
                or np.any((self.visibility < 0) | (self.visibility > 1))):
            raise ValueError("visibility must be explicit finite NumPy [N] values in [0,1]")
        if not self.features or not any(key.startswith("vision/") for key in self.features):
            raise ValueError("Require at least one observation camera channel")
        for key, value in self.features.items():
            if (not key.startswith(("vision/", "proprio/")) or not key.split("/", 1)[1]
                    or not isinstance(value, np.ndarray) or not np.issubdtype(value.dtype, np.floating)
                    or value.ndim != 3 or value.shape[:2] != (n, 3) or value.shape[2] < 1):
                raise ValueError("Each observation channel must be floating NumPy [N,3,D]")
        for name in ("success_evidence", "source_group_id", "independence_evidence_id"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a provenance string or None")


@dataclass(frozen=True)
class AlignmentConfig:
    """Explicit development-set choices, not literature-calibrated defaults."""

    channel_weights: Mapping[str, float]
    part_weights: tuple[float, float, float]
    drop_cost: float
    max_cost: float
    min_margin: float
    min_visibility: float
    min_supporting_realizations: int = 1  # additional to the pair: at least 3 total

    def __post_init__(self):
        values = list(self.channel_weights.values()) + list(self.part_weights)
        if (not self.channel_weights or len(self.part_weights) != 3
                or not np.isfinite(values).all() or any(v <= 0 for v in values)):
            raise ValueError("All named channel and before/change/after weights must be positive")
        if (not np.isfinite([self.drop_cost, self.max_cost, self.min_margin, self.min_visibility]).all()
                or self.drop_cost <= 0 or self.max_cost < 0 or self.min_margin <= 0
                or not 0 <= self.min_visibility <= 1):
            raise ValueError("Invalid explicit alignment thresholds")
        if (isinstance(self.min_supporting_realizations, bool)
                or not isinstance(self.min_supporting_realizations, Integral)
                or self.min_supporting_realizations < 1):
            raise ValueError("Require at least one additional independent realization")


@dataclass(frozen=True)
class MonotonePath:
    pairs: tuple[tuple[int, int], ...]
    dropped_left: tuple[int, ...]
    dropped_right: tuple[int, ...]
    total_cost: float


def monotone_match(cost, left_drop, right_drop, *, max_cells=1_000_000):
    """Exact one-to-one subsequence DP; unmatched elements pay their own cost.

    F[i,j] = min(F[i-1,j]+left_drop[i-1], F[i,j-1]+right_drop[j-1],
                 F[i-1,j-1]+cost[i-1,j-1]). No mandatory endpoints. +inf bans a
    match. Ties prefer a drop, and are NOT treated as confidence. O(N*M) memory
    and time; the explicit cell limit bounds accidental frame-level workloads.
    """
    cost = np.asarray(cost, dtype=np.float64)
    if (cost.ndim != 2 or np.isnan(cost).any() or np.any(cost < 0)
            or not isinstance(max_cells, Integral) or max_cells < 1
            or (cost.shape[0] + 1) * (cost.shape[1] + 1) > max_cells):
        raise ValueError("Require nonnegative [N,M] costs within max_cells; +inf is allowed")
    n, m = cost.shape
    left = np.broadcast_to(np.asarray(left_drop, dtype=np.float64), (n,))
    right = np.broadcast_to(np.asarray(right_drop, dtype=np.float64), (m,))
    if (not np.isfinite(left).all() or not np.isfinite(right).all()
            or np.any(left < 0) or np.any(right < 0)):
        raise ValueError("Drop costs must be finite, nonnegative scalars or per-window vectors")
    table = np.empty((n + 1, m + 1), dtype=np.float64)
    table[0, 0] = 0
    table[1:, 0], table[0, 1:] = np.cumsum(left), np.cumsum(right)
    step = np.zeros((n + 1, m + 1), dtype=np.uint8)
    step[1:, 0], step[0, 1:] = 1, 2
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            value, move = min((table[i - 1, j] + left[i - 1], 1),
                              (table[i, j - 1] + right[j - 1], 2),
                              (table[i - 1, j - 1] + cost[i - 1, j - 1], 3))
            table[i, j], step[i, j] = value, move
    pairs, dropped_left, dropped_right = [], [], []
    i, j = n, m
    while i or j:
        move = step[i, j]
        if move == 3:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif move == 1:
            dropped_left.append(i - 1)
            i -= 1
        else:
            dropped_right.append(j - 1)
            j -= 1
    return MonotonePath(tuple(reversed(pairs)), tuple(reversed(dropped_left)),
                        tuple(reversed(dropped_right)), float(table[n, m]))


def _audit_source(sequence):
    result = {key: getattr(sequence, key) for key in (
        "source_uid", "realization_uid", "source_hash", "split", "task_group",
        "feature_source_id", "time_convention", "time_source_id", "raw_length", "success_evidence",
        "source_group_id", "independence_evidence_id")}
    digest = hashlib.sha256()
    for key in sorted(sequence.features):
        value = np.ascontiguousarray(sequence.features[key])
        digest.update(f"{key}:{value.shape}:{value.dtype}".encode())
        digest.update(value.tobytes())
    result.update(descriptor_sha256=digest.hexdigest(), obs_intervals=sequence.obs_intervals.tolist(),
                  visibility=sequence.visibility.tolist())
    return result


def _normalized(sequence):
    features, zero, usable = {}, {}, np.ones(len(sequence.obs_intervals), dtype=bool)
    for key, value in sequence.features.items():
        finite = np.isfinite(value).all(axis=(1, 2))
        safe = np.where(np.isfinite(value), value, 0).astype(np.float64)
        norms = np.linalg.norm(safe, axis=2, keepdims=True)
        zero[key] = norms[..., 0] <= 1e-12
        valid = finite & np.isfinite(norms).all(axis=(1, 2))
        # Finite zero proprioception/change is a legitimate observation. This
        # fixed visual interface treats zero BEFORE/AFTER embeddings as missing,
        # explicitly, rather than assigning them false positive correspondence.
        if key.startswith("vision/"):
            valid &= ~zero[key][:, 0] & ~zero[key][:, 2]
        usable &= valid
        features[key] = np.divide(safe, norms, out=np.zeros_like(safe), where=norms > 1e-12)
    return features, zero, usable


def _cost_matrix(left, right, config):
    if (left.source_uid == right.source_uid or left.realization_uid == right.realization_uid):
        raise ValueError("A pair must come from distinct original realizations")
    if (left.task_group != right.task_group or left.split != right.split
            or left.feature_source_id != right.feature_source_id):
        raise ValueError("Require the same prescribed task/process, split, and fixed feature source")
    if set(left.features) != set(right.features) or set(config.channel_weights) != set(left.features):
        raise ValueError("Camera/proprio channel keys must match exactly, with explicit weights")
    if (len(left.obs_intervals) + 1) * (len(right.obs_intervals) + 1) > 1_000_000:
        raise ValueError("Candidate window count exceeds the bounded DP cell budget")
    x, zero_x, usable_x = _normalized(left)
    y, zero_y, usable_y = _normalized(right)
    cost = np.zeros((len(left.obs_intervals), len(right.obs_intervals)), dtype=np.float64)
    parts = np.asarray(config.part_weights, dtype=np.float64)
    parts /= parts.sum()
    total = sum(config.channel_weights.values())
    for key, weight in config.channel_weights.items():
        if x[key].shape[2] != y[key].shape[2]:
            raise ValueError("Corresponding observation feature dimensions disagree")
        distances = np.clip(1 - np.einsum("ipd,jpd->ijp", x[key], y[key]), 0, 2)
        # Defined zero-norm rule: both zero -> 0; exactly one zero -> 1. The
        # latter already follows from zero dot product, independent of magnitude.
        distances[zero_x[key][:, None, :] & zero_y[key][None, :, :]] = 0
        cost += (distances @ parts) * (weight / total)
    # The frontend uses zero for unknown eligibility, separately from its review
    # status. A zero threshold must never promote those windows to correspondence.
    usable_x &= (left.visibility > 0) & (left.visibility >= config.min_visibility)
    usable_y &= (right.visibility > 0) & (right.visibility >= config.min_visibility)
    cost[~(usable_x[:, None] & usable_y[None, :])] = np.inf
    return cost, usable_x, usable_y


@dataclass
class PairAlignment:
    """Mathematical candidates before independent-realization filtering."""

    cost_matrix: np.ndarray
    forward: MonotonePath
    backward: MonotonePath  # right->left coordinates
    candidates: dict
    unknown_left: dict
    unknown_right: dict
    order_conflicts: tuple
    provenance: dict

    def audit_record(self):
        # JSON null means a forbidden/non-observable cost, never an effect 0.
        return {"provenance": self.provenance,
                "cost_matrix": [[float(v) if np.isfinite(v) else None for v in row] for row in self.cost_matrix],
                "forward": asdict(self.forward), "backward": asdict(self.backward),
                "candidates": [{"left_index": i, "right_index": j, **details}
                               for (i, j), details in self.candidates.items()],
                "unknown_left": self.unknown_left, "unknown_right": self.unknown_right,
                "order_conflicts": self.order_conflicts}


def align_pair(left: WindowSequence, right: WindowSequence, config: AlignmentConfig):
    cost, visible_left, visible_right = _cost_matrix(left, right, config)
    forward = monotone_match(cost, config.drop_cost, config.drop_cost)
    backward = monotone_match(cost.T, config.drop_cost, config.drop_cost)
    mutual_path = set(forward.pairs) & {(j, i) for i, j in backward.pairs}
    local = {}
    for i in range(cost.shape[0]):
        if cost.shape[1] == 0:
            continue
        # A strictly positive row margin is possible only at its unique minimum.
        j = int(np.argmin(cost[i]))
        if not np.isfinite(cost[i, j]) or cost[i, j] > config.max_cost:
            continue
        alternatives = (np.min(np.delete(cost[i], j), initial=np.inf),
                        np.min(np.delete(cost[:, j], i), initial=np.inf), 2 * config.drop_cost)
        margin = min(alternatives) - cost[i, j]
        if margin < config.min_margin:
            continue
        visibility = min(float(left.visibility[i]), float(right.visibility[j]))
        # This score is a conservative heuristic, NOT a probability/calibration.
        score = visibility * min(1., margin / (2 * config.drop_cost))
        if not score > 0:
            # Positive inputs can underflow; zero-weight matches remain unknown.
            continue
        local[i, j] = {"cost": float(cost[i, j]), "margin": float(margin),
                       "visibility": visibility, "confidence": float(score)}
    ordered = sorted(local)
    conflicts = tuple((a, b) for a, b in combinations(ordered, 2) if a[1] > b[1])
    candidates = {} if conflicts else {pair: local[pair] for pair in sorted(mutual_path & local.keys())}

    def unknown_rows(matrix, usable, accepted, path):
        result = {}
        for i in range(len(matrix)):
            if i in accepted:
                continue
            if not usable[i]:
                reason = "insufficient_visible_or_finite_descriptor"
            elif conflicts:
                reason = "order_conflict"
            elif not np.any(matrix[i] <= config.max_cost):
                reason = "no_low_cost_match"
            elif i not in path:
                reason = "dropped_or_order_constrained"
            else:
                reason = "ambiguous_or_not_bidirectional"
            result[i] = {"status": "unknown", "reason": reason, "confidence": 0.0}
        return result

    return PairAlignment(cost, forward, backward, candidates,
        unknown_rows(cost, visible_left, {i for i, _ in candidates}, {i for i, _ in mutual_path}),
        unknown_rows(cost.T, visible_right, {j for _, j in candidates}, {j for _, j in mutual_path}),
        conflicts, {"algorithm": ALGORITHM, "left": _audit_source(left), "right": _audit_source(right),
                    "config": asdict(config), "confidence_kind": "uncalibrated_alignment_heuristic",
                    "bidirectional_note": "Symmetric cost transpose is a consistency check, not independent evidence",
                    "completion_labels_generated": False})


def bootstrap_group(sequences, config: AlignmentConfig):
    """Require an additional distinct realization with a consistent triangle.

    Returns all pair audits plus supported candidates and unknown windows. No
    correspondence is sufficient for completion supervision. Success provenance
    is never inferred: unverified sources remain unknown at this filtering layer.
    Source-group IDs/fingerprints require an upstream evidence record. Different
    episode/realization strings alone are not accepted as independent support.
    """
    sequences = tuple(sequences)
    if not 2 <= len(sequences) <= 32:
        raise ValueError("A bounded group must contain 2..32 independent realizations")
    for field in ("source_uid", "realization_uid"):
        if len({getattr(s, field) for s in sequences}) != len(sequences):
            raise ValueError("Duplicate source/realization UID cannot count as independent support")
    pair_results = {(a, b): align_pair(sequences[a], sequences[b], config)
                    for a, b in combinations(range(len(sequences)), 2)}
    group_conflict = any(result.order_conflicts for result in pair_results.values())

    def links(a, b):
        pair = pair_results[min(a, b), max(a, b)]
        return pair.candidates if a < b else {(j, i): value for (i, j), value in pair.candidates.items()}

    records = []
    for (a, b), result in pair_results.items():
        accepted, left_unknown, right_unknown = [], dict(result.unknown_left), dict(result.unknown_right)
        for (i, j), details in result.candidates.items():
            witnesses, witness_groups = [], set()
            base_groups = {sequences[a].source_group_id, sequences[b].source_group_id}
            for k, sequence in enumerate(sequences):
                if (k in (a, b) or sequence.success_evidence is None
                        or sequence.source_group_id is None or sequence.independence_evidence_id is None
                        or sequence.source_group_id in base_groups | witness_groups):
                    continue
                ac, bc = links(a, k), links(b, k)
                for (source_i, target_k), ac_details in ac.items():
                    if source_i == i and (j, target_k) in bc:
                        witnesses.append({"source_uid": sequence.source_uid,
                                          "realization_uid": sequence.realization_uid,
                                          "source_group_id": sequence.source_group_id,
                                          "independence_evidence_id": sequence.independence_evidence_id,
                                          "window_index": target_k,
                                          "confidence": min(ac_details["confidence"], bc[j, target_k]["confidence"])})
                        witness_groups.add(sequence.source_group_id)
                        break
            if group_conflict:
                reason = "group_order_conflict"
            elif any(s.source_group_id is None or s.independence_evidence_id is None
                     for s in (sequences[a], sequences[b])):
                reason = "unsupported_source_independence"
            elif len(base_groups) != 2:
                reason = "same_source_group"
            elif sequences[a].success_evidence is None or sequences[b].success_evidence is None:
                reason = "unverified_success_source"
            elif len(witnesses) < config.min_supporting_realizations:
                reason = "insufficient_independent_support"
            else:
                accepted.append({"left_index": i, "right_index": j,
                                 "left_obs_interval": sequences[a].obs_intervals[i].tolist(),
                                 "right_obs_interval": sequences[b].obs_intervals[j].tolist(),
                                 **details, "confidence": min(details["confidence"], *(w["confidence"] for w in witnesses)),
                                 "support": witnesses, "status": "correspondence_candidate"})
                continue
            left_unknown[i] = right_unknown[j] = {"status": "unknown", "reason": reason, "confidence": 0.0}
        records.append({"left_uid": sequences[a].source_uid, "right_uid": sequences[b].source_uid,
                        "accepted_candidates": accepted, "unknown_left": left_unknown,
                        "unknown_right": right_unknown, "pair_audit": result.audit_record()})
    return {"schema_version": ALGORITHM, "confidence_kind": "uncalibrated_alignment_heuristic",
            "ambiguous_group": group_conflict,
            "formal_training_quality_verified": False, "completion_labels_generated": False,
            "config": asdict(config), "pairs": records}
