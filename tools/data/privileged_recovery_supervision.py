"""Offline P diagnostic references for the existing continuous recovery protocol.

These targets use simulator audit arrays. They must never supply runtime quality,
rollback gates, stage IDs or actor inputs. They distinguish historical events
from current conditions and do not certify any executed action for imitation.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import numpy as np

from tools.data.collect_libero_recovery import (
    Protocol, TRANSPORT_DROP_WINDOW_STEPS, classify_lift, classify_transport_drop,
)


AUDIT_KEYS = ("object_pose", "eef_pos", "grasp_contact", "left_finger_contact",
              "right_finger_contact", "task_goal", "place_predicate")


def build_privileged_recovery_targets(audit, *, protocol: Protocol, reference_index: int):
    """Build prefix-causal references, not prompt-local stage assignments.

    reference_index is the recorded pre-closure observation for the initial
    grasp attempt. Its provenance must be verified by the file-level caller.
    All evidence windows end at their query. Absent evidence has weight zero.
    A positive weight means the P rule applies, not visual observability.
    """
    protocol.validate()
    if type(protocol.stable_steps) is not int:
        raise ValueError("The recorded stable window must have an integer frame count")
    if set(audit) != set(AUDIT_KEYS):
        raise ValueError("Require exactly the declared physical audit arrays")
    n = len(audit["grasp_contact"])
    if (type(reference_index) is not int or not 0 <= reference_index < n
            or n < 2 or any(not isinstance(x, np.ndarray) for x in audit.values())):
        raise ValueError("Require a real reference index and NumPy audit arrays")
    for key in AUDIT_KEYS:
        value = audit[key]
        expected = (n, 7) if key == "object_pose" else (n, 3) if key == "eef_pos" else (n,)
        if value.shape != expected:
            raise ValueError("Audit array dimensions disagree: " + key)
        if key in ("object_pose", "eef_pos"):
            if not np.issubdtype(value.dtype, np.floating) or not np.isfinite(value).all():
                raise ValueError("Physical poses must be finite floating arrays")
        elif value.dtype != np.bool_:
            raise ValueError("Physical predicates must be explicit bool arrays")
    rows = [{key: audit[key][i] for key in AUDIT_KEYS} for i in range(n)]
    arrays = {"obs_source_index": np.arange(n, dtype=np.int64)}
    for name in ("grasp_event", "current_hold", "stable_goal"):
        arrays[name + "_target"] = np.zeros(n, dtype=np.float32)
        arrays[name + "_weight"] = np.zeros(n, dtype=np.float32)
    for name in ("grasp_event", "current_hold", "stable_goal"):
        arrays[name + "_evidence_start_index"] = np.full(n, -1, dtype=np.int64)
        arrays[name + "_evidence_end_index"] = np.full(n, -1, dtype=np.int64)
    arrays["first_grasp_evidence_end_index"] = np.full(n, -1, dtype=np.int64)
    # Execution validity is NOT imitation validity. No BC targets are assigned.
    arrays["valid_imitation_action"] = np.zeros(n - 1, dtype=np.bool_)
    arrays["visual_observability_validated"] = np.zeros(n, dtype=np.bool_)
    first_grasp = None
    for query in range(n):
        start = query - protocol.stable_steps + 1
        if start < 0:
            continue
        window = rows[start:query + 1]
        goal = np.asarray([x["task_goal"] for x in window])
        place = np.asarray([x["place_predicate"] for x in window])
        contact = np.asarray([x["grasp_contact"] for x in window])
        xyz = audit["object_pose"][start:query + 1, :3]
        motion = np.linalg.norm(xyz - xyz[0], axis=1).max()
        stable_goal = bool(goal.all() and place.all() and not contact.any()
                           and motion <= protocol.max_goal_motion_m)
        if stable_goal or not goal.any():
            arrays["stable_goal_weight"][query] = 1
            arrays["stable_goal_target"][query] = float(stable_goal)
            arrays["stable_goal_evidence_start_index"][query] = start
            arrays["stable_goal_evidence_end_index"][query] = query
        if start <= reference_index:
            continue
        classification, _ = classify_lift(rows[reference_index], window, protocol)
        if classification == "stable_grasp_audit":
            arrays["current_hold_weight"][query] = 1
            arrays["current_hold_target"][query] = 1
            arrays["current_hold_evidence_start_index"][query] = start
            arrays["current_hold_evidence_end_index"][query] = query
            if first_grasp is None:
                first_grasp = query
        elif first_grasp is not None and query - TRANSPORT_DROP_WINDOW_STEPS + 1 > first_grasp:
            drop_start = query - TRANSPORT_DROP_WINDOW_STEPS + 1
            drop, _ = classify_transport_drop(rows[first_grasp], rows[drop_start:query + 1], protocol)
            if drop == "transport_drop_audit":
                arrays["current_hold_weight"][query] = 1
                arrays["current_hold_target"][query] = 0
                arrays["current_hold_evidence_start_index"][query] = drop_start
                arrays["current_hold_evidence_end_index"][query] = query
        if first_grasp is not None:
            arrays["grasp_event_weight"][query] = 1
            arrays["grasp_event_target"][query] = 1
            arrays["first_grasp_evidence_end_index"][query] = first_grasp
            arrays["grasp_event_evidence_start_index"][query] = first_grasp - protocol.stable_steps + 1
            arrays["grasp_event_evidence_end_index"][query] = first_grasp
    return arrays
