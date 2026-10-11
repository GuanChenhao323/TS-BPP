"""Pure stage/predicate bookkeeping for LIBERO-Gen ``execution_steps``.

Stages are upstream strings such as ``"Grasp akita_black_bowl_1"`` or
``"Place akita_black_bowl_1 plate_1"`` (also Open/TurnOn/Touch in replayed
prefixes). The simulator evaluates single predicates; this module turns the
per-stage booleans into the "next unsatisfied stage" used to replan after a
perturbation and logged per step for analysis.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple


def parse_stage(stage: str) -> Tuple[str, Tuple[str, ...]]:
    parts = stage.split()
    if not parts:
        raise ValueError("Empty stage")
    return parts[0].lower(), tuple(p.lower() for p in parts[1:])


def stage_verb(stage: str) -> str:
    return parse_stage(stage)[0]


def stage_object(stage: str) -> Optional[str]:
    args = parse_stage(stage)[1]
    return args[0] if args else None


def _next_place_of(stages: Sequence[str], i: int, obj: str) -> Optional[int]:
    for j in range(i + 1, len(stages)):
        verb, args = parse_stage(stages[j])
        if verb == "place" and args and args[0] == obj:
            return j
        if verb == "grasp":
            return None  # another grasp intervenes; this grasp has no place
    return None


def eligible_p1_grasps(stages: Sequence[str], n_prefix: int) -> List[Tuple[int, str]]:
    """Grasp stages whose subsequent place of the same object is scripted.

    The grasp itself may be a replayed prefix stage: the slip is applied by the
    recording proxy after the close is observed, and the regrasp is scripted.
    """
    out = []
    for i, stage in enumerate(stages):
        verb, args = parse_stage(stage)
        if verb != "grasp" or not args:
            continue
        j = _next_place_of(stages, i, args[0])
        if j is not None and j >= n_prefix:
            out.append((i, args[0]))
    return out


def eligible_p3_places(stages: Sequence[str], n_prefix: int) -> List[Tuple[int, str]]:
    """Scripted place stages directly preceded by a grasp of the same object."""
    out = []
    for i, stage in enumerate(stages):
        verb, args = parse_stage(stage)
        if verb != "place" or i < n_prefix or i == 0 or len(args) < 2:
            continue
        prev_verb, prev_args = parse_stage(stages[i - 1])
        if prev_verb == "grasp" and prev_args and prev_args[0] == args[0]:
            out.append((i, args[0]))
    return out


def scripted_move_stages(stages: Sequence[str], n_prefix: int) -> List[int]:
    return [i for i in range(n_prefix, len(stages)) if stage_verb(stages[i]) in {"grasp", "place"}]


def kind_ineligibility(stages: Sequence[str], n_prefix: int, kind: str, missing_grasp_refs=()) -> Optional[str]:
    """None if ``kind`` can be generated for this task, else a reason string.

    Upstream complete_stage scripts only Grasp/Place; Open/TurnOn/Touch must be
    in the replayed prefix (4 Chain training tasks are original LIBERO tasks with
    a scripted Open/Touch/TurnOn stage and are therefore unsupported).
    """
    from .constants import KIND_B2, KIND_EC_P1, KIND_EC_P3
    unsupported = [s for s in stages[n_prefix:] if stage_verb(s) not in {"grasp", "place"}]
    if unsupported:
        return "scripted_unsupported_stage:" + "|".join(unsupported)
    missing = set(missing_grasp_refs)
    if kind == KIND_EC_P1:
        if not [g for g in eligible_p1_grasps(stages, n_prefix) if stages[g[0]] not in missing]:
            return "no_eligible_p1_grasp"
    elif kind == KIND_EC_P3:
        if not [p for p in eligible_p3_places(stages, n_prefix) if stages[p[0] - 1] not in missing]:
            return "no_eligible_p3_place"
    elif kind == KIND_B2:
        if not scripted_move_stages(stages, n_prefix):
            return "no_scripted_move_stage"
    else:
        raise ValueError(f"Unknown kind {kind}")
    return None


def effective_satisfaction(stages: Sequence[str], sat: Sequence[Optional[bool]],
                           grasped: Optional[dict] = None) -> List[bool]:
    """Per-stage 'done' flags with LIBERO-Gen semantics.

    * Place X Y is done iff its predicate holds.
    * Grasp X is done iff X is currently grasped, or its following place is done
      (never merely because a later stage is done: the replanner must not resume
      at a place stage while the object is not held).
    * Unknown (None, e.g. Touch) is done iff a LATER stage is done.
    ``grasped`` maps object -> bool; when absent the grasp predicate in ``sat`` is used.
    """
    n = len(stages)
    if len(sat) != n:
        raise ValueError("sat length differs from stages")
    done = [False] * n
    for i in range(n - 1, -1, -1):
        verb, args = parse_stage(stages[i])
        later = any(done[i + 1:])
        if verb == "grasp" and args:
            held = grasped.get(args[0]) if grasped is not None else sat[i]
            j = _next_place_of(stages, i, args[0])
            # NOT 'or later': resuming at a place stage requires holding the object.
            done[i] = bool(held) or (j is not None and done[j])
        elif sat[i] is None:
            done[i] = later
        else:
            done[i] = bool(sat[i])
    return done


def next_unsatisfied_stage(stages: Sequence[str], sat: Sequence[Optional[bool]],
                           grasped: Optional[dict] = None) -> int:
    """Index of the first not-done stage (len(stages) when all are done).

    A stage counts as satisfied only if every earlier stage is also satisfied
    in the 'done' sense above, so a regression (e.g. object dropped after a
    completed place of another object) points at the earliest broken stage.
    """
    done = effective_satisfaction(stages, sat, grasped)
    for i, d in enumerate(done):
        if not d:
            return i
    return len(stages)
