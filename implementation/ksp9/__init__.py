"""KSP v9 — Task-Coordinate Behavior Prompting (TC-BPP).

Spec: docs/collaboration/design/v9_spec.md (authoritative); brief: experiments/KSP9_IMPLEMENTATION_BRIEF.md.

Pure-logic modules (numpy, optional torch; importable without `behavior_prompting`):
    xp (numpy/torch op shim), config (defaults, switches, curriculum), events (gates, membership, descriptors, rho,
    L_rec, L_gate), match (cross-demo Hungarian, L_inv), locate (comparator targets, first-unmet localisation, EMA,
    distance / bias), pe (task-coordinate PE), world (mask dilation / mean fill, patch change maps; torch projector),
    diagnostics (offline G-a / G-b metrics), eval (prompt-side helpers for the LIBERO evaluator).
Server-only (need torch + the upstream BPP package): policy (KSP9ObsEncoder, KSP9Policy), data (batches), workspace.
"""
