"""Oracle events from per-step simulator logs or stored demonstration states (diagnostics only).

Pure-numpy part (unit tested):
    * gripper close/open events from gripper qpos/width (zig-zag hysteresis on the width) or from the
      commanded gripper channel (sign change with minimum dwell),
    * debounced predicate change steps (BDDL goal atoms / execution-stage predicates), contact onsets,
    * stage achievement / next-unsatisfied stage / stage completion steps for ordered execution stages,
    * mapping of events to 1 Hz chunk indices with +-1 chunk tolerance,
    * event recall/precision of a keep mask (+-1 s == +-1 chunk at 1 Hz, see :func:`event_recall`),
    * MI(keep; event proximity) vs MI(keep; chunk index) plug-in estimators with Miller-Madow
      correction and a within-prompt permutation null.

Server part (lazy imports; needs robosuite/LIBERO and the BPP checkout): :func:`replay_demo_oracle`
restores saved MuJoCo states of a canonical HDF5 demonstration and evaluates goal atoms and execution-stage
predicates per frame (no actions are executed).

Event semantics: an event is a step index in the ORIGINAL full-rate demonstration (observation frame
index). The identity chunk of step s is s // 20.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ksp.eval.prompt_transforms import CHUNK, dilate_mask, event_chunks_from_steps

TRANSIENT_VERBS = frozenset({"grasp", "touch"})


# ----------------------------------------------------------------------------
# gripper events
# ----------------------------------------------------------------------------


def gripper_width(qpos: np.ndarray) -> np.ndarray:
    """Panda finger qpos (T, 2) -> opening width q0 - q1 (both fingers move symmetrically)."""
    q = np.asarray(qpos, dtype=np.float64)
    if q.ndim == 1:
        return q
    if q.ndim == 2 and q.shape[1] == 1:
        return q[:, 0]
    if q.ndim == 2 and q.shape[1] == 2:
        return q[:, 0] - q[:, 1]
    raise ValueError("gripper qpos must be (T,), (T,1) or (T,2)")


def gripper_events_from_width(width: np.ndarray, *, close_delta: float = 0.01, open_delta: float = 0.01,
                              onset_fraction: float = 0.25, initial_state: str = "open") -> List[dict]:
    """Zig-zag hysteresis: a close event is detected once the width has dropped by `close_delta` below the
    running maximum since the last event. The event step is the movement onset: the last step before
    detection whose width was still within onset_fraction * close_delta of that maximum (robust to sensor
    noise on the plateau). Open events symmetric. `initial_state='open'` suppresses an open event before
    the first close."""
    w = np.asarray(width, dtype=np.float64)
    events: List[dict] = []
    if len(w) == 0:
        return events
    state = initial_state if initial_state in ("open", "closed") else None
    hi = lo = w[0]
    for t in range(1, len(w)):
        x = w[t]
        hi, lo = max(hi, x), min(lo, x)
        if state != "closed" and x <= hi - close_delta:
            tol = onset_fraction * close_delta
            onset = next(s for s in range(t, -1, -1) if w[s] >= hi - tol)
            events.append(dict(step=int(onset), kind="close", detected_at=int(t)))
            state, lo = "closed", x
        elif state != "open" and x >= lo + open_delta:
            tol = onset_fraction * open_delta
            onset = next(s for s in range(t, -1, -1) if w[s] <= lo + tol)
            events.append(dict(step=int(onset), kind="open", detected_at=int(t)))
            state, hi = "open", x
    return events


def gripper_events_from_command(command: np.ndarray, *, min_dwell: int = 3, initial: float = -1.0) -> List[dict]:
    """Commanded gripper channel (> 0 close, <= 0 open in LIBERO). Event at the first step of a sign
    change that persists for >= min_dwell steps."""
    c = np.where(np.asarray(command, dtype=np.float64) > 0, 1, -1)
    events: List[dict] = []
    current = 1 if initial > 0 else -1
    t = 0
    T = len(c)
    while t < T:
        if c[t] != current:
            end = min(T, t + min_dwell)  # a change in the last < min_dwell steps is accepted if it persists
            if np.all(c[t:end] == c[t]):
                current = int(c[t])
                events.append(dict(step=int(t), kind="close" if current > 0 else "open"))
                t = end
                continue
        t += 1
    return events


# ----------------------------------------------------------------------------
# predicates / contacts
# ----------------------------------------------------------------------------


def debounced_changes(values: np.ndarray, *, min_stable: int = 5) -> List[dict]:
    """Change steps of boolean columns (T, P): a change at t is accepted when the new value holds for
    min_stable consecutive steps (or until the end). The initial value is v[0]."""
    v = np.asarray(values, dtype=bool)
    if v.ndim == 1:
        v = v[:, None]
    T, P = v.shape
    out: List[dict] = []
    for p in range(P):
        cur = bool(v[0, p]) if T else False
        t = 1
        while t < T:
            if v[t, p] != cur:
                end = min(T, t + min_stable)
                if np.all(v[t:end, p] == v[t, p]):
                    cur = bool(v[t, p])
                    out.append(dict(step=int(t), index=int(p), value=cur))
                    t = end
                    continue
            t += 1
    return sorted(out, key=lambda e: (e["step"], e["index"]))


def contact_onsets(contact: np.ndarray, *, min_stable: int = 3) -> List[int]:
    return [e["step"] for e in debounced_changes(np.asarray(contact, bool), min_stable=min_stable) if e["value"]]


# ----------------------------------------------------------------------------
# ordered execution stages
# ----------------------------------------------------------------------------


def parse_stage(stage: str) -> Tuple[str, Tuple[str, ...]]:
    parts = stage.split()
    return parts[0].lower(), tuple(p.lower() for p in parts[1:])


def transient_flags(stages: Sequence[str]) -> np.ndarray:
    return np.asarray([parse_stage(s)[0] in TRANSIENT_VERBS for s in stages], dtype=bool)


def stage_achievement(stage_values: np.ndarray, transient: Sequence[bool]) -> np.ndarray:
    """achieved[t, k] = predicate_k(t) or (stage k transient and achieved[t, k+1]).

    Transient stages (grasp/touch) count as achieved while the next stage holds (a placed object is no
    longer grasped). Persistent stages (place/open/turnon) are achieved only while their predicate holds,
    so effect reversals (P4) make them unsatisfied again."""
    v = np.asarray(stage_values, dtype=bool)
    tr = np.asarray(transient, dtype=bool)
    if v.ndim != 2 or v.shape[1] != len(tr):
        raise ValueError("stage_values must be (T, S) with one transient flag per stage")
    ach = v.copy()
    for k in range(v.shape[1] - 2, -1, -1):
        if tr[k]:
            ach[:, k] |= ach[:, k + 1]
    return ach


def next_unsatisfied(achieved: np.ndarray) -> np.ndarray:
    """(T,) index of the first unachieved stage in execution order (S when all are achieved)."""
    a = np.asarray(achieved, dtype=bool)
    S = a.shape[1]
    out = np.full(a.shape[0], S, dtype=np.int64)
    for t in range(a.shape[0]):
        bad = np.flatnonzero(~a[t])
        if bad.size:
            out[t] = bad[0]
    return out


def progress_count(achieved: np.ndarray) -> np.ndarray:
    """Number of leading achieved stages (== next_unsatisfied)."""
    return next_unsatisfied(achieved)


def stage_completion_steps(stage_values: np.ndarray, transient: Sequence[bool], *, min_stable: int = 5) -> List[Optional[int]]:
    """For a demonstration: completion step of each stage in order. c_k is the first t >= c_{k-1} at which
    achieved[:, k] turns true and stays true for min_stable steps (or until the end); None if never."""
    ach = stage_achievement(stage_values, transient)
    T, S = ach.shape
    out: List[Optional[int]] = []
    start = 0
    for k in range(S):
        found = None
        for t in range(start, T):
            end = min(T, t + min_stable)
            if ach[t:end, k].all():
                found = t
                break
        out.append(found)
        if found is None:
            out.extend([None] * (S - k - 1))
            break
        start = found
    return out


def stage_segments_chunks(completion_steps: Sequence[Optional[int]], n_chunks: int,
                          chunk: int = CHUNK) -> List[Tuple[int, int]]:
    """Inclusive chunk range [start, end] where the demonstration works on stage k
    (from completion of stage k-1 to completion of stage k)."""
    segs = []
    prev = 0
    for c in completion_steps:
        end = n_chunks - 1 if c is None else min(n_chunks - 1, int(c) // chunk)
        segs.append((min(prev, end), end))
        prev = end
    return segs


# ----------------------------------------------------------------------------
# chunk mapping and keep-mask evaluation
# ----------------------------------------------------------------------------


def events_to_chunks(event_steps: Sequence[int], n_chunks: int, chunk: int = CHUNK) -> np.ndarray:
    return event_chunks_from_steps(event_steps, n_chunks, chunk)


def event_mask(event_steps: Sequence[int], n_chunks: int, chunk: int = CHUNK, tol: int = 1) -> np.ndarray:
    return dilate_mask(events_to_chunks(event_steps, n_chunks, chunk), n_chunks, tol)


def within_tolerance(chunk_a: int, chunk_b: int, tol: int = 1) -> bool:
    return abs(int(chunk_a) - int(chunk_b)) <= tol


def event_distance(n_chunks: int, event_chunks: Sequence[int]) -> np.ndarray:
    """Chunk distance of every chunk to the nearest event chunk (inf when no events)."""
    ev = np.asarray(list(event_chunks), dtype=np.int64)
    if ev.size == 0:
        return np.full(n_chunks, np.inf)
    return np.min(np.abs(np.arange(n_chunks)[:, None] - ev[None, :]), axis=1).astype(float)


def event_recall(keep: np.ndarray, event_steps: Sequence[int], *, chunk: int = CHUNK, tol_chunks: int = 1) -> dict:
    """Recall of oracle events by a keep mask with +-tol tolerance.

    With 1 Hz chunks (20 steps), 'some kept chunk within +-1 chunk of the event's chunk' is equivalent to
    'some kept chunk interval lies within 1 s (20 steps) of the event step'. Events are deduplicated per
    chunk. Precision = fraction of kept chunks within +-tol of some event."""
    k = np.asarray(keep, dtype=bool)
    n = len(k)
    ev = events_to_chunks(event_steps, n, chunk)
    kept = np.flatnonzero(k)
    hits = [bool(kept.size and np.min(np.abs(kept - e)) <= tol_chunks) for e in ev]
    near = event_mask(event_steps, n, chunk, tol_chunks)
    return dict(n_events=int(ev.size), n_kept=int(kept.size),
                recall=float(np.mean(hits)) if hits else float("nan"),
                precision=float(near[kept].mean()) if kept.size and ev.size else float("nan"),
                kept_fraction=float(k.mean()) if n else float("nan"))


def _entropy_counts(counts: np.ndarray) -> float:
    c = counts[counts > 0].astype(np.float64)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def mutual_information(x: Sequence, y: Sequence, *, miller_madow: bool = True) -> float:
    """Plug-in MI (bits) between two discrete variables; Miller-Madow bias correction optional."""
    x = np.asarray(x)
    y = np.asarray(y)
    if len(x) != len(y) or len(x) == 0:
        raise ValueError("x and y must be non-empty and of equal length")
    _, xi = np.unique(x, return_inverse=True)
    _, yi = np.unique(y, return_inverse=True)
    joint = np.zeros((xi.max() + 1, yi.max() + 1))
    np.add.at(joint, (xi, yi), 1)
    hx, hy, hxy = _entropy_counts(joint.sum(1)), _entropy_counts(joint.sum(0)), _entropy_counts(joint.ravel())
    mi = hx + hy - hxy
    if miller_madow:
        N = len(x)
        kx, ky, kxy = (joint.sum(1) > 0).sum(), (joint.sum(0) > 0).sum(), (joint > 0).sum()
        mi += ((kx - 1) + (ky - 1) - (kxy - 1)) / (2.0 * N * np.log(2))
    return float(max(mi, 0.0)) if miller_madow else float(mi)


def proximity_labels(n_chunks: int, event_chunks: Sequence[int], max_distance: int = 3) -> np.ndarray:
    """Event proximity class per chunk: min(distance to nearest event chunk, max_distance)."""
    d = event_distance(n_chunks, event_chunks)
    return np.minimum(np.where(np.isfinite(d), d, max_distance), max_distance).astype(np.int64)


def index_labels(n_chunks: int, *, mode: str = "absolute", bin_width: int = 5, n_bins: int = 5) -> np.ndarray:
    """Chunk-index variable: absolute index binned by `bin_width` chunks, or relative position in
    `n_bins` equal bins of i / n."""
    i = np.arange(n_chunks)
    if mode == "absolute":
        return (i // bin_width).astype(np.int64)
    if mode == "relative":
        return np.minimum((i * n_bins) // max(n_chunks, 1), n_bins - 1).astype(np.int64)
    raise ValueError("mode must be absolute or relative")


def mi_keep_vs_labels(keep_masks: Sequence[np.ndarray], labels: Sequence[np.ndarray], *, n_perm: int = 200,
                      seed: int = 0) -> dict:
    """MI(keep; label) pooled over prompts, with a null from permuting keep within each prompt
    (preserves each prompt's keep count). Returns mi, normalized mi (/H(keep)), null mean and p-value."""
    k = np.concatenate([np.asarray(m, bool) for m in keep_masks])
    lab = np.concatenate([np.asarray(l) for l in labels])
    mi = mutual_information(k, lab)
    hk = _entropy_counts(np.bincount(k.astype(int), minlength=2))
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        perm = np.concatenate([rng.permutation(np.asarray(m, bool)) for m in keep_masks])
        null.append(mutual_information(perm, lab))
    null = np.asarray(null)
    return dict(mi_bits=mi, normalized=float(mi / hk) if hk > 0 else float("nan"), h_keep_bits=hk,
                null_mean=float(null.mean()) if n_perm else float("nan"),
                p_value=float((1 + (null >= mi).sum()) / (1 + n_perm)) if n_perm else float("nan"),
                n=int(len(k)), n_prompts=len(keep_masks))


def mi_keep_event_vs_index(keep_masks: Sequence[np.ndarray], event_chunk_lists: Sequence[Sequence[int]], *,
                           max_distance: int = 3, index_mode: str = "absolute", bin_width: int = 5,
                           n_bins: int = 5, n_perm: int = 200, seed: int = 0) -> dict:
    """The A1 go-criterion statistic: MI(keep, event proximity) vs MI(keep, chunk index)."""
    ev_labels = [proximity_labels(len(m), e, max_distance) for m, e in zip(keep_masks, event_chunk_lists)]
    ix_labels = [index_labels(len(m), mode=index_mode, bin_width=bin_width, n_bins=n_bins) for m in keep_masks]
    return dict(event=mi_keep_vs_labels(keep_masks, ev_labels, n_perm=n_perm, seed=seed),
                index=mi_keep_vs_labels(keep_masks, ix_labels, n_perm=n_perm, seed=seed + 1),
                max_distance=max_distance, index_mode=index_mode)


# ----------------------------------------------------------------------------
# prompt oracle record (JSON) helpers
# ----------------------------------------------------------------------------


def build_prompt_oracle(*, n_frames: int, gripper_qpos: Optional[np.ndarray] = None,
                        gripper_command: Optional[np.ndarray] = None, stage_values: Optional[np.ndarray] = None,
                        stages: Optional[Sequence[str]] = None, goal_values: Optional[np.ndarray] = None,
                        contact: Optional[np.ndarray] = None, chunk: int = CHUNK, min_stable: int = 5,
                        width_delta: float = 0.01) -> dict:
    """Combine all available oracle signals of one prompt demonstration into a JSON-able record.

    event_steps (used for event chunks) = gripper width events (fallback: command events)
                                          + debounced predicate changes + stage completions + contact onsets."""
    rec: dict = dict(n_frames=int(n_frames), chunk=chunk, n_chunks=int(np.ceil(n_frames / chunk)))
    steps: List[int] = []
    if gripper_qpos is not None:
        ge = gripper_events_from_width(gripper_width(gripper_qpos), close_delta=width_delta, open_delta=width_delta)
        rec["gripper_events"] = ge
        rec["gripper_event_source"] = "qpos_width"
    elif gripper_command is not None:
        ge = gripper_events_from_command(gripper_command)
        rec["gripper_events"] = ge
        rec["gripper_event_source"] = "command"
    else:
        ge = []
        rec["gripper_events"] = []
        rec["gripper_event_source"] = None
    if gripper_command is not None:
        rec["gripper_command_events"] = gripper_events_from_command(gripper_command)
    gsteps = [e["step"] for e in ge]
    steps += gsteps
    rec["gripper_event_steps"] = sorted(set(gsteps))
    if goal_values is not None:
        ch = debounced_changes(goal_values, min_stable=min_stable)
        rec["goal_changes"] = ch
        steps += [e["step"] for e in ch]
    if stage_values is not None and stages is not None:
        tr = transient_flags(stages)
        comp = stage_completion_steps(stage_values, tr, min_stable=min_stable)
        rec["stages"] = list(stages)
        rec["stage_completion_steps"] = comp
        rec["stage_segments_chunks"] = [list(s) for s in stage_segments_chunks(comp, rec["n_chunks"], chunk)]
        ch = debounced_changes(stage_values, min_stable=min_stable)
        rec["stage_changes"] = ch
        steps += [c for c in comp if c is not None]
        steps += [e["step"] for e in ch]
    if contact is not None:
        on = contact_onsets(contact, min_stable=3)
        rec["contact_onsets"] = on
        steps += on
    steps = sorted(set(int(s) for s in steps if 0 <= s < n_frames))
    rec["event_steps"] = steps
    rec["event_chunks"] = events_to_chunks(steps, rec["n_chunks"], chunk).tolist()
    rec["gripper_event_chunks"] = events_to_chunks(rec["gripper_event_steps"], rec["n_chunks"], chunk).tolist()
    return rec


def load_prompt_oracle(path) -> Dict[str, dict]:
    """{episode_uid: record} from the JSON written by tools/ksp/eval_oracle_prompts.py."""
    with open(path) as f:
        data = json.load(f)
    return data["episodes"] if "episodes" in data else data


# ----------------------------------------------------------------------------
# server: replay stored states of a canonical demonstration (no actions executed)
# ----------------------------------------------------------------------------


def replay_demo_oracle(hdf5_path, demo_key: str, *, bpp_root, bddl_path, stages: Sequence[str],
                       asset_markers: Sequence[str] = (), reconstruction_seed: int = 0) -> dict:
    """Restore each saved MuJoCo state and evaluate goal atoms, execution-stage predicates and
    gripper-object contact of stage objects. Server only.

    Time mapping: canonical LIBERO demos store observation[t] AFTER action[t-1] and states[t] BEFORE
    action[t] (validated in tools/prepare_original_physical_pilot.source_time_mapping as
    joints[t] == states[t+1][1:8]). We evaluate predicates on states[t+1] for observation frame t when that
    relation holds, otherwise on states[t]; the mapping used is recorded."""
    from pathlib import Path
    import h5py
    from tools.audits.libero_alignment_probe import load_environment_dependencies, relocate_libero_assets, DEFAULT_LIBERO_ASSET_MARKER
    from ksp.eval import libero_state as ls

    bpp_root = Path(bpp_root)
    wrapper, process_xml = load_environment_dependencies(bpp_root)
    with h5py.File(hdf5_path, "r") as handle:
        demo = handle[f"data/{demo_key}"]
        states = np.asarray(demo["states"])
        joints = np.asarray(demo["obs/joint_states"]) if "obs/joint_states" in demo else None
        gripper = np.asarray(demo["obs/gripper_states"]) if "obs/gripper_states" in demo else None
        actions = np.asarray(demo["actions"])
        xml = demo.attrs["model_file"]
    if isinstance(xml, bytes):
        xml = xml.decode("utf8")
    T = len(actions)
    post_action = bool(joints is not None and len(states) == len(joints) and len(states) > 2
                       and np.max(np.abs(joints[:-1] - states[1:, 1:8])) < 1e-6)
    state_index = np.minimum(np.arange(T) + (1 if post_action else 0), len(states) - 1)
    markers = [DEFAULT_LIBERO_ASSET_MARKER] + list(asset_markers)
    xml, remaps = relocate_libero_assets(process_xml(xml, {}), bpp_root / "deps/LIBERO/libero/libero/assets", markers)
    env = wrapper(bddl_file_name=str(bddl_path), use_camera_obs=False, has_renderer=False,
                  has_offscreen_renderer=False, control_delta=True, control_freq=20, ignore_done=True,
                  initialization_noise=None)
    try:
        env.seed(reconstruction_seed)
        env.env.reset()
        env.reset_from_xml_string(xml)
        env.sim.reset()
        inner = env.env
        atoms = ls.goal_atoms(inner)
        parsed = [parse_stage(s) for s in stages]
        objs = ls.stage_objects(stages)
        goal = np.zeros((T, len(atoms)), bool)
        stage = np.zeros((T, len(parsed)), bool)
        contact = np.zeros((T, len(objs)), bool)
        errors: Dict[str, str] = {}
        for t, s in enumerate(state_index):
            env.regenerate_obs_from_state(states[s])
            goal[t] = [ls.safe_eval_predicate(inner, a, errors) for a in atoms]
            stage[t] = [ls.eval_stage(inner, v, args, errors) for v, args in parsed]
            contact[t] = [ls.gripper_contact(inner, o, errors) for o in objs]
    finally:
        env.close()
    rec = build_prompt_oracle(n_frames=T, gripper_qpos=gripper, gripper_command=actions[:, -1],
                              stage_values=stage, stages=stages, goal_values=goal,
                              contact=contact.any(axis=1) if contact.size else None)
    rec.update(goal_atoms=[list(a) for a in atoms], stage_objects=objs, post_action_state_mapping=post_action,
               predicate_errors=errors, asset_remaps=len(remaps),
               stage_values_compact=_runs(stage), goal_values_compact=_runs(goal))
    return rec


def _runs(values: np.ndarray) -> List[List[List[int]]]:
    """Run-length encoding [[start, end_exclusive, value], ...] per column (compact JSON storage)."""
    out = []
    v = np.asarray(values, bool)
    for p in range(v.shape[1] if v.ndim == 2 else 0):
        col = v[:, p]
        runs, start = [], 0
        for t in range(1, len(col) + 1):
            if t == len(col) or col[t] != col[start]:
                runs.append([int(start), int(t), int(col[start])])
                start = t
        out.append(runs)
    return out


def runs_to_values(runs: List[List[List[int]]], T: int) -> np.ndarray:
    v = np.zeros((T, len(runs)), bool)
    for p, col in enumerate(runs):
        for s, e, val in col:
            v[s:e, p] = bool(val)
    return v
