"""Offline analysis of eval_run outputs (pure numpy; used by tools/ksp/eval_analyze.py).

A trial = (meta, arrays): meta is the per-trial JSON written by eval_run, arrays the matching npz
(per control step state log, optional per-call attention). Per-step arrays (T rows, phase 0 = gripper
settling before the policy, 1 = policy control steps):
    phase (T,), t (T,) policy step index (-1 while settling), eef_pos (T,3), eef_quat (T,4) xyzw,
    gripper_qpos (T,2), action (T,7) executed command, reward (T,), obj_pos (T,O,3), obj_quat (T,O,4),
    grasped (T,O), contact (T,O), stage_values (T,S), goal_values (T,A), alt_goal_values (T,A2),
    target_pos (T,P,3), joint_values (T,J)
Attention arrays (when --log-attention): attn_t (C,) policy step at the call, attn_chunks (C,n) per prompt
chunk (output prompt coordinates), attn_sink (C,), optional ksp_readout_chunks (C,n).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ksp.eval import stats as st
from ksp.eval.attention import event_mass_fraction
from ksp.eval.oracle_events import next_unsatisfied, parse_stage, stage_achievement, transient_flags

FAILURE_CATEGORIES = ("wrong_object", "step_transition", "grasp_failure", "wrong_place", "place_inaccuracy",
                      "knocked_objects", "stall_timeout", "other")


# ----------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------


def trial_dirs(run_dir) -> List[Path]:
    """<run>/trials, or <run>/<shard>/trials for every shard directory (task-sharded multi-GPU runs)."""
    run_dir = Path(run_dir)
    if (run_dir / "trials").is_dir():
        return [run_dir / "trials"]
    return sorted(p / "trials" for p in run_dir.iterdir() if (p / "trials").is_dir())


def load_run(run_dir) -> List[Tuple[dict, Optional[dict]]]:
    """[(meta, arrays_or_None)] for every trial JSON under <run>/trials/ (or <run>/<shard>/trials/)."""
    out = []
    paths = [p for d in trial_dirs(run_dir) for p in sorted(d.rglob("*.json"))]
    for path in paths:
        meta = json.loads(path.read_text())
        npz = path.with_suffix(".npz")
        arrays = dict(np.load(npz, allow_pickle=False)) if npz.is_file() else None
        out.append((meta, arrays))
    return out


def policy_rows(arrays: dict) -> np.ndarray:
    ph = np.asarray(arrays.get("phase", np.ones(len(arrays["eef_pos"]))))
    return np.flatnonzero(ph == 1)


def _runs(mask: np.ndarray, min_len: int = 1) -> List[Tuple[int, int]]:
    m = np.asarray(mask, bool)
    runs, t, T = [], 0, len(m)
    while t < T:
        if m[t]:
            s = t
            while t < T and m[t]:
                t += 1
            if t - s >= min_len:
                runs.append((s, t))
        else:
            t += 1
    return runs


# ----------------------------------------------------------------------------
# E0.1 failure taxonomy
# ----------------------------------------------------------------------------


def classify_failure(meta: dict, arrays: dict, *, min_grasp_steps: int = 3, near_m: float = 0.10,
                     attempt_radius_m: float = 0.05, knock_xy_m: float = 0.05, knock_drop_m: float = 0.03,
                     stall_window: int = 40, stall_motion_m: float = 0.02) -> dict:
    """Rule-based failure category from the per-step simulator log of a FAILED trial.

    Flags (multi-label) and a primary category by priority
        wrong_object > step_transition > grasp_failure > wrong_place > place_inaccuracy > knocked_objects
        > stall_timeout > other.
    wrong_object: a movable object that appears in no execution stage is grasped >= min_grasp_steps.
    step_transition (>= 2 persistent stages, i.e. Chain): first persistent stage achieved but the next
        stage's object never grasped/touched, or a later stage object grasped before the first persistent
        stage was ever achieved.
    grasp_failure: blocking stage needs object X and (gripper closed within attempt_radius of X without a
        registered grasp, or a grasp of X ended while the close command was still active = slip).
    wrong_place / place_inaccuracy: blocking stage is Place X Y and X was released > near_m (wrong place) or
        <= near_m (inaccuracy) from Y (xy distance at the last release).
    knocked_objects: a movable object not involved in any stage moved > knock_xy_m (xy) or dropped
        > knock_drop_m from its initial pose.
    stall_timeout: no object contact during the policy phase, or EEF motion < stall_motion_m over the last
        stall_window steps while the trial timed out."""
    rows = policy_rows(arrays)
    if len(rows) == 0:
        return dict(primary="other", flags={}, evidence=dict(reason="no policy steps"))
    g = lambda k: np.asarray(arrays[k])[rows]
    stages = list(meta.get("stages") or [])
    names = list(meta.get("object_names") or [])
    targets = list(meta.get("place_target_names") or [])
    grasped, contact, obj_pos = g("grasped"), g("contact"), g("obj_pos")
    eef, action = g("eef_pos"), g("action")
    sv = g("stage_values") if stages else np.zeros((len(rows), 0), bool)
    tpos = g("target_pos") if targets else np.zeros((len(rows), 0, 3))
    parsed = [parse_stage(s) for s in stages]
    stage_objs = {a[0] for v, a in parsed if v in ("grasp", "touch", "place") and a}
    tr = transient_flags(stages) if stages else np.zeros(0, bool)
    ach = stage_achievement(sv, tr) if stages else np.zeros((len(rows), 0), bool)
    nu = next_unsatisfied(ach) if stages else np.zeros(len(rows), np.int64)
    # the stage the trial got stuck at = furthest next-unsatisfied stage ever reached (after a failed place
    # the transient grasp stage is unsatisfied again, but the failure happened at the place stage)
    blocking = int(nu.max()) if stages else -1
    flags: Dict[str, bool] = {c: False for c in FAILURE_CATEGORIES}
    ev: Dict[str, object] = dict(blocking_stage=blocking, final_next_unsatisfied=int(nu[-1]) if stages else -1,
                                 blocking_stage_name=stages[blocking] if 0 <= blocking < len(stages) else None)
    closed_cmd = action[:, -1] > 0

    grasp_runs = {n: _runs(grasped[:, i], min_grasp_steps) for i, n in enumerate(names)}
    wrong = [n for n in names if n not in stage_objs and grasp_runs[n]]
    flags["wrong_object"] = bool(wrong)
    ev["wrong_objects_grasped"] = wrong

    persistent = [i for i, (v, a) in enumerate(parsed) if v not in ("grasp", "touch")]
    if len(persistent) >= 2:
        p1 = persistent[0]
        first_done = bool(ach[:, p1].any())
        later_objs = [a[0] for v, a in parsed[p1 + 1:] if v in ("grasp", "touch") and a]
        later_idx = [names.index(o) for o in later_objs if o in names]
        later_grasped_any = [bool(grasped[:, i].any()) for i in later_idx]
        early = False
        if later_idx:
            first_done_t = int(np.argmax(ach[:, p1])) if first_done else len(rows)
            early = any(bool(grasped[:first_done_t, i].any()) for i in later_idx)
        flags["step_transition"] = bool((first_done and later_idx and not any(later_grasped_any)) or early)
        ev.update(first_step_done=first_done, later_stage_object_grasped=later_grasped_any, later_grasped_before_first=early)

    if 0 <= blocking < len(parsed):
        verb, args = parsed[blocking]
        obj = args[0] if args else None
        oi = names.index(obj) if obj in names else None
        if oi is not None and verb in ("grasp", "touch", "place"):
            d = np.linalg.norm(eef - obj_pos[:, oi], axis=1)
            closed_near = closed_cmd & (d <= attempt_radius_m)
            attempts = _runs(closed_near & ~grasped[:, oi], min_grasp_steps)
            slips = [r for r in grasp_runs.get(obj, []) if r[1] < len(rows) and closed_cmd[min(r[1], len(rows) - 1)]]
            ev.update(failed_grasp_attempts=len(attempts), slips=len(slips), target_object=obj)
            if verb in ("grasp", "touch"):
                flags["grasp_failure"] = bool(attempts or slips)
            elif verb == "place" and len(args) >= 2:
                runs = grasp_runs.get(obj, [])
                if runs and runs[-1][1] >= len(rows):
                    ev["still_holding_at_end"] = True
                elif runs:
                    t_rel = runs[-1][1]
                    if closed_cmd[t_rel]:
                        flags["grasp_failure"] = True  # lost the object while the close command was active
                    elif args[1] in targets:
                        ti = targets.index(args[1])
                        dist = float(np.linalg.norm(obj_pos[t_rel, oi, :2] - tpos[t_rel, ti, :2]))
                        ev["release_xy_distance_to_target_m"] = dist
                        flags["place_inaccuracy" if dist <= near_m else "wrong_place"] = True

    init_pos = obj_pos[0]
    knocked = []
    for i, n in enumerate(names):
        if n in stage_objs:
            continue
        dxy = np.linalg.norm(obj_pos[:, i, :2] - init_pos[i, :2], axis=1).max()
        dz = (init_pos[i, 2] - obj_pos[:, i, 2]).max()
        if dxy > knock_xy_m or dz > knock_drop_m:
            knocked.append(n)
    flags["knocked_objects"] = bool(knocked)
    ev["knocked"] = knocked

    timeout = bool(meta.get("timeout", not meta.get("success", False)))
    tail = eef[-stall_window:]
    motion = float(np.linalg.norm(tail.max(0) - tail.min(0))) if len(tail) else 0.0
    no_contact = not bool(contact.any())
    flags["stall_timeout"] = bool(timeout and (no_contact or motion < stall_motion_m))
    ev.update(any_object_contact=not no_contact, tail_eef_motion_m=motion, timeout=timeout)

    primary = next((c for c in FAILURE_CATEGORIES[:-1] if flags[c]), "other")
    flags["other"] = primary == "other"
    return dict(primary=primary, flags=flags, evidence=ev)


def failure_taxonomy(trials: Iterable[Tuple[dict, Optional[dict]]], **kw) -> dict:
    counts: Counter = Counter()
    flag_counts: Counter = Counter()
    per_task: Dict[str, Counter] = defaultdict(Counter)
    examples: Dict[str, List[str]] = defaultdict(list)
    n_fail = n = 0
    for meta, arrays in trials:
        if meta.get("status") != "ok":
            continue
        n += 1
        if meta.get("success"):
            continue
        n_fail += 1
        if arrays is None:
            counts["no_log"] += 1
            continue
        res = classify_failure(meta, arrays, **kw)
        counts[res["primary"]] += 1
        per_task[meta.get("task_uid", "?")][res["primary"]] += 1
        for k, v in res["flags"].items():
            flag_counts[k] += int(bool(v))
        if len(examples[res["primary"]]) < 3:
            examples[res["primary"]].append(meta.get("trial_id", "?"))
    return dict(trials=n, failures=n_fail, primary=dict(counts), flags=dict(flag_counts),
                per_task={k: dict(v) for k, v in per_task.items()}, examples=dict(examples))


# ----------------------------------------------------------------------------
# E0.4 attention statistics
# ----------------------------------------------------------------------------


def _progress_at(arrays: dict, stages: Sequence[str], steps: np.ndarray) -> np.ndarray:
    rows = policy_rows(arrays)
    t = np.asarray(arrays["t"])[rows]
    sv = np.asarray(arrays["stage_values"])[rows]
    nu = next_unsatisfied(stage_achievement(sv, transient_flags(stages)))
    # a policy call at pred step s sees the state after action s-1 (row with t == s-1)
    pos = np.clip(np.searchsorted(t, steps, side="left") - 1, 0, len(t) - 1)
    return nu[pos]


def trial_attention_stats(meta: dict, arrays: dict) -> Optional[dict]:
    if arrays is None or "attn_chunks" not in arrays or len(arrays["attn_chunks"]) == 0:
        return None
    a = np.asarray(arrays["attn_chunks"], dtype=np.float64)
    steps = np.asarray(arrays["attn_t"])
    n = a.shape[1]
    tr = meta.get("transform") or {}
    src = np.asarray(tr.get("source_chunks", np.arange(n)))[:n]
    argmax = a.argmax(axis=1)
    argmax_src = src[argmax] if len(src) == n else argmax
    out = dict(trial_id=meta.get("trial_id"), success=bool(meta.get("success")), n_calls=int(len(a)),
               n_chunks=int(n), condition=meta.get("condition"))
    em = meta.get("prompt_event_mask")
    if em is not None and len(em) == n:
        emask = np.asarray(em, bool)
        frac = event_mass_fraction(a, emask)
        out.update(event_mass=float(np.nanmean(frac)), event_chunk_fraction=float(emask.mean()))
    if "attn_sink" in arrays:
        out["sink_mass"] = float(np.mean(arrays["attn_sink"]))
    stages = meta.get("stages") or []
    sec = steps / 20.0
    out["spearman_argmax_time"] = st.spearman(argmax, sec)
    out["slope_argmax_per_s"] = st.slope(sec, argmax)
    out["slope_argmax_source_per_s"] = st.slope(sec, argmax_src)
    if stages and "stage_values" in arrays:
        prog = _progress_at(arrays, stages, steps)
        out["spearman_argmax_progress"] = st.spearman(argmax, prog)
        out["spearman_argmax_source_progress"] = st.spearman(argmax_src, prog)
        segs = (meta.get("prompt_oracle") or {}).get("stage_segments_chunks")
        if segs:
            out["stage_segment_hit_rate"] = float(np.mean([
                segs[min(int(k), len(segs) - 1)][0] - 1 <= int(c) <= segs[min(int(k), len(segs) - 1)][1] + 1
                for c, k in zip(argmax_src, prog) if int(k) < len(segs)] or [np.nan]))
    return out


def attention_statistics(trials: Iterable[Tuple[dict, Optional[dict]]], *, n_boot: int = 5000, seed: int = 0) -> dict:
    rows = [r for r in (trial_attention_stats(m, a) for m, a in trials if m.get("status") == "ok") if r]
    if not rows:
        return dict(n_trials=0)
    out: dict = dict(n_trials=len(rows))
    succ = [r for r in rows if r["success"]]
    fail = [r for r in rows if not r["success"]]
    if any("event_mass" in r for r in rows):
        out["event_mass_success_minus_failure"] = st.unpaired_bootstrap_diff(
            [r["event_mass"] for r in fail if "event_mass" in r], [r["event_mass"] for r in succ if "event_mass" in r],
            n_boot=n_boot, seed=seed)
        out["event_mass_mean"] = float(np.nanmean([r["event_mass"] for r in rows if "event_mass" in r]))
        out["event_chunk_fraction_mean"] = float(np.nanmean([r["event_chunk_fraction"] for r in rows if "event_chunk_fraction" in r]))
    for key in ("spearman_argmax_time", "spearman_argmax_progress", "spearman_argmax_source_progress",
                "slope_argmax_per_s", "slope_argmax_source_per_s", "sink_mass", "stage_segment_hit_rate"):
        vals = [r[key] for r in rows if key in r and np.isfinite(r[key])]
        if vals:
            out[key] = st.bootstrap_mean_ci(vals, n_boot=n_boot, seed=seed)
    out["per_trial"] = rows
    return out


def index_vs_content(clean: dict, warped: dict, speed: float) -> dict:
    """Compare argmax slopes of a warped run with the clean run. Index-following predicts the warped run's
    argmax (output chunk) slope ~= clean slope; content-following predicts argmax_source slope ~= clean slope
    (i.e. output slope ~= clean slope / speed for a global speed factor)."""
    c = clean.get("slope_argmax_per_s", {}).get("mean", np.nan)
    w_out = warped.get("slope_argmax_per_s", {}).get("mean", np.nan)
    w_src = warped.get("slope_argmax_source_per_s", {}).get("mean", np.nan)
    return dict(clean_slope=c, warped_output_slope=w_out, warped_source_slope=w_src, speed=speed,
                index_following_error=abs(w_out - c), content_following_error=abs(w_src - c),
                verdict="index" if abs(w_out - c) < abs(w_src - c) else "content")


# ----------------------------------------------------------------------------
# recovery: RSR, time to recovery, re-localization
# ----------------------------------------------------------------------------


def trial_relocalization(meta: dict, arrays: Optional[dict], *, window_steps: int = 40, tol: int = 1) -> Optional[dict]:
    pert = meta.get("perturbation") or {}
    if not pert.get("applied"):
        return None
    tau = int(pert["trigger_step"])
    stages = meta.get("stages") or []
    out = dict(trial_id=meta.get("trial_id"), kind=pert.get("kind"), success=bool(meta.get("success")),
               trigger_step=tau)
    if arrays is None:
        return out
    rows = policy_rows(arrays)
    t = np.asarray(arrays["t"])[rows]
    sv = np.asarray(arrays["stage_values"])[rows]
    ach = stage_achievement(sv, transient_flags(stages))
    k_pert = int(pert.get("stage_index", 0))
    after = np.flatnonzero((t > tau) & ach[:, k_pert])
    out["time_to_recovery_s"] = float((t[after[0]] - tau) / 20.0) if after.size else None
    segs = (meta.get("prompt_oracle") or {}).get("stage_segments_chunks")
    if "attn_chunks" not in arrays or not segs:
        return out
    a = np.asarray(arrays["attn_chunks"], dtype=np.float64)
    steps = np.asarray(arrays["attn_t"])
    n = a.shape[1]
    src = np.asarray((meta.get("transform") or {}).get("source_chunks", np.arange(n)))[:n]
    # the perturbation is applied before action tau; calls at pred step > tau observe the perturbed state
    sel = np.flatnonzero((steps > tau) & (steps <= tau + window_steps))
    if sel.size == 0:
        return out
    nu = next_unsatisfied(ach)
    pos = np.clip(np.searchsorted(t, steps[sel], side="left") - 1, 0, len(t) - 1)
    ks = nu[pos]
    am = src[a[sel].argmax(axis=1)] if len(src) == n else a[sel].argmax(axis=1)
    correct, wrong = [], []
    for c, k in zip(am, ks):
        if k >= len(segs):
            continue
        s0, s1 = segs[int(k)]
        ok = s0 - tol <= c <= s1 + tol
        in_other = any(lo <= c <= hi for j, (lo, hi) in enumerate(segs) if j != k)
        correct.append(ok)
        wrong.append((not ok) and in_other)
    if correct:
        out.update(relocalization_accuracy=float(np.mean(correct)), wrong_subgoal_rate=float(np.mean(wrong)),
                   n_calls=int(len(correct)))
    comp = (meta.get("prompt_oracle") or {}).get("stage_completion_steps")
    if comp and k_pert < len(comp) and comp[k_pert] is not None:
        ev_chunk = int(comp[k_pert]) // 20
        out["returns_to_event_chunk"] = bool(np.any(np.abs(am - ev_chunk) <= tol))
    return out


def recovery_statistics(trials: Iterable[Tuple[dict, Optional[dict]]], *, window_steps: int = 40, n_boot: int = 5000,
                        seed: int = 0) -> dict:
    triggered = applied = 0
    rows = []
    strata = []
    for meta, arrays in trials:
        if meta.get("status") != "ok":
            continue
        pert = meta.get("perturbation") or {}
        triggered += int(bool(pert.get("triggered")))
        r = trial_relocalization(meta, arrays, window_steps=window_steps)
        if r is None:
            continue
        applied += 1
        rows.append(r)
        strata.append(meta.get("task_uid"))
    out = dict(triggered=triggered, applied=applied)
    if rows:
        out["RSR"] = st.success_summary([r["success"] for r in rows], strata=strata, n_boot=n_boot, seed=seed)
        ttr = [r["time_to_recovery_s"] for r in rows if r.get("time_to_recovery_s") is not None]
        out["time_to_recovery_s"] = st.bootstrap_mean_ci(ttr, n_boot=n_boot, seed=seed) if ttr else None
        out["recovered_stage_fraction"] = float(len(ttr) / len(rows))
        for key in ("relocalization_accuracy", "wrong_subgoal_rate", "returns_to_event_chunk"):
            vals = [float(r[key]) for r in rows if r.get(key) is not None]
            if vals:
                out[key] = st.bootstrap_mean_ci(vals, n_boot=n_boot, seed=seed)
    out["per_trial"] = rows
    return out


# ----------------------------------------------------------------------------
# paired comparisons, rate-distortion, surgery, wrong-task
# ----------------------------------------------------------------------------

PAIR_KEYS = ("task_uid", "init_index", "prompt_episode_uid")


def ok_rows(trials) -> List[dict]:
    return [m for m, _ in trials if m.get("status") == "ok"]


def paired_comparison(ref: Sequence[dict], other: Sequence[dict], *, keys=PAIR_KEYS, n_boot: int = 10000, seed: int = 0) -> dict:
    pairs = st.match_pairs(ref, other, keys)
    a = [float(r["success"]) for r, _ in pairs]
    b = [float(o["success"]) for _, o in pairs]
    res = st.paired_bootstrap_diff(a, b, strata=[r["task_uid"] for r, _ in pairs], n_boot=n_boot, seed=seed)
    res["unmatched_ref"] = len(ref) - len(pairs)
    res["unmatched_other"] = len(other) - len(pairs)
    return res


def rate_distortion_table(runs: Dict[str, Sequence[dict]], *, n_boot: int = 10000, seed: int = 0) -> List[dict]:
    """runs: {label: ok trial metas}. Groups by (keep method, keep fraction) taken from each trial's transform
    record (keep transform) or KSP compiled keep (learned gate). Returns one row per group."""
    groups: Dict[Tuple[str, float], List[dict]] = defaultdict(list)
    for label, metas in runs.items():
        for m in metas:
            tr = m.get("transform") or {}
            if tr.get("transform") == "keep":
                key = (tr.get("method"), float(tr.get("fraction")))
                kept = float(tr.get("k", 0)) / max(float(tr.get("n_original_chunks", tr.get("n", 1))), 1.0)
            elif m.get("ksp_compiled") is not None:
                kc = m["ksp_compiled"]
                key = ("learned:" + label, float("nan"))
                kept = float(np.mean(kc["keep"])) if kc.get("keep") else float("nan")
            elif tr.get("transform") == "identity":
                key = ("full", 1.0)
                kept = 1.0
            else:
                continue
            groups[key].append(dict(success=float(m["success"]), kept=kept, task=m["task_uid"],
                                    recall=(m.get("keep_event_recall") or {}).get("recall")))
    rows = []
    for (method, frac), items in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), np.nan_to_num(kv[0][1], nan=-1))):
        s = st.success_summary([i["success"] for i in items], strata=[i["task"] for i in items], n_boot=n_boot, seed=seed)
        rec = [i["recall"] for i in items if i["recall"] is not None and np.isfinite(i["recall"])]
        rows.append(dict(method=method, keep_fraction=frac, kept_fraction_actual=float(np.nanmean([i["kept"] for i in items])),
                         success=s["mean"], lo=s["lo"], hi=s["hi"], trials=s["trials"],
                         event_recall=float(np.mean(rec)) if rec else None))
    return rows


def first_action_l2(arrays_a: Optional[dict], arrays_b: Optional[dict]) -> Optional[float]:
    if arrays_a is None or arrays_b is None or "first_action" not in arrays_a or "first_action" not in arrays_b:
        return None
    return float(np.linalg.norm(np.asarray(arrays_a["first_action"]) - np.asarray(arrays_b["first_action"]), axis=-1).mean())


def surgery_statistics(ref_trials, swap_trials, *, keys=PAIR_KEYS, n_boot: int = 5000, seed: int = 0) -> dict:
    """Behaviour change of a swap run relative to the unswapped (identity) run, paired by trial key:
    outcome flip rate, success difference, mean L2 of the first predicted action chunk; key-following =
    mean attention mass fraction on key-role chunks (and its excess over the key-chunk fraction)."""
    ref = {tuple(m.get(k) for k in keys): (m, a) for m, a in ref_trials if m.get("status") == "ok"}
    flips, l2s, a_s, b_s, strata, key_mass, key_frac = [], [], [], [], [], [], []
    for m, a in swap_trials:
        if m.get("status") != "ok":
            continue
        key = tuple(m.get(k) for k in keys)
        roles = (m.get("transform") or {}).get("roles")
        if a is not None and roles and "attn_chunks" in a and len(a["attn_chunks"]):
            att = np.asarray(a["attn_chunks"], float)
            rm = np.asarray([r == "key" for r in roles], bool)[: att.shape[1]]
            key_mass.append(float(np.nanmean(event_mass_fraction(att, rm))))
            key_frac.append(float(rm.mean()))
        if key not in ref:
            continue
        rm_, ra = ref[key]
        a_s.append(float(rm_["success"]))
        b_s.append(float(m["success"]))
        strata.append(m["task_uid"])
        flips.append(float(rm_["success"] != m["success"]))
        l2 = first_action_l2(ra, a)
        if l2 is not None:
            l2s.append(l2)
    out = dict(n_pairs=len(a_s))
    if a_s:
        out["success_diff"] = st.paired_bootstrap_diff(a_s, b_s, strata=strata, n_boot=n_boot, seed=seed)
        out["outcome_flip_rate"] = st.bootstrap_mean_ci(flips, n_boot=n_boot, seed=seed)
    if l2s:
        out["first_action_l2"] = st.bootstrap_mean_ci(l2s, n_boot=n_boot, seed=seed)
    if key_mass:
        out["key_attention_mass"] = st.bootstrap_mean_ci(key_mass, n_boot=n_boot, seed=seed)
        out["key_chunk_fraction"] = float(np.mean(key_frac))
        out["key_following_excess"] = float(np.mean(key_mass) - np.mean(key_frac))
    return out


def wrong_task_statistics(correct_trials, wrong_trials, *, n_boot: int = 5000, seed: int = 0) -> dict:
    """E0.5: success on the intended task, success on the prompt's task (its goal atoms evaluated in the
    intended scene; atoms over absent objects count as false), mean first-action-chunk L2 vs correct prompt."""
    ref = {(m.get("task_uid"), m.get("init_index")): (m, a) for m, a in correct_trials if m.get("status") == "ok"}
    intended, prompt_task, l2s = [], [], []
    for m, a in wrong_trials:
        if m.get("status") != "ok":
            continue
        intended.append(float(m["success"]))
        prompt_task.append(float(bool(m.get("prompt_task_goal_reached"))))
        r = ref.get((m.get("task_uid"), m.get("init_index")))
        if r is not None:
            l2 = first_action_l2(r[1], a)
            if l2 is not None:
                l2s.append(l2)
    return dict(n=len(intended),
                intended_success=st.bootstrap_mean_ci(intended, n_boot=n_boot, seed=seed),
                prompt_task_success=st.bootstrap_mean_ci(prompt_task, n_boot=n_boot, seed=seed),
                first_action_l2_vs_correct=st.bootstrap_mean_ci(l2s, n_boot=n_boot, seed=seed) if l2s else None)
