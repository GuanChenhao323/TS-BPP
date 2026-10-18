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
Key-belief arrays (KSP v5 belief models, every call): belief_t (C,), belief_b / belief_q0 (C,n) float16 over
output prompt chunks (0 on dropped chunks), belief_argmax_key / belief_q0_argmax_key (C,), belief_entropy (C,).
KSP7 trace arrays (--policy-kind ksp7, every call; attention.summarize_ksp7_calls): ksp7_t, ksp7_K,
ksp7_{belief,prior,window} (C,n) + _done (C,) + _argmax_key/_argmax_chunk, ksp7_{belief,prior}_entropy/_erank,
ksp7_match (C,n), ksp7_ego_fraction (C,n,2) (stage 2); key_swap_first_action (16,10) with --key-swap.

v5 additions: re-localization of any per-chunk source (attention / readout q / belief b / prior-free q0 /
offline filter over the logged readout) incl. time-to-relocalize after a perturbation, the PACE-style failure
taxonomy (wrong_stage / wrong_target / wrong_grasp / other) and the crossover table builder.
v7.2 additions: KSP7 belief / prior / window re-localization sources (done state = miss), VOC (value-order
correlation of the expected key rank with time) and key-swap action-change statistics.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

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


def iter_run(run_dir) -> Iterator[Tuple[dict, Optional[dict]]]:
    """Lazily yield (meta, arrays_or_None) for every trial JSON under <run>/trials/ (or <run>/<shard>/trials/)."""
    paths = [p for d in trial_dirs(run_dir) for p in sorted(d.rglob("*.json"))]
    for path in paths:
        meta = json.loads(path.read_text())
        npz = path.with_suffix(".npz")
        arrays = dict(np.load(npz, allow_pickle=False)) if npz.is_file() else None
        yield meta, arrays


def load_run(run_dir) -> List[Tuple[dict, Optional[dict]]]:
    """[(meta, arrays_or_None)] for every trial JSON under <run>/trials/ (or <run>/<shard>/trials/)."""
    return list(iter_run(run_dir))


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
    # v7.6 r3 §7.1: per-task paired table (single training seed -> report per-task consistency, not only the mean)
    per: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    for (r, _), x, y in zip(pairs, a, b):
        per[str(r["task_uid"])].append((x, y))
    table = {t: dict(n=len(v), ref=float(np.mean([x for x, _ in v])), other=float(np.mean([y for _, y in v])),
                     diff=float(np.mean([y - x for x, y in v]))) for t, v in sorted(per.items())}
    res["per_task"] = table
    res["tasks_improved"] = sum(1 for v in table.values() if v["diff"] > 0)
    res["tasks_worse"] = sum(1 for v in table.values() if v["diff"] < 0)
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


# ----------------------------------------------------------------------------
# v5: re-localization of readout q / belief b, time-to-relocalize
# ----------------------------------------------------------------------------

# source -> (per-call chunk array key, per-call policy step key) in the trial npz
RELOC_SOURCES: Dict[str, Tuple[str, str]] = {
    "attention": ("attn_chunks", "attn_t"),          # BPP / KSP last-layer cross-attention (--log-attention)
    "readout": ("ksp_readout_chunks", "attn_t"),     # KSP K-way readout q of the real pass (--log-attention)
    "belief": ("belief_b", "belief_t"),              # filtered key belief b_t (belief models)
    "q0": ("belief_q0", "belief_t"),                 # prior-free readout q0_t feeding the filter (belief models)
    "offline_filter": ("ksp_readout_chunks", "attn_t"),  # forward filter run offline over the logged readout
    "ksp7_belief": ("ksp7_belief", "ksp7_t"),        # KSP7 filtered belief b_t over kept keys (+ done, separate)
    "ksp7_prior": ("ksp7_prior", "ksp7_t"),          # KSP7 cumulative-link prior p_t (filter input)
    "ksp7_window": ("ksp7_window", "ksp7_t"),        # KSP7 read window w~_t
    "ksp8_pending": ("ksp8_progress", "ksp8_t"),     # v8: pending effect key round(j) -> its event chunk (§K.5a)
}
# sources with a separate "done" state (K + 1-th): a call whose argmax is done counts as a miss while the task is
# unfinished (never a hit, never a wrong-stage call)
RELOC_DONE: Dict[str, str] = {"ksp7_belief": "ksp7_belief_done", "ksp7_prior": "ksp7_prior_done",
                              "ksp7_window": "ksp7_window_done"}
DEFAULT_RELOC_SOURCES = ("belief", "q0", "readout", "attention", "ksp7_belief", "ksp7_prior", "ksp8_pending")


def ksp8_pending_series(meta: dict, arrays: dict, chunk: int = 20):
    """v8: per call the pending effect key k = round(j) (j = logged progress; k = n means done) as a one-hot over
    the transformed prompt's chunks at the key's EVENT step (ksp7_prompt.effect.event_steps, full-rate steps of the
    transformed prompt), so call_stage_hits maps it through transform.source_chunks to the oracle stage segments like
    every other source. -> (chunks (C, n_chunks), done (C,)) or None."""
    if "ksp8_progress" not in arrays or len(arrays["ksp8_progress"]) == 0:
        return None
    ev = ((meta.get("ksp7_prompt") or {}).get("effect") or {}).get("event_steps")
    if not ev:                                     # v8.2: the keys are compiled by the model (trial ksp_compiled)
        ev = (meta.get("ksp_compiled") or {}).get("key_steps")
    src = (meta.get("transform") or {}).get("source_chunks")
    if not ev or src is None:
        return None
    n, n_chunks = len(ev), len(src)
    j = np.asarray(arrays["ksp8_progress"], dtype=np.float64).reshape(-1)
    k = np.clip(np.floor(np.nan_to_num(j, nan=0.0) + 0.5).astype(np.int64), 0, n)
    out = np.zeros((len(j), n_chunks), dtype=np.float64)
    done = (k >= n).astype(np.float64)
    for c in np.flatnonzero(k < n):
        out[c, min(int(ev[k[c]]) // chunk, n_chunks - 1)] = 1.0
    return out, done


def offline_belief_chunks(readout_chunks: np.ndarray, kept_indices: Sequence[int], params: Optional[dict] = None) -> np.ndarray:
    """Training-free belief (design v5 W2 gate 'filter only, w not trained'): run ksp.model.key_belief's forward
    filter over the logged per-call readout (C, n) restricted to kept keys; returns b mapped to chunks (C, n).
    Exact for an untrained/zero w (the belief then does not change the decoder pass that produced the readout);
    note the logged readout averages all query rows while the encoder's q0 uses the 10 BPP rows."""
    from ksp.model.key_belief import KeyBeliefFilter
    r = np.asarray(readout_chunks, dtype=np.float64)
    kept = np.asarray(kept_indices, dtype=np.int64)
    out = np.zeros_like(r)
    if r.ndim != 2 or len(kept) == 0:
        return out
    filt = KeyBeliefFilter(len(kept), dict(params or {}))
    filt.reset(1)
    for c in range(len(r)):
        out[c, kept] = filt.step(r[c, kept][None])[0]
    return out


def _source_series(meta: dict, arrays: dict, source: str, offline_params: Optional[dict] = None):
    if source not in RELOC_SOURCES:
        raise ValueError(f"unknown re-localization source {source}; known {sorted(RELOC_SOURCES)}")
    ck, tk = RELOC_SOURCES[source]
    if ck not in arrays or tk not in arrays or len(arrays[ck]) == 0:
        return None
    if source == "ksp8_pending":
        ser = ksp8_pending_series(meta, arrays)
        if ser is None:
            return None
        return ser[0], np.asarray(arrays[tk], dtype=np.int64), ser[1]
    chunks = np.asarray(arrays[ck], dtype=np.float64)
    steps = np.asarray(arrays[tk], dtype=np.int64)
    if source == "offline_filter":
        kept = (meta.get("ksp_compiled") or {}).get("kept_indices")
        if kept is None:
            return None
        chunks = offline_belief_chunks(chunks, kept, offline_params)
    dk = RELOC_DONE.get(source)
    done = np.asarray(arrays[dk], dtype=np.float64) if dk is not None and dk in arrays else None
    return chunks, steps, done


def call_stage_hits(meta: dict, arrays: dict, chunks: np.ndarray, steps: np.ndarray, *, tol: int = 1,
                    done: Optional[np.ndarray] = None) -> Optional[dict]:
    """Per policy call: argmax output chunk -> source (identity) chunk, oracle next-unsatisfied stage at the call
    (state after action step-1, as in :func:`trial_relocalization`), hit = source chunk inside that stage's prompt
    segment [s0 - tol, s1 + tol] (prompt_oracle.stage_segments_chunks; the readout re-localization rule of
    E0.3), wrong = not hit but inside another stage's segment. Calls with all-NaN/zero rows or a completed task
    (stage >= #segments) are invalid. ``done`` (C,) = mass of a separate done state (KSP7): calls where it is the
    argmax are valid misses (``done_argmax``). Returns arrays (C,) or None when stages/segments are missing."""
    stages = meta.get("stages") or []
    segs = (meta.get("prompt_oracle") or {}).get("stage_segments_chunks")
    if not stages or not segs or "stage_values" not in arrays:
        return None
    rows = policy_rows(arrays)
    if len(rows) == 0:
        return None
    t = np.asarray(arrays["t"])[rows]
    ach = stage_achievement(np.asarray(arrays["stage_values"])[rows], transient_flags(stages))
    nu = next_unsatisfied(ach)
    a = np.asarray(chunks, dtype=np.float64)
    n = a.shape[1]
    src = np.asarray((meta.get("transform") or {}).get("source_chunks", np.arange(n)))[:n]
    finite = np.isfinite(a).all(axis=1) & (np.nan_to_num(a).sum(axis=1) > 0)
    am = np.nan_to_num(a, nan=-np.inf).argmax(axis=1)
    done_am = np.zeros(len(a), bool)
    if done is not None:
        d = np.asarray(done, dtype=np.float64).reshape(-1)
        if len(d) != len(a):
            raise ValueError("done must have one value per call")
        done_am = np.isfinite(d) & np.isfinite(a).all(axis=1) & (d > np.nan_to_num(a, nan=-np.inf).max(axis=1, initial=-np.inf))
        finite = finite | done_am
    am_src = src[am] if len(src) == n else am
    pos = np.clip(np.searchsorted(t, steps, side="left") - 1, 0, len(t) - 1)
    ks = nu[pos]
    hit = np.zeros(len(a), bool)
    wrong = np.zeros(len(a), bool)
    valid = finite & (ks < len(segs))
    for i in np.flatnonzero(valid & ~done_am):
        k, c = int(ks[i]), int(am_src[i])
        s0, s1 = segs[k]
        hit[i] = s0 - tol <= c <= s1 + tol
        wrong[i] = (not hit[i]) and any(lo <= c <= hi for j, (lo, hi) in enumerate(segs) if j != k)
    am_src = np.where(done_am, -1, am_src)
    return dict(steps=np.asarray(steps, np.int64), stage=ks.astype(np.int64), argmax_source_chunk=am_src.astype(np.int64),
                hit=hit, wrong=wrong, valid=valid, done_argmax=done_am)


def time_to_relocalize(steps: np.ndarray, hit: np.ndarray, valid: np.ndarray, trigger_step: int, *,
                       sustain: int = 1) -> Optional[int]:
    """Env (policy) steps from the perturbation trigger until the argmax is on the correct stage for `sustain`
    consecutive valid calls after the trigger (first call of the run counts); None = censored (never)."""
    sel = np.flatnonzero((np.asarray(steps) > int(trigger_step)) & np.asarray(valid, bool))
    h = np.asarray(hit, bool)[sel]
    sustain = max(1, int(sustain))
    for i in range(len(sel) - sustain + 1):
        if h[i:i + sustain].all():
            return int(steps[sel[i]] - int(trigger_step))
    return None


def trial_relocalization_sources(meta: dict, arrays: Optional[dict], *, sources: Sequence[str] = DEFAULT_RELOC_SOURCES,
                                 tol: int = 1, window_steps: int = 40, sustain: int = 1,
                                 offline_params: Optional[dict] = None) -> Optional[dict]:
    """Per-trial re-localization for every available source: per-step accuracy over all calls (valid calls with an
    unfinished oracle stage), wrong-stage-call rate, and for applied perturbations pre-trigger accuracy,
    post-trigger window accuracy (tau, tau + window_steps] and time-to-relocalize (censored -> None)."""
    if arrays is None:
        return None
    pert = meta.get("perturbation") or {}
    applied = bool(pert.get("applied"))
    tau = int(pert["trigger_step"]) if applied and pert.get("trigger_step") is not None else None
    out = dict(trial_id=meta.get("trial_id"), task_uid=meta.get("task_uid"), success=bool(meta.get("success")),
               condition=meta.get("condition"), perturbation=pert.get("kind") or "none", applied=applied,
               trigger_step=tau, sources={})
    for src in sources:
        ser = _source_series(meta, arrays, src, offline_params)
        if ser is None:
            continue
        h = call_stage_hits(meta, arrays, ser[0], ser[1], tol=tol, done=ser[2])
        if h is None:
            continue
        v = h["valid"]
        r = dict(n_calls=int(v.sum()), accuracy=float(h["hit"][v].mean()) if v.any() else None,
                 wrong_stage_rate=float(h["wrong"][v].mean()) if v.any() else None)
        if ser[2] is not None:
            r["done_argmax_rate"] = float(h["done_argmax"][v].mean()) if v.any() else None
        if tau is not None:
            pre = v & (h["steps"] <= tau)
            post = v & (h["steps"] > tau) & (h["steps"] <= tau + window_steps)
            r.update(pre_accuracy=float(h["hit"][pre].mean()) if pre.any() else None,
                     post_accuracy=float(h["hit"][post].mean()) if post.any() else None,
                     post_wrong_stage_rate=float(h["wrong"][post].mean()) if post.any() else None,
                     n_post_calls=int(post.sum()))
            ttr = time_to_relocalize(h["steps"], h["hit"], v, tau, sustain=sustain)
            r.update(time_to_relocalize_steps=ttr, ttr_censored=ttr is None)
        out["sources"][src] = r
    return out


def relocalization_statistics(trials: Iterable[Tuple[dict, Optional[dict]]], *, sources: Sequence[str] = DEFAULT_RELOC_SOURCES,
                              tol: int = 1, window_steps: int = 40, sustain: int = 1, offline_params: Optional[dict] = None,
                              n_boot: int = 5000, seed: int = 0, keep_per_trial: bool = False) -> dict:
    """Aggregate :func:`trial_relocalization_sources` per source: mean accuracies with task-stratified bootstrap
    CIs, accuracy on successful vs failed trials, post-minus-pre drop (paired over perturbed trials), median
    time-to-relocalize with censoring."""
    rows = []
    for meta, arrays in trials:
        if meta.get("status") != "ok":
            continue
        r = trial_relocalization_sources(meta, arrays, sources=sources, tol=tol, window_steps=window_steps,
                                         sustain=sustain, offline_params=offline_params)
        if r is not None and r["sources"]:
            rows.append(r)
    out: dict = dict(n_trials=len(rows), tol=tol, window_steps=window_steps, sustain=sustain, sources={})
    for src in sources:
        rs = [(r, r["sources"][src]) for r in rows if src in r["sources"]]
        if not rs:
            continue
        o: dict = dict(n_trials=len(rs))
        for key in ("accuracy", "wrong_stage_rate", "pre_accuracy", "post_accuracy", "post_wrong_stage_rate",
                    "done_argmax_rate"):
            vals = [(x[key], r["task_uid"]) for r, x in rs if x.get(key) is not None]
            if vals:
                o[key] = st.bootstrap_mean_ci([v for v, _ in vals], strata=[u for _, u in vals], n_boot=n_boot, seed=seed)
        for flag, name in ((True, "accuracy_success"), (False, "accuracy_failure")):
            vals = [x["accuracy"] for r, x in rs if r["success"] == flag and x.get("accuracy") is not None]
            if vals:
                o[name] = float(np.mean(vals))
        pp = [(x["pre_accuracy"], x["post_accuracy"], r["task_uid"]) for r, x in rs
              if x.get("pre_accuracy") is not None and x.get("post_accuracy") is not None]
        if pp:
            o["post_minus_pre"] = st.paired_bootstrap_diff([a for a, _, _ in pp], [b for _, b, _ in pp],
                                                           strata=[u for _, _, u in pp], n_boot=n_boot, seed=seed)
        tt = [x["time_to_relocalize_steps"] for r, x in rs if "time_to_relocalize_steps" in x]
        if tt:
            o["time_to_relocalize_steps"] = st.censored_median(tt)
        out["sources"][src] = o
    if keep_per_trial:
        out["per_trial"] = rows
    return out


# ----------------------------------------------------------------------------
# v5: PACE-style failure taxonomy
# ----------------------------------------------------------------------------

PACE_CATEGORIES = ("wrong_stage", "wrong_target", "wrong_grasp", "other")
# E0.1 rule-based category -> PACE category (the stage-order check below can additionally raise wrong_stage)
PACE_MAPPING = {
    "step_transition": "wrong_stage",   # Chain: later stage before the first persistent one / never moves on
    "wrong_object": "wrong_target",     # an object of no execution stage grasped
    "wrong_place": "wrong_target",      # released > near_m from the stage's place target
    "grasp_failure": "wrong_grasp",     # failed grasp attempt / slip at the correct stage and object
    "place_inaccuracy": "wrong_grasp",  # released near (<= near_m) but not on the target
    "knocked_objects": "wrong_grasp",   # low-level motion error while executing
    "stall_timeout": "other",
    "other": "other",
}


def _stage_main_object(parsed_stage) -> Optional[str]:
    verb, args = parsed_stage
    return args[0] if args else None


def stage_order_violations(meta: dict, arrays: dict, *, min_grasp_steps: int = 3) -> dict:
    """Grasp onsets that execute the wrong stage of the prompt sequence. At each grasp run (>= min_grasp_steps)
    of object o, with k = oracle next-unsatisfied stage on the step just before the onset:
      * correct    if o is the main object of stage k (grasp/place o / ...),
      * out_of_order if o is the main object of a LATER stage only (e.g. Chain: second step before the first),
      * repeat     if o is the main object only of EARLIER (already completed) stages (a completed stage redone;
                   after a P4 reversal the stage is unsatisfied again, so redoing it is correct).
    Objects of no stage are wrong targets (handled by classify_failure's wrong_object)."""
    stages = list(meta.get("stages") or [])
    names = list(meta.get("object_names") or [])
    rows = policy_rows(arrays)
    out = dict(out_of_order=[], repeat=[])
    if not stages or len(rows) == 0 or "grasped" not in arrays or "stage_values" not in arrays:
        return out
    parsed = [parse_stage(x) for x in stages]
    S = len(parsed)
    main = [_stage_main_object(p) for p in parsed]
    grasped = np.asarray(arrays["grasped"])[rows]
    nu = next_unsatisfied(stage_achievement(np.asarray(arrays["stage_values"])[rows], transient_flags(stages)))
    t = np.asarray(arrays["t"])[rows]
    for oi, o in enumerate(names):
        idxs = [j for j in range(S) if main[j] == o]
        if not idxs:
            continue
        for s0, _ in _runs(grasped[:, oi], min_grasp_steps):
            # stage BEFORE the onset: at the onset row the grasp already counts, so the next unsatisfied stage is
            # 'Place o' even for a regrasp of an already placed object (would hide repeats)
            k_prev = int(nu[max(s0 - 1, 0)])
            if k_prev < S and main[k_prev] == o:
                continue
            ev = dict(object=o, step=int(t[s0]), next_unsatisfied=k_prev)
            if any(j > k_prev for j in idxs):
                out["out_of_order"].append(ev)
            else:
                out["repeat"].append(ev)
    return out


def classify_failure_pace(meta: dict, arrays: dict, **kw) -> dict:
    """PACE-style category of a FAILED trial: wrong_stage > wrong_target > wrong_grasp > other.
    wrong_stage = E0.1 step_transition flag or a stage-order violation (out-of-order / repeated completed stage);
    wrong_target = wrong_object or wrong_place; wrong_grasp = grasp_failure, place_inaccuracy or knocked_objects
    (correct stage and target, low-level failure); other = stall_timeout / unexplained. See PACE_MAPPING."""
    base = classify_failure(meta, arrays, **kw)
    viol = stage_order_violations(meta, arrays, min_grasp_steps=kw.get("min_grasp_steps", 3))
    bf = base["flags"]
    flags = dict(wrong_stage=bool(bf.get("step_transition") or viol["out_of_order"] or viol["repeat"]),
                 wrong_target=bool(bf.get("wrong_object") or bf.get("wrong_place")),
                 wrong_grasp=bool(bf.get("grasp_failure") or bf.get("place_inaccuracy") or bf.get("knocked_objects")))
    primary = next((c for c in PACE_CATEGORIES[:-1] if flags[c]), "other")
    flags["other"] = primary == "other"
    return dict(primary=primary, flags=flags, base_primary=base["primary"], base_flags=bf,
                stage_order=viol, evidence=base["evidence"])


def pace_taxonomy(trials: Iterable[Tuple[dict, Optional[dict]]], **kw) -> dict:
    """PACE taxonomy counts; rates are per applicable trial (wrong_stage_rate = wrong-stage failures / trials)
    and per failure. Also the fraction of ALL trials (incl. successes) with a stage-order violation."""
    counts: Counter = Counter()
    per_task: Dict[str, Counter] = defaultdict(Counter)
    examples: Dict[str, List[str]] = defaultdict(list)
    n = n_fail = n_viol = n_logged = 0
    for meta, arrays in trials:
        if meta.get("status") != "ok":
            continue
        n += 1
        if arrays is not None:
            n_logged += 1
            v = stage_order_violations(meta, arrays)
            n_viol += int(bool(v["out_of_order"] or v["repeat"]))
        if meta.get("success"):
            continue
        n_fail += 1
        if arrays is None:
            counts["no_log"] += 1
            continue
        res = classify_failure_pace(meta, arrays, **kw)
        counts[res["primary"]] += 1
        per_task[meta.get("task_uid", "?")][res["primary"]] += 1
        if len(examples[res["primary"]]) < 3:
            examples[res["primary"]].append(meta.get("trial_id", "?"))
    rates = {c: (counts[c] / n if n else float("nan")) for c in PACE_CATEGORIES}
    per_failure = {c: (counts[c] / n_fail if n_fail else float("nan")) for c in PACE_CATEGORIES}
    return dict(trials=n, failures=n_fail, primary=dict(counts), rate_per_trial=rates, rate_per_failure=per_failure,
                wrong_stage_rate=rates["wrong_stage"],
                stage_order_violation_any_trial=(n_viol / n_logged) if n_logged else float("nan"),
                per_task={k: dict(v) for k, v in per_task.items()}, examples=dict(examples), mapping=PACE_MAPPING)


# ----------------------------------------------------------------------------
# v5: crossover table (rows = condition sets, columns = models)
# ----------------------------------------------------------------------------

RELOC_PREFERENCE = ("belief", "readout", "attention", "ksp7_belief")


def trial_stem(meta: dict) -> str:
    tid = str(meta.get("trial_id") or "")
    return tid.split("/")[0] if "/" in tid else str(meta.get("task_uid", ""))


def trial_record(meta: dict, arrays: Optional[dict], *, reloc_sources: Sequence[str] = RELOC_PREFERENCE, tol: int = 1,
                 window_steps: int = 40, sustain: int = 1, offline_params: Optional[dict] = None) -> dict:
    """Compact per-trial record for the crossover table (arrays can be dropped afterwards).
    Re-localization uses the first available source of `reloc_sources`."""
    pert = meta.get("perturbation") or {}
    rec = dict(task_uid=meta.get("task_uid"), init_index=meta.get("init_index"),
               prompt_episode_uid=meta.get("prompt_episode_uid"), stem=trial_stem(meta), status=meta.get("status"),
               condition=meta.get("condition"), success=bool(meta.get("success")),
               perturbation=pert.get("kind") or "none", applied=bool(pert.get("applied")),
               triggered=bool(pert.get("triggered")), pace=None, reloc_source=None, reloc_accuracy=None,
               reloc_post_accuracy=None, ttr_steps=None, ttr_censored=None)
    if meta.get("status") != "ok":
        return rec
    if not rec["success"] and arrays is not None:
        rec["pace"] = classify_failure_pace(meta, arrays)["primary"]
    r = trial_relocalization_sources(meta, arrays, sources=reloc_sources, tol=tol, window_steps=window_steps,
                                     sustain=sustain, offline_params=offline_params)
    if r is not None:
        for src in reloc_sources:
            x = r["sources"].get(src)
            if x is not None and x.get("accuracy") is not None:
                rec.update(reloc_source=src, reloc_accuracy=x["accuracy"], reloc_post_accuracy=x.get("post_accuracy"))
                if "time_to_relocalize_steps" in x:
                    rec.update(ttr_steps=x["time_to_relocalize_steps"], ttr_censored=x["ttr_censored"])
                break
    return rec


def crossover_row_sets(*, aliasing_filter: Sequence[str] = ("stove",), aliasing_perturbations: Sequence[str] = ("P4",),
                       regression_kinds: Sequence[str] = ("P1", "P2", "P3", "P4"), regression_applied_only: bool = True,
                       per_kind_rows: bool = True) -> List[Tuple[str, object]]:
    """[(row name, predicate(record) -> bool)]: clean (no perturbation, all tasks), regression (P1-P4 pooled, only
    trials whose perturbation was applied unless regression_applied_only=False), regression:Pk, aliasing (tasks whose
    stem/task uid contains a filter string; clean trials plus applied `aliasing_perturbations`)."""
    filt = tuple(aliasing_filter or ())

    def is_reg(r, kinds):
        return r["perturbation"] in kinds and (r["applied"] or not regression_applied_only)

    def is_alias(r):
        if not filt or not any(f in str(r["stem"]) or f in str(r["task_uid"]) for f in filt):
            return False
        return r["perturbation"] == "none" or (r["perturbation"] in aliasing_perturbations and r["applied"])
    rows: List[Tuple[str, object]] = [("clean", lambda r: r["perturbation"] == "none"),
                                      ("regression", lambda r: is_reg(r, tuple(regression_kinds)))]
    if per_kind_rows:
        for k in regression_kinds:
            rows.append((f"regression:{k}", (lambda kk: (lambda r: is_reg(r, (kk,))))(k)))
    rows.append(("aliasing", is_alias))
    return rows


CROSSOVER_PAIR_KEYS = ("task_uid", "init_index", "prompt_episode_uid", "perturbation")


def crossover_cell(records: Sequence[dict]) -> dict:
    n = len(records)
    k = sum(bool(r["success"]) for r in records)
    w = st.wilson_ci(k, n)
    pace = Counter(r["pace"] for r in records if not r["success"])
    unclassified = pace.pop(None, 0)
    rel = [r["reloc_accuracy"] for r in records if r.get("reloc_accuracy") is not None]
    post = [r["reloc_post_accuracy"] for r in records if r.get("reloc_post_accuracy") is not None]
    ttr = [r["ttr_steps"] for r in records if r.get("ttr_censored") is not None]
    return dict(trials=n, successes=k, success=w["rate"], success_lo=w["lo"], success_hi=w["hi"],
                wrong_stage_rate=(pace.get("wrong_stage", 0) / n) if n else float("nan"),
                pace=dict(pace), failures_unclassified=int(unclassified),
                relocalization_accuracy=float(np.mean(rel)) if rel else None, n_reloc=len(rel),
                reloc_sources=dict(Counter(r["reloc_source"] for r in records if r.get("reloc_source"))),
                post_perturbation_accuracy=float(np.mean(post)) if post else None,
                time_to_relocalize_steps=st.censored_median(ttr) if ttr else None)


def _paired_metric(ref: Sequence[dict], oth: Sequence[dict], fn, n_boot: int, seed: int) -> Optional[dict]:
    pairs = [(a, b) for a, b in st.match_pairs(ref, oth, CROSSOVER_PAIR_KEYS) if fn(a) is not None and fn(b) is not None]
    if not pairs:
        return None
    return st.paired_bootstrap_diff([float(fn(a)) for a, _ in pairs], [float(fn(b)) for _, b in pairs],
                                    strata=[a["task_uid"] for a, _ in pairs], n_boot=n_boot, seed=seed)


def crossover_table(columns: Dict[str, Sequence[dict]], *, ref: Optional[str] = None, n_boot: int = 10000, seed: int = 0,
                    **row_kw) -> dict:
    """columns: {model label: trial records (:func:`trial_record`) from all of that model's runs}.
    Cells: success with Wilson 95% CI, wrong-stage rate (PACE wrong_stage failures / trials), mean per-trial
    re-localization accuracy (+ post-perturbation window accuracy), censored median time-to-relocalize.
    Paired differences (column - ref, task-stratified bootstrap) over trials matched by
    (task_uid, init_index, prompt_episode_uid, perturbation): success, wrong-stage, re-localization accuracy.
    Duplicate trials within a column (same pair key) are counted once."""
    row_sets = crossover_row_sets(**row_kw)
    dedup: Dict[str, List[dict]] = {}
    duplicates: Dict[str, int] = {}
    for col, recs in columns.items():
        seen, keep = set(), []
        for r in recs:
            if r.get("status") != "ok":
                continue
            key = tuple(r.get(k) for k in CROSSOVER_PAIR_KEYS)
            if key in seen:
                continue
            seen.add(key)
            keep.append(r)
        dedup[col] = keep
        duplicates[col] = sum(1 for r in recs if r.get("status") == "ok") - len(keep)
    if ref is not None and ref not in dedup:
        raise ValueError(f"reference column {ref} not among {sorted(dedup)}")
    cells: Dict[str, Dict[str, dict]] = {}
    paired: Dict[str, Dict[str, dict]] = {}
    for row, pred in row_sets:
        cells[row] = {}
        sub = {col: [r for r in recs if pred(r)] for col, recs in dedup.items()}
        for col, recs in sub.items():
            cells[row][col] = crossover_cell(recs)
        if ref is not None:
            paired[row] = {}
            for col, recs in sub.items():
                if col == ref:
                    continue
                paired[row][col] = dict(
                    success=_paired_metric(sub[ref], recs, lambda r: float(r["success"]), n_boot, seed),
                    wrong_stage=_paired_metric(sub[ref], recs, lambda r: float(r.get("pace") == "wrong_stage"), n_boot, seed),
                    relocalization_accuracy=_paired_metric(sub[ref], recs, lambda r: r.get("reloc_accuracy"), n_boot, seed))
    return dict(rows=[r for r, _ in row_sets], columns=list(columns), reference=ref, cells=cells, paired=paired,
                duplicates_dropped=duplicates, pair_keys=list(CROSSOVER_PAIR_KEYS))


def crossover_flat_rows(table: dict) -> List[dict]:
    """CSV-friendly rows (one per row x column) of a crossover table."""
    out = []
    for row in table["rows"]:
        for col in table["columns"]:
            c = table["cells"][row][col]
            p = (table.get("paired") or {}).get(row, {}).get(col) or {}
            ttr = c.get("time_to_relocalize_steps") or {}
            out.append(dict(row=row, column=col, trials=c["trials"], success=c["success"], success_lo=c["success_lo"],
                            success_hi=c["success_hi"], wrong_stage_rate=c["wrong_stage_rate"],
                            relocalization_accuracy=c["relocalization_accuracy"],
                            post_perturbation_accuracy=c["post_perturbation_accuracy"],
                            ttr_median_steps=ttr.get("median"), ttr_censored_fraction=ttr.get("censored_fraction"),
                            d_success=(p.get("success") or {}).get("mean"), d_success_lo=(p.get("success") or {}).get("lo"),
                            d_success_hi=(p.get("success") or {}).get("hi"),
                            d_wrong_stage=(p.get("wrong_stage") or {}).get("mean"),
                            d_reloc=(p.get("relocalization_accuracy") or {}).get("mean")))
    return out


# ----------------------------------------------------------------------------
# KSP v7.2: value-order correlation (VOC) of the progress prior / belief, key-swap sensitivity
# ----------------------------------------------------------------------------

VOC_SOURCES = ("belief", "prior")


def trial_voc(meta: dict, arrays: Optional[dict], *, sources: Sequence[str] = VOC_SOURCES,
              exclude_done_calls: bool = False) -> Optional[dict]:
    """VOC (GVL, arXiv 2411.04549): Spearman correlation between the expected key rank E_d[rank] of the KSP7
    distribution d (prior p_t or belief b_t; keys rank 1..K, done = K + 1) at every policy call and the call's time
    (policy step; rank-equivalent to the call index). +1 = progress estimate increases monotonically over the
    rollout. Needs >= 3 calls with a non-constant estimate (else NaN). exclude_done_calls drops calls whose argmax
    is the done state."""
    if arrays is None or "ksp7_t" not in arrays:
        return None
    t = np.asarray(arrays["ksp7_t"], dtype=np.float64)
    out = dict(trial_id=meta.get("trial_id"), task_uid=meta.get("task_uid"), success=bool(meta.get("success")),
               perturbation=(meta.get("perturbation") or {}).get("kind") or "none", n_calls=int(len(t)), voc={})
    for src in sources:
        er = arrays.get(f"ksp7_{src}_erank")
        if er is None:
            continue
        er = np.asarray(er, dtype=np.float64)
        keep = np.isfinite(er)
        if exclude_done_calls and f"ksp7_{src}_argmax_key" in arrays and "ksp7_K" in arrays:
            keep &= np.asarray(arrays[f"ksp7_{src}_argmax_key"]) < np.asarray(arrays["ksp7_K"])
        out["voc"][src] = st.spearman(er[keep], t[keep]) if keep.sum() >= 3 else float("nan")
    return out


def voc_statistics(trials: Iterable[Tuple[dict, Optional[dict]]], *, sources: Sequence[str] = VOC_SOURCES,
                   clean_only: bool = True, exclude_done_calls: bool = False, n_boot: int = 5000, seed: int = 0,
                   keep_per_trial: bool = False) -> dict:
    """Mean per-trial VOC per source with a task-stratified bootstrap CI (NaN trials excluded and counted), split by
    success; clean_only keeps trials without a perturbation (spec §8: VOC of p and b_t on clean rollouts)."""
    rows = []
    for meta, arrays in trials:
        if meta.get("status") != "ok":
            continue
        if clean_only and (meta.get("perturbation") or {}).get("kind"):
            continue
        r = trial_voc(meta, arrays, sources=sources, exclude_done_calls=exclude_done_calls)
        if r is not None:
            rows.append(r)
    out: dict = dict(n_trials=len(rows), clean_only=clean_only, exclude_done_calls=exclude_done_calls, sources={})
    for src in sources:
        vals = [(r["voc"][src], r["task_uid"], r["success"]) for r in rows if src in r["voc"]]
        fin = [(v, u, s) for v, u, s in vals if np.isfinite(v)]
        o = dict(n_trials=len(vals), n_undefined=len(vals) - len(fin))
        if fin:
            o["voc"] = st.bootstrap_mean_ci([v for v, _, _ in fin], strata=[u for _, u, _ in fin], n_boot=n_boot, seed=seed)
            o["median"] = float(np.median([v for v, _, _ in fin]))
            for flag, name in ((True, "voc_success"), (False, "voc_failure")):
                sub = [v for v, _, s in fin if s == flag]
                if sub:
                    o[name] = float(np.mean(sub))
        out["sources"][src] = o
    if keep_per_trial:
        out["per_trial"] = rows
    return out


def key_swap_change(a_true: np.ndarray, a_swap: np.ndarray) -> dict:
    """Change of the first predicted action chunk (H, 10) raw [dpos3, rot6d6, gripper1] when the prompt is replaced by
    a different task's prompt (same observation, same diffusion noise):
        l2 = ||a_swap - a_true||_F, rel_l2 = l2 / ||a_true||_F, l2_pos = Frobenius over the xyz deltas,
        mean_step_l2 = mean over steps of the per-step L2, cos_dir / angle_deg = cosine / angle between the summed xyz
        displacements of the two chunks (direction change), gripper_flip_frac = fraction of steps whose gripper sign
        differs."""
    a = np.asarray(a_true, dtype=np.float64)
    b = np.asarray(a_swap, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] < 10:
        raise ValueError(f"expected two (H, 10) chunks, got {a.shape} / {b.shape}")
    d = b - a
    l2 = float(np.linalg.norm(d))
    na = float(np.linalg.norm(a))
    pa, pb = a[:, :3].sum(0), b[:, :3].sum(0)
    den = float(np.linalg.norm(pa) * np.linalg.norm(pb))
    cos = float(pa @ pb / den) if den > 1e-12 else float("nan")
    return dict(l2=l2, rel_l2=l2 / na if na > 1e-12 else float("nan"), l2_pos=float(np.linalg.norm(d[:, :3])),
                mean_step_l2=float(np.linalg.norm(d, axis=1).mean()), cos_dir=cos,
                angle_deg=float(np.degrees(np.arccos(np.clip(cos, -1, 1)))) if np.isfinite(cos) else float("nan"),
                gripper_flip_frac=float((np.sign(a[:, 9]) != np.sign(b[:, 9])).mean()))


def key_swap_statistics(trials: Iterable[Tuple[dict, Optional[dict]]], *, change_threshold: float = 0.3,
                        n_boot: int = 5000, seed: int = 0) -> dict:
    """Aggregate per-trial ``key_swap`` records (eval_run --key-swap): bootstrap means of every metric of
    :func:`key_swap_change` and the fraction of trials whose relative L2 change >= change_threshold (spec §8 kill
    criterion: < 30% change -> hard top-1 window). Trials are deduplicated per (task, init) env."""
    rows = []
    for meta, _ in trials:
        ks = meta.get("key_swap") or {}
        if meta.get("status") == "ok" and ks.get("metrics"):
            rows.append((meta, ks))
    out: dict = dict(n_trials=len(rows), change_threshold=change_threshold)
    if not rows:
        return out
    strata = [m.get("task_uid") for m, _ in rows]
    for key in ("l2", "rel_l2", "l2_pos", "mean_step_l2", "cos_dir", "angle_deg", "gripper_flip_frac"):
        vals = [(k["metrics"][key], u) for (m, k), u in zip(rows, strata) if np.isfinite(k["metrics"].get(key, np.nan))]
        if vals:
            out[key] = st.bootstrap_mean_ci([v for v, _ in vals], strata=[u for _, u in vals], n_boot=n_boot, seed=seed)
    rel = [k["metrics"]["rel_l2"] for _, k in rows if np.isfinite(k["metrics"].get("rel_l2", np.nan))]
    out["fraction_changed"] = float(np.mean([r >= change_threshold for r in rel])) if rel else None
    out["swap_tasks"] = dict(Counter(k.get("swap_task_uid") for _, k in rows))
    return out
