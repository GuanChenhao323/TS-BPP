#!/usr/bin/env python3
"""Offline analysis of tools/ksp/eval_run.py outputs (pure numpy; runs anywhere).

Subcommands (each writes JSON to --out or stdout):
  summary        RUN...                       success + stratified bootstrap CI (applicable / strict)
  compare        --ref RUN --runs RUN...      paired success differences vs a reference condition
                                              (pairs = task_uid, init_index, prompt_episode_uid)
  taxonomy       RUN...                       E0.1 failure taxonomy from per-step logs
  attention      RUN... [--clean RUN --speed S]
                                              E0.4 transit-vs-event mass (success vs failure), argmax vs
                                              time / progress correlations, index-vs-content verdict
  recovery       RUN...                       E0.3 RSR, time to recovery, re-localization accuracy,
                                              wrong-subgoal rate, return to the relevant event chunk
  rd             RUN... [--csv F] [--plot F]  rate-distortion table: keep fraction vs success per method
  surgery        --ref RUN --swap RUN...      prompt-surgery behaviour change / key-following
  wrong-task     --correct RUN --wrong RUN    E0.5 wrong-task prompt statistics
  mi             RUN...                       MI(keep, event proximity) vs MI(keep, chunk index) for KSP
                                              learned keeps (or keep-transform masks)
  attention-scores RUN... --out F             BPP-attention top-K scores from clean rollout attention
  relocalize     RUN... [--sources ...]       v5 re-localization per source (belief b, prior-free q0, readout q,
                                              attention, offline_filter over the logged readout; KSP7:
                                              ksp7_belief, ksp7_prior, ksp7_window with done = miss): per-step
                                              accuracy, wrong-stage calls, pre/post-perturbation accuracy,
                                              time-to-relocalize (censored median)
  pace           RUN...                       v5 PACE-style failure taxonomy (wrong_stage / wrong_target /
                                              wrong_grasp / other) mapped from the E0.1 taxonomy + stage order
  crossover      --col LABEL RUN... [--col LABEL RUN...] [--ref LABEL] [--aliasing-filter stove] [--csv F]
                                              v5 crossover table: rows {clean, regression P1-P4, aliasing subset}
                                              x model columns; Wilson CIs, wrong-stage rate, re-localization,
                                              time-to-relocalize, paired differences vs --ref (KSP7 runs
                                              are columns like any other; re-localization via ksp7_belief)
  voc            RUN... [--sources belief prior] [--include-perturbed] [--exclude-done-calls]
                                              v7.2 value-order correlation: Spearman(E[key rank], time) per trial
                                              for the KSP7 belief / prior, mean with task-stratified CI
  key-swap       RUN... [--change-threshold 0.3]
                                              v7.2 key-swap sensitivity (eval_run --key-swap): first-chunk L2 /
                                              relative L2 / direction change, fraction changed >= threshold
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "implementation") not in sys.path:
    sys.path.insert(0, str(ROOT / "implementation"))

import numpy as np  # noqa: E402

from ksp.eval import analysis as an  # noqa: E402
from ksp.eval import attention as att  # noqa: E402
from ksp.eval import oracle_events as oe  # noqa: E402
from ksp.eval import stats as st  # noqa: E402


def load_many(paths):
    out = []
    for p in paths:
        out.extend(an.load_run(p))
    return out


def label_of(path):
    """Condition label from <run>/run.json or the first <run>/<shard>/run.json; else the directory name."""
    path = Path(path)
    cands = [path / "run.json"] + sorted(path.glob("*/run.json"))
    for run in cands:
        if run.is_file():
            return json.loads(run.read_text()).get("label", path.name)
    return path.name


def cmd_summary(a):
    res = {}
    for p in a.runs:
        trials = an.load_run(p)
        rows = [m for m, _ in trials]
        ok = [m for m in rows if m.get("status") == "ok"]
        res[label_of(p)] = dict(
            applicable=st.success_summary([m["success"] for m in ok], strata=[m["task_uid"] for m in ok], n_boot=a.n_boot),
            strict=st.success_summary([bool(m.get("success")) for m in rows], strata=[m["task_uid"] for m in rows], n_boot=a.n_boot),
            n_not_applicable=len(rows) - len(ok))
    return res


def cmd_compare(a):
    ref = an.ok_rows(an.load_run(a.ref))
    return {label_of(p): an.paired_comparison(ref, an.ok_rows(an.load_run(p)), n_boot=a.n_boot) for p in a.runs}


def cmd_taxonomy(a):
    return {label_of(p): an.failure_taxonomy(an.load_run(p)) for p in a.runs}


def cmd_attention(a):
    res = {label_of(p): an.attention_statistics(an.load_run(p), n_boot=a.n_boot) for p in a.runs}
    if a.clean:
        clean = an.attention_statistics(an.load_run(a.clean), n_boot=a.n_boot)
        res["_clean"] = {k: v for k, v in clean.items() if k != "per_trial"}
        for p in a.runs:
            res[label_of(p)]["index_vs_content"] = an.index_vs_content(clean, res[label_of(p)], a.speed)
    if not a.per_trial:
        for v in res.values():
            v.pop("per_trial", None)
    return res


def cmd_recovery(a):
    res = {label_of(p): an.recovery_statistics(an.load_run(p), window_steps=a.window_steps, n_boot=a.n_boot) for p in a.runs}
    if not a.per_trial:
        for v in res.values():
            v.pop("per_trial", None)
    return res


def cmd_rd(a):
    runs = {label_of(p): an.ok_rows(an.load_run(p)) for p in a.runs}
    rows = an.rate_distortion_table(runs, n_boot=a.n_boot)
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["method"])
            w.writeheader()
            w.writerows(rows)
    if a.plot and rows:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 4))
        for method in sorted({r["method"] for r in rows}):
            rs = sorted([r for r in rows if r["method"] == method], key=lambda r: r["kept_fraction_actual"])
            x = [r["kept_fraction_actual"] for r in rs]
            y = [r["success"] for r in rs]
            yerr = [[r["success"] - r["lo"] for r in rs], [r["hi"] - r["success"] for r in rs]]
            ax.errorbar(x, y, yerr=yerr, marker="o", capsize=3, label=method)
        ax.set_xlabel("kept prompt-token fraction")
        ax.set_ylabel("held-out success")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(a.plot, dpi=150)
    return rows


def cmd_surgery(a):
    ref = an.load_run(a.ref)
    return {label_of(p): an.surgery_statistics(ref, an.load_run(p), n_boot=a.n_boot) for p in a.swap}


def cmd_wrong(a):
    return an.wrong_task_statistics(an.load_run(a.correct), an.load_run(a.wrong), n_boot=a.n_boot)


def cmd_mi(a):
    keeps, events, seen = [], [], set()
    for meta, _ in load_many(a.runs):
        if meta.get("status") != "ok":
            continue
        ep = meta.get("prompt_episode_uid")
        orc = meta.get("prompt_oracle") or {}
        ev = orc.get(a.events)
        if ep in seen or ev is None:
            continue
        kc = meta.get("ksp_compiled") or {}
        tr = meta.get("transform") or {}
        if kc.get("keep"):
            keep = np.asarray(kc["keep"], bool)
        elif tr.get("transform") == "keep":
            keep = np.zeros(int(tr["n_original_chunks"]), bool)
            keep[np.asarray(tr["kept_chunks"], int)] = True
        else:
            continue
        seen.add(ep)
        keeps.append(keep)
        events.append(ev)
    if not keeps:
        return dict(error="no keep masks with oracle events found")
    res = oe.mi_keep_event_vs_index(keeps, events, index_mode=a.index_mode, n_perm=a.n_perm)
    recalls = [oe.event_recall(k, [c * 20 for c in e]) for k, e in zip(keeps, events)]
    res["event_recall_mean"] = float(np.nanmean([r["recall"] for r in recalls]))
    res["kept_fraction_mean"] = float(np.mean([k.mean() for k in keeps]))
    res["n_prompts"] = len(keeps)
    return res


def cmd_attention_scores(a):
    per_ep = {}
    for meta, arrays in load_many(a.runs):
        if meta.get("status") != "ok" or arrays is None or "attn_chunks" not in arrays:
            continue
        tr = meta.get("transform") or {}
        if tr.get("transform") != "identity" or meta.get("wrong_task_prompt"):
            continue
        per_ep.setdefault(meta["prompt_episode_uid"], []).append(np.asarray(arrays["attn_chunks"], float))
    scores = {ep: att.per_chunk_scores(rows).tolist() for ep, rows in per_ep.items()}
    return dict(schema="ksp-bpp-attention-scores-1", source="rollouts", runs=[str(p) for p in a.runs],
                scores=scores, n_rollouts={ep: len(r) for ep, r in per_ep.items()})


def _kv(items):
    out = {}
    for item in items or []:
        k, v = item.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def unique_labels(paths):
    """Condition labels; runs of different models share labels (e.g. 'clean'), so repeated labels become
    'label@<run directory name>'."""
    labels = [label_of(p) for p in paths]
    return [f"{l}@{Path(p).name}" if labels.count(l) > 1 else l for l, p in zip(labels, paths)]


def cmd_relocalize(a):
    kw = dict(sources=a.sources, tol=a.tol, window_steps=a.window_steps, sustain=a.sustain,
              offline_params=_kv(a.offline_param), n_boot=a.n_boot, keep_per_trial=a.per_trial)
    return {lab: an.relocalization_statistics(an.iter_run(p), **kw) for lab, p in zip(unique_labels(a.runs), a.runs)}


def cmd_voc(a):
    return {lab: an.voc_statistics(an.iter_run(p), sources=a.sources, clean_only=not a.include_perturbed,
                                   exclude_done_calls=a.exclude_done_calls, n_boot=a.n_boot, keep_per_trial=a.per_trial)
            for lab, p in zip(unique_labels(a.runs), a.runs)}


def cmd_key_swap(a):
    return {lab: an.key_swap_statistics(an.iter_run(p), change_threshold=a.change_threshold, n_boot=a.n_boot)
            for lab, p in zip(unique_labels(a.runs), a.runs)}


def cmd_pace(a):
    return {lab: an.pace_taxonomy(an.iter_run(p)) for lab, p in zip(unique_labels(a.runs), a.runs)}


def cmd_crossover(a):
    columns = {}
    for spec in a.col:
        if len(spec) < 2:
            raise SystemExit("--col needs LABEL RUN [RUN...]")
        label, runs = spec[0], spec[1:]
        recs = columns.setdefault(label, [])
        for p in runs:
            for meta, arrays in an.iter_run(p):
                recs.append(an.trial_record(meta, arrays, reloc_sources=a.reloc_sources, tol=a.tol,
                                            window_steps=a.window_steps, sustain=a.sustain,
                                            offline_params=_kv(a.offline_param)))
    table = an.crossover_table(columns, ref=a.ref, n_boot=a.n_boot, aliasing_filter=a.aliasing_filter,
                               aliasing_perturbations=a.aliasing_perturbations, regression_kinds=a.regression_kinds,
                               regression_applied_only=not a.include_not_applied, per_kind_rows=not a.no_per_kind_rows)
    if a.csv:
        flat = an.crossover_flat_rows(table)
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(flat[0].keys()) if flat else ["row"])
            w.writeheader()
            w.writerows(flat)
    return table


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--n-boot", type=int, default=10000)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summary"); s.add_argument("runs", nargs="+")
    s = sub.add_parser("compare"); s.add_argument("--ref", required=True); s.add_argument("--runs", nargs="+", required=True)
    s = sub.add_parser("taxonomy"); s.add_argument("runs", nargs="+")
    s = sub.add_parser("attention"); s.add_argument("runs", nargs="+"); s.add_argument("--clean")
    s.add_argument("--speed", type=float, default=1.0); s.add_argument("--per-trial", action="store_true")
    s = sub.add_parser("recovery"); s.add_argument("runs", nargs="+"); s.add_argument("--window-steps", type=int, default=40)
    s.add_argument("--per-trial", action="store_true")
    s = sub.add_parser("rd"); s.add_argument("runs", nargs="+"); s.add_argument("--csv"); s.add_argument("--plot")
    s = sub.add_parser("surgery"); s.add_argument("--ref", required=True); s.add_argument("--swap", nargs="+", required=True)
    s = sub.add_parser("wrong-task"); s.add_argument("--correct", required=True); s.add_argument("--wrong", required=True)
    s = sub.add_parser("mi"); s.add_argument("runs", nargs="+")
    s.add_argument("--events", default="event_chunks", choices=("event_chunks", "gripper_event_chunks"))
    s.add_argument("--index-mode", default="absolute", choices=("absolute", "relative")); s.add_argument("--n-perm", type=int, default=500)
    s = sub.add_parser("attention-scores"); s.add_argument("runs", nargs="+")
    srcs = sorted(an.RELOC_SOURCES)
    for name in ("relocalize", "crossover"):
        s = sub.add_parser(name)
        if name == "relocalize":
            s.add_argument("runs", nargs="+")
            s.add_argument("--sources", nargs="+", default=list(an.DEFAULT_RELOC_SOURCES), choices=srcs)
            s.add_argument("--per-trial", action="store_true")
        else:
            s.add_argument("--col", nargs="+", action="append", required=True, metavar="LABEL_THEN_RUNS",
                           help="model column: LABEL RUN [RUN...] (all of that model's runs: clean, P1-P4, aliasing)")
            s.add_argument("--ref", help="reference column for paired differences")
            s.add_argument("--reloc-sources", nargs="+", default=list(an.RELOC_PREFERENCE), choices=srcs,
                           help="first available source per trial is used for re-localization")
            s.add_argument("--aliasing-filter", nargs="*", default=["stove"],
                           help="aliasing row = tasks whose stem contains one of these (default: stove)")
            s.add_argument("--aliasing-perturbations", nargs="*", default=["P4"])
            s.add_argument("--regression-kinds", nargs="+", default=["P1", "P2", "P3", "P4"])
            s.add_argument("--include-not-applied", action="store_true",
                           help="regression rows include perturbed trials whose perturbation never fired")
            s.add_argument("--no-per-kind-rows", action="store_true")
            s.add_argument("--csv")
        s.add_argument("--tol", type=int, default=1)
        s.add_argument("--window-steps", type=int, default=40)
        s.add_argument("--sustain", type=int, default=1, help="consecutive correct calls that end time-to-relocalize")
        s.add_argument("--offline-param", action="append", default=[],
                       help="key=value filter parameters for the offline_filter source (p_stay, p_1, p_2, eps, kappa)")
    s = sub.add_parser("pace"); s.add_argument("runs", nargs="+")
    s = sub.add_parser("voc"); s.add_argument("runs", nargs="+")
    s.add_argument("--sources", nargs="+", default=list(an.VOC_SOURCES), choices=list(an.VOC_SOURCES))
    s.add_argument("--include-perturbed", action="store_true", help="also perturbed trials (default: clean only)")
    s.add_argument("--exclude-done-calls", action="store_true", help="drop calls whose argmax is the done state")
    s.add_argument("--per-trial", action="store_true")
    s = sub.add_parser("key-swap"); s.add_argument("runs", nargs="+")
    s.add_argument("--change-threshold", type=float, default=0.3, help="relative L2 change counted as 'changed'")
    a = ap.parse_args(argv)
    fn = dict(summary=cmd_summary, compare=cmd_compare, taxonomy=cmd_taxonomy, attention=cmd_attention,
              recovery=cmd_recovery, rd=cmd_rd, surgery=cmd_surgery, **{"wrong-task": cmd_wrong}, mi=cmd_mi,
              **{"attention-scores": cmd_attention_scores}, relocalize=cmd_relocalize, pace=cmd_pace,
              crossover=cmd_crossover, voc=cmd_voc, **{"key-swap": cmd_key_swap})[a.cmd]
    res = fn(a)
    text = json.dumps(res, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
