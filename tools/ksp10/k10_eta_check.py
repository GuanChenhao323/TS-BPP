"""G-a(eta) (v10 spec §15.4): pre-training check of the v10.1 ego layer (coord_scheme: ego_world) on the R1 low-data
Chain demos (training tasks). eta has no parameters, so no Stage 1 training is needed: the Stage 0 checkpoint is
loaded into the Stage 1 code path with --config (default ksp10_E_full; ksp10.workspace.warm_start_ksp10, exactly as
the training workspace), and the encoder's own ego functions are used (KSP10ObsEncoder._ego_lines = the ego block of
compile_prompt, _ego_project = the ego block of _localize). The world layer (phase, k, K) comes from the frozen Stage 0
HSMM (enc.events) on the demo's world images, loaded as in tools/ksp9/k9_gate_a.py (demo_world).

Per demo (--demos-per-task, default 5) of every training task of the Stage 0 run:
  (a) spearman_eta_time   per plateau with >= 4 plateau chunks: Spearman(eta_i, chunk index) -> median over plateaus,
                          frac_spearman_ge_0.9.                                   PASS: median >= 0.9
  (b) pause_eta_shift     gate-A pause augmentation (training range), recompiled; the original eta interpolated at the
                          source frame of every non-inserted plateau chunk of the same plateau -> |d eta| per chunk,
                          split into INTERIOR chunks (>= 1 chunk from the plateau's edges) and EDGE chunks (the HSMM
                          edge, +-1 chunk uncertain under augmentation; the world layer's own jitter).
                                                                                 PASS: interior p90 <= 0.05
  (c) speed_eta_shift     speed_0.5 (eval transform) and speed_2 resampling, eta at corresponding frames (same rule)
                          -> interior / edge statistics as (b) (+ the per-demo max for reference).
                                                                                 PASS: interior p90 <= 0.1 for both
  (d) cross_demo          prompt = demo A, rows = the plateau chunks of partner demo B of the same task (pairs with
                          K_A == K_B only; pair / skipped counts): B's wrist embedding with A's plateau-j weights
                          projected on A's polyline j -> eta_hat vs B's own eta -> frac(|eta_hat - eta_B| <= 0.25),
                          median |d|; the same with ego_metric pooled as the second column.
                                                                                 PASS: frac >= 0.8 (config metric)
Writes OUT/eta_check.json + OUT/eta_check.md with a PASS / FAIL line per criterion. The GATE is (d) (runbook Phase 1c
item 4): (a)-(c) are stability diagnostics; the verdict line names the failing items.

Usage (server, 1 GPU, ~20 min):
  python tools/ksp10/k10_eta_check.py --bpp-root $BPP_ROOT --out OUT \
      (--init-checkpoint STAGE0.ckpt | --stage0-run RUN_CHAIN_STAGE0 [--checkpoint latest.ckpt]) \
      [--config ksp10_E_full] [--demos-per-task 5] [--max-tasks N]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO / 'implementation') not in sys.path:
    sys.path.insert(0, str(REPO / 'implementation'))

# spec §15.4 thresholds; (b) / (c) pass on the MEDIAN over demos of the per-demo max |d eta| (the spec gives the
# threshold, not the aggregation)                                                                 # FABLE-REVIEW
SPEARMAN_MIN = 0.9
PAUSE_MAX = 0.05
SPEED_MAX = 0.1
CROSS_TOL = 0.25
CROSS_FRAC = 0.8
MIN_PLATEAU_CHUNKS = 4
SPEEDS = (('speed_0.5', 0.5), ('speed_2', 2.0))


# ------------------------------------------------------------------------------------------------ pure numpy helpers
def rankdata(x) -> np.ndarray:
    """Average ranks (1-based, ties share their mean rank)."""
    x = np.asarray(x, np.float64).reshape(-1)
    order = np.argsort(x, kind='mergesort')
    r = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        r[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return r


def spearman(x, y) -> float:
    """Spearman rank correlation; NaN when either side is constant or has < 2 values."""
    x, y = np.asarray(x, np.float64).reshape(-1), np.asarray(y, np.float64).reshape(-1)
    if len(x) < 2 or len(x) != len(y):
        return float('nan')
    rx, ry = rankdata(x), rankdata(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den > 0 else float('nan')


def plateau_spearman(eta, phase, k, K, min_chunks: int = MIN_PLATEAU_CHUNKS):
    """(a): Spearman(eta_i, chunk index) of every plateau with >= min_chunks plateau chunks (NaN values dropped)."""
    eta = np.asarray(eta, np.float64)
    ph, kk = np.asarray(phase, np.int64), np.asarray(k, np.int64)
    out = []
    for j in range(int(K)):
        idx = np.flatnonzero((ph == 0) & (kk == j))
        if len(idx) >= int(min_chunks):
            s = spearman(eta[idx], idx)
            if np.isfinite(s):
                out.append(s)
    return out


def eta_at_frame(state: dict, j: int, f: float) -> float:
    """eta of plateau j of a compiled demo, linearly interpolated at source frame f between its plateau chunks' frames;
    NaN when f lies outside the plateau's frame range (no corresponding frame).                   # FABLE-REVIEW"""
    ph, kk = np.asarray(state['phase'], np.int64), np.asarray(state['k'], np.int64)
    idx = np.flatnonzero((ph == 0) & (kk == int(j)))
    if not len(idx):
        return float('nan')
    F = np.asarray(state['frames'], np.float64)[idx]
    if f < F.min() or f > F.max():
        return float('nan')
    E = np.asarray(state['eta'], np.float64)[idx]
    o = np.argsort(F, kind='mergesort')
    return float(np.interp(f, F[o], E[o]))


def matched_eta_shift(orig: dict, aug: dict, keep=None):
    """(b) / (c): |eta_aug - eta_orig(at the same source frame)| over the augmented prompt's plateau chunks (keep: bool
    mask of the augmented chunks to use, e.g. not inserted). Plateau indices are compared only when K agrees (else
    every chunk is skipped). -> (abs diffs (m,), n_skipped).                                     # FABLE-REVIEW"""
    ph, kk = np.asarray(aug['phase'], np.int64), np.asarray(aug['k'], np.int64)
    rows = np.flatnonzero(ph == 0)
    if keep is not None:
        rows = rows[np.asarray(keep, bool)[rows]]
    if int(orig['K']) != int(aug['K']):
        return np.zeros(0), int(len(rows)), np.zeros(0, np.int64)
    # distance (in chunks) of every augmented plateau chunk to the nearest edge of ITS plateau segment: 0 = first or
    # last chunk of the plateau (the HSMM edge, +-1 chunk uncertain under augmentation; gate-A Jaccard tolerance),
    # >= 1 = interior. Reported separately: the edge jitter is the world layer's (shared with coord_scheme world).
    edge = np.zeros(len(ph), np.int64)
    for j in np.unique(kk[ph == 0]):
        idx = np.flatnonzero((ph == 0) & (kk == j))
        edge[idx] = np.minimum(np.arange(len(idx)), len(idx) - 1 - np.arange(len(idx)))
    d, e, skipped = [], [], 0
    for r in rows:
        v = eta_at_frame(orig, int(kk[r]), float(np.asarray(aug['frames'])[r]))
        if np.isfinite(v):
            d.append(abs(float(np.asarray(aug['eta'])[r]) - v))
            e.append(int(edge[r]))
        else:
            skipped += 1
    return np.asarray(d, np.float64), skipped, np.asarray(e, np.int64)


def summarize_max(per_demo_max, thr: float) -> dict:
    a = np.asarray([x for x in per_demo_max if np.isfinite(x)], np.float64)
    return dict(n_demos=int(len(a)), median=float(np.median(a)) if len(a) else None,
                frac_le=float(np.mean(a <= thr)) if len(a) else None, threshold=thr)


def pair_stats(d, edge, thr: float) -> dict:
    """Robust statistics over all compared chunks (pairs): median and 90th percentile of |d eta| for all chunks, for
    INTERIOR chunks (>= 1 chunk from their plateau's edges) and for EDGE chunks (first / last chunk of a plateau).
    The (b) / (c) decision uses interior_p90 <= thr (spec §15.4 thresholds; the per-demo max is kept for reference)."""
    d, edge = np.asarray(d, np.float64), np.asarray(edge, np.int64)
    out = dict(n_pairs=int(len(d)))
    for name, m in (('all', np.ones(len(d), bool)), ('interior', edge >= 1), ('edge', edge == 0)):
        x = d[m]
        out[f'{name}_n'] = int(len(x))
        out[f'{name}_median'] = float(np.median(x)) if len(x) else None
        out[f'{name}_p90'] = float(np.percentile(x, 90)) if len(x) else None
        out[f'{name}_frac_le'] = float(np.mean(x <= thr)) if len(x) else None
    out['threshold'] = thr
    return out


def cross_demo_stats(eta_hat, eta_b, tol: float = CROSS_TOL) -> dict:
    d = np.abs(np.asarray(eta_hat, np.float64) - np.asarray(eta_b, np.float64))
    d = d[np.isfinite(d)]
    return dict(n_rows=int(len(d)), frac_within=float(np.mean(d <= tol)) if len(d) else None,
                median_abs=float(np.median(d)) if len(d) else None, tol=tol)


def criteria(stats: dict):
    """-> [(name, passed (bool | None = not computable), line)] for the four criteria of spec §15.4."""
    out = []
    a = stats.get('spearman_eta_time') or {}
    m = a.get('median')
    out.append(('a_spearman_eta_time', None if m is None else m >= SPEARMAN_MIN,
                f"median Spearman(eta, chunk index) = {_f(m)} (>= {SPEARMAN_MIN}); "
                f"frac >= 0.9 = {_f(a.get('frac_spearman_ge_0.9'))}; plateaus = {a.get('n_plateaus')}"))
    b = stats.get('pause_eta_shift') or {}
    bp = b.get('pairs') or {}
    m = bp.get('interior_p90')
    out.append(('b_pause_eta_shift', None if m is None else m <= PAUSE_MAX,
                f"interior chunks: p90 |d eta| = {_f(m)} (<= {PAUSE_MAX}), median = {_f(bp.get('interior_median'))}, "
                f"n = {bp.get('interior_n')}; edge chunks: p90 = {_f(bp.get('edge_p90'))}, median = "
                f"{_f(bp.get('edge_median'))}, n = {bp.get('edge_n')}; per-demo max median = {_f(b.get('median'))} "
                f"(reference); demos = {b.get('n_demos')}, K-mismatch skipped = {b.get('K_mismatch_demos')}"))
    c = stats.get('speed_eta_shift') or {}
    vals = [((c.get(k) or {}).get('pairs') or {}).get('interior_p90') for k, _ in SPEEDS]
    ok = None if any(x is None for x in vals) else all(x <= SPEED_MAX for x in vals)
    out.append(('c_speed_eta_shift', ok, '; '.join(
        f"{k}: interior p90 = {_f(((c.get(k) or {}).get('pairs') or {}).get('interior_p90'))} (<= {SPEED_MAX}), "
        f"interior median = {_f(((c.get(k) or {}).get('pairs') or {}).get('interior_median'))}, edge p90 = "
        f"{_f(((c.get(k) or {}).get('pairs') or {}).get('edge_p90'))}, per-demo max median = "
        f"{_f((c.get(k) or {}).get('median'))} (reference), K-mismatch skipped = {(c.get(k) or {}).get('K_mismatch_demos')}"
        for k, _ in SPEEDS)))
    d = stats.get('cross_demo') or {}
    main, pooled = d.get('main') or {}, d.get('pooled') or {}
    fr = main.get('frac_within')
    out.append(('d_cross_demo', None if fr is None else fr >= CROSS_FRAC,
                f"[{d.get('metric')}] frac(|eta_hat - eta_B| <= {CROSS_TOL}) = {_f(fr)} (>= {CROSS_FRAC}), median |d| = "
                f"{_f(main.get('median_abs'))}; [pooled] frac = {_f(pooled.get('frac_within'))} "
                f"({'PASS' if (pooled.get('frac_within') or 0) >= CROSS_FRAC else 'FAIL'}), median |d| = "
                f"{_f(pooled.get('median_abs'))}; pairs = {d.get('pairs')}, skipped (K_A != K_B) = {d.get('skipped')}"))
    return out


def _f(x, nd=3):
    return '-' if x is None else f'{float(x):.{nd}f}'


def report_md(stats: dict, crit) -> str:
    lines = ['# G-a(eta) - v10.1 ego layer pre-check (spec §15.4)', '',
             f"checkpoint: `{stats.get('checkpoint')}`; config: `{stats.get('config')}`; "
             f"ego_metric: `{stats.get('ego_metric')}`; demos: {stats.get('n_demos')}", '']
    for name, ok, line in crit:
        lines.append(f"- **{name}: {'PASS' if ok else ('FAIL' if ok is not None else 'N/A')}** - {line}")
    allok = all(ok for _, ok, _ in crit)
    gate = dict((n, ok) for n, ok, _ in crit).get('d_cross_demo')
    failing = [n for n, ok, _ in crit if ok is False]
    if allok:
        verdict = '**G-a(eta): PASS** - all four criteria'
    elif gate:
        verdict = (f"**G-a(eta): PASS WITH NOTES** - gate (d) passes; failing: {', '.join(failing)} (runbook Phase 1c "
                   f"item 4: (d) decides training; (a)-(c) are stability diagnostics, interior statistics)")
    else:
        verdict = (f"**G-a(eta): FAIL** - gate (d) fails (failing: {', '.join(failing)}): try ego_metric pooled "
                   f"(ksp10_E_pooled); if pooled fails too, the wrist-encoder fallback (spec §15.4); do not train")
    lines += ['', verdict, '']
    return '\n'.join(lines)


def write_report(out: Path, stats: dict) -> list:
    crit = criteria(stats)
    rec = dict(stats, criteria={n: dict(passed=ok, line=line) for n, ok, line in crit},
               gate_pass=bool(dict((n, ok) for n, ok, _ in crit).get('d_cross_demo')),
               all_pass=all(ok for _, ok, _ in crit))
    out.mkdir(parents=True, exist_ok=True)
    (out / 'eta_check.json').write_text(json.dumps(rec, indent=2, default=float) + '\n')
    (out / 'eta_check.md').write_text(report_md(stats, crit))
    return crit


# ------------------------------------------------------------------------------------------------ server part
def _load_gate_a():
    """tools/ksp9/k9_gate_a.py (demo loading / world images); loaded by path (tools/ksp9 shadows the ksp9 package)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('k9_gate_a_for_k10', REPO / 'tools' / 'ksp9' / 'k9_gate_a.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_policy(ckpt: Path, config: str, device):
    """Stage 0 checkpoint -> the Stage 1 policy of `config` (ksp10.workspace.warm_start_ksp10, as training). The model
    config is the Stage 0 run's cfg.model with the ksp10 targets / encoder dict / train dict swapped in (the training
    launcher starts from the official BPP cfg instead; same model widths).                       # FABLE-REVIEW"""
    import copy

    import dill
    import hydra
    import torch
    import yaml
    from omegaconf import OmegaConf, open_dict
    from ksp10.workspace import warm_start_ksp10
    p = Path(config)
    run = yaml.safe_load((p if p.suffix else REPO / 'implementation/ksp10/configs' / f'{config}.yaml').read_text())
    payload = torch.load(str(ckpt), map_location='cpu', pickle_module=dill, weights_only=False)
    cfg = payload['cfg']
    # the Stage 0 normaliser (stage1_init_state drops it: training recomputes it from the same R1 data at run start;
    # this tool has no training loop, so it takes the Stage 0 run's own, computed from that same data)
    norm = {k[len('normalizer.'):]: v for k, v in payload['state_dicts']['model'].items() if k.startswith('normalizer.')}
    del payload
    mc = copy.deepcopy(cfg.model)
    OmegaConf.set_readonly(mc, False)
    with open_dict(mc):
        mc._target_ = 'ksp10.policy.KSP10Policy'
        mc.obs_encoder._target_ = 'ksp10.policy.KSP10ObsEncoder'
        if 'ksp9' in mc.obs_encoder:
            del mc.obs_encoder['ksp9']
        mc.obs_encoder.ksp10 = dict(run['encoder'])
        if 'ksp9_train' in mc:
            del mc['ksp9_train']
        mc.ksp10_train = dict(run['train'])
    policy = hydra.utils.instantiate(mc)
    ws = warm_start_ksp10(policy, ckpt)
    if not norm:
        raise ValueError(f'{ckpt}: no normalizer entries in the Stage 0 state dict')
    policy.normalizer.load_state_dict(norm)
    policy.eval().to(device)
    return policy, cfg, run, ws


def run_check(args) -> dict:
    import torch
    from omegaconf import OmegaConf
    from ksp.eval import libero_rollout as lr
    from ksp.eval import prompt_transforms as pt
    from ksp9 import augment as A
    from ksp9.imagesrc import map_path, swap_rgb_source

    ga = _load_gate_a()
    device = torch.device(args.device)
    ckpt = Path(args.init_checkpoint) if args.init_checkpoint else Path(args.stage0_run) / 'checkpoints' / args.checkpoint
    policy, cfg, run, ws = build_policy(ckpt, args.config, device)
    enc = policy.obs_encoder
    if not getattr(enc, 'ego', False):
        raise ValueError(f'{args.config}: coord_scheme is not ego_world')
    if getattr(args, 'simplify_rel_value', None) is not None:          # --simplify-rel sweep (2026-10-18)
        enc.ksp10_cfg['ego_simplify_rel'] = float(args.simplify_rel_value)
    enc.vit_input_check = True                           # fail loudly on a non-CLIP-normalised ViT input
    metric = enc.ksp10_cfg['ego_metric']
    other = 'pooled' if metric == 'task_weighted' else 'task_weighted'
    shape_meta = cfg.shape_meta
    paths = [p['path'] if isinstance(p, dict) else p for p in OmegaConf.to_container(cfg.task.dataset.manifest_paths)]
    records = [json.loads(Path(p).read_text()) for p in paths]
    for rec in records:
        rec['episodes'] = sorted(rec['episodes'], key=lambda e: int(e['demo_key'][5:]))
    root_map = OmegaConf.select(cfg, 'ksp9_data.image_root_map', default=None)
    root_map = OmegaConf.to_container(root_map, resolve=True) if root_map is not None else None
    rgb_suffix = OmegaConf.select(cfg, 'ksp9_data.rgb_suffix', default='_256')
    rng = np.random.default_rng(0)
    cache = Path(args.out) / 'cache_eta'
    pnorm = policy.normalizer.get_prompt_normalizer()

    def compile_demo(ps, i, cp):
        """World layer (Stage 0 HSMM) + ego layer of one (possibly augmented) chunked demo."""
        W, Wp = ga.demo_world(policy, ps, i, cp.frames, args.mask_key, device, args.world_key)
        ev = enc.events(W, Wp, stochastic=False)
        obs = ps.accessor(i)(np.asarray(cp.frames, np.int64))
        if enc.ego_key not in obs:
            raise KeyError(f'prompt observations lack the wrist key {enc.ego_key!r}')
        wrist = torch.as_tensor(obs[enc.ego_key], device=device).float()
        wrist = pnorm.normalize({enc.ego_key: wrist})[enc.ego_key]
        phase, kk, K = np.asarray(ev['phase'], np.int64), np.asarray(ev['k'], np.int64), int(ev['K_hard'])
        ego = enc._ego_lines(wrist, phase, kk, K, metric)
        ego2 = enc._ego_lines(wrist, phase, kk, K, other)
        return dict(phase=phase, k=kk, K=K, frames=np.asarray(cp.frames, np.int64), eta=ego['eta'], ego=ego,
                    eta_other=ego2['eta'], ego_other=ego2, wrist=wrist)

    sp_all, pause_max, speed_max = [], [], {k: [] for k, _ in SPEEDS}
    speed_pairs = {k: [] for k, _ in SPEEDS}
    pause_d, pause_e = [], []
    speed_d, speed_e = {k: [] for k, _ in SPEEDS}, {k: [] for k, _ in SPEEDS}
    pause_skipped = speed_skipped = 0
    k_mismatch = dict(pause=0, **{k: 0 for k, _ in SPEEDS})
    cross = {metric: ([], []), other: ([], [])}
    pairs = skipped = n_demos = 0
    with torch.no_grad():
        for record in records[:args.max_tasks]:
            ps = lr.PromptSource(record, shape_meta, roles=['train'], cache_dir=cache, time_protocol='r1_post_action')
            if root_map is not None:
                swap_rgb_source(ps.view, [ps.sampler], root_map, rgb_suffix)
                ps.mask_path = map_path(ps.hdf5_path, root_map)
            idxs = list(range(min(args.demos_per_task, ps.n_prompts)))
            demos = {}
            for i in idxs:
                acts = ps.raw_actions(i)
                st = compile_demo(ps, i, pt.chunk_identity(acts))
                demos[i] = st
                n_demos += 1
                sp_all += plateau_spearman(st['eta'], st['phase'], st['k'], st['K'])                    # (a)
                cpa = A.augment(acts, 'pause', rng)                                                     # (b)
                sa = compile_demo(ps, i, cpa)
                k_mismatch['pause'] += int(sa['K'] != st['K'])
                d, sk, e = matched_eta_shift(st, sa, keep=~A.inserted_chunk_mask(cpa))
                pause_skipped += sk
                if len(d):
                    pause_max.append(float(d.max()))
                    pause_d += d.tolist(); pause_e += e.tolist()
                for name, s in SPEEDS:                                                                  # (c)
                    sv = compile_demo(ps, i, pt.global_speed(acts, s))
                    k_mismatch[name] += int(sv['K'] != st['K'])
                    d, sk, e = matched_eta_shift(st, sv)
                    speed_skipped += sk
                    if len(d):
                        speed_max[name].append(float(d.max()))
                        speed_pairs[name] += d.tolist()
                        speed_d[name] += d.tolist(); speed_e[name] += e.tolist()
                    del sv
                del sa
            # (d) cyclic partner pairs of the same task, as tools/ksp9/k9_gate_a.py                   # FABLE-REVIEW
            for a, b in zip(idxs, idxs[1:] + idxs[:1]):
                if a == b:
                    continue
                A_, B_ = demos[a], demos[b]
                if A_['K'] != B_['K']:
                    skipped += 1
                    continue
                pairs += 1
                for j in range(B_['K']):
                    rows = np.flatnonzero((B_['phase'] == 0) & (B_['k'] == j))
                    if not len(rows):
                        continue
                    img = B_['wrist'][torch.as_tensor(rows, device=device)]
                    for m, ego_a, eta_b in ((metric, A_['ego'], B_['eta']), (other, A_['ego_other'], B_['eta_other'])):
                        eh, _ = enc._ego_project(img, np.full(len(rows), j), ego_a)
                        cross[m][0].extend(eh.tolist())
                        cross[m][1].extend(eta_b[rows].tolist())
            ps.close()
    sp = np.asarray(sp_all, np.float64)
    stats = dict(checkpoint=str(ckpt), config=args.config, ego_metric=metric, ego_key=enc.ego_key, n_demos=n_demos,
                 ego_simplify_rel=float(enc.ksp10_cfg.get('ego_simplify_rel', 0.0)),
                 world_vit_hash=getattr(enc, 'world_vit_hash', None), warm_start_missing=len(ws.get('missing', [])),
                 spearman_eta_time=dict(n_plateaus=int(len(sp)), median=float(np.median(sp)) if len(sp) else None,
                                        **{'frac_spearman_ge_0.9': float(np.mean(sp >= SPEARMAN_MIN)) if len(sp)
                                           else None}),
                 pause_eta_shift=dict(summarize_max(pause_max, PAUSE_MAX), skipped_chunks=pause_skipped,
                                      K_mismatch_demos=k_mismatch['pause'], pairs=pair_stats(pause_d, pause_e, PAUSE_MAX)),
                 speed_eta_shift={name: dict(summarize_max(speed_max[name], SPEED_MAX),
                                             median_pairs=float(np.median(speed_pairs[name])) if speed_pairs[name]
                                             else None, K_mismatch_demos=k_mismatch[name],
                                             pairs=pair_stats(speed_d[name], speed_e[name], SPEED_MAX))
                                  for name, _ in SPEEDS},
                 speed_skipped_chunks=speed_skipped,
                 cross_demo=dict(metric=metric, pairs=pairs, skipped=skipped,
                                 main=cross_demo_stats(*cross[metric]), pooled=cross_demo_stats(*cross['pooled']),
                                 task_weighted=cross_demo_stats(*cross['task_weighted'])))
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bpp-root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--stage0-run', type=Path, help='the Chain Stage 0 run directory (v92c); + --checkpoint')
    src.add_argument('--init-checkpoint', type=Path, help='the Chain Stage 0 checkpoint file itself')
    ap.add_argument('--checkpoint', default='latest.ckpt')
    ap.add_argument('--config', default='ksp10_E_full', help='ksp10 config name or yaml path (coord_scheme ego_world)')
    ap.add_argument('--mask-key', default='agentview_robot_mask')
    ap.add_argument('--world-key', default='agentview_world_256', help='robot-invisible renders (obs key)')
    ap.add_argument('--demos-per-task', type=int, default=5)
    ap.add_argument('--max-tasks', type=int, default=10 ** 6)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--simplify-rel', default=None,
                    help='comma-separated ego_simplify_rel values to sweep (e.g. 0,0.1,0.2,0.3): one eta check per '
                         'value in OUT/rel_<v>/ (the frozen ViT runs once per value) + OUT/simplify_sweep.md')
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for p in (args.bpp_root, args.bpp_root / 'deps/LIBERO'):
        if str(p) not in sys.path:
            sys.path.append(str(p))
    from omegaconf import OmegaConf
    OmegaConf.register_new_resolver('eval', eval, replace=True)
    if args.simplify_rel is None:
        args.simplify_rel_value = None
        stats = run_check(args)
        crit = write_report(args.out, stats)
        for name, ok, line in crit:
            print(f"{name}: {'PASS' if ok else ('FAIL' if ok is not None else 'N/A')}  {line}")
        print(f"G-a(eta): {'PASS' if all(ok for _, ok, _ in crit) else 'FAIL'}  -> {args.out / 'eta_check.md'}")
        return
    rows = []
    for v in [float(x) for x in str(args.simplify_rel).split(',') if x.strip()]:
        args.simplify_rel_value = v
        out_v = args.out / f'rel_{v:g}'
        stats = run_check(args)
        crit = write_report(out_v, stats)
        rows.append((v, stats, crit))
        print(f"simplify_rel = {v:g}: " + '; '.join(f"{n}={'PASS' if ok else 'FAIL'}" for n, ok, _ in crit))
    (args.out / 'simplify_sweep.md').write_text(sweep_md(rows))
    print(f"-> {args.out / 'simplify_sweep.md'}")


def sweep_md(rows) -> str:
    """One table over the swept ego_simplify_rel values: (b) / (c) interior p90 and median, (d) frac / median."""
    lines = ['# G-a(eta) simplify_rel sweep', '',
             '| rel | (b) pause interior p90 (median) | (c) speed_0.5 interior p90 (median) | (c) speed_2 interior p90 '
             '(median) | (d) frac (median |d|) | verdict |', '|---|---|---|---|---|---|']
    for v, st, crit in rows:
        bp = (st.get('pause_eta_shift') or {}).get('pairs') or {}
        c = st.get('speed_eta_shift') or {}
        c05 = (c.get('speed_0.5') or {}).get('pairs') or {}
        c2 = (c.get('speed_2') or {}).get('pairs') or {}
        d = ((st.get('cross_demo') or {}).get('main') or {})
        ok = dict((n, o) for n, o, _ in crit)
        verdict = 'PASS' if all(ok.values()) else ('PASS WITH NOTES' if ok.get('d_cross_demo') else 'FAIL')
        lines.append(f"| {v:g} | {_f(bp.get('interior_p90'))} ({_f(bp.get('interior_median'))}) | "
                     f"{_f(c05.get('interior_p90'))} ({_f(c05.get('interior_median'))}) | "
                     f"{_f(c2.get('interior_p90'))} ({_f(c2.get('interior_median'))}) | "
                     f"{_f(d.get('frac_within'))} ({_f(d.get('median_abs'))}) | {verdict} |")
    lines += ['', 'Pick the smallest rel whose (b) and (c) interior p90 pass (<= 0.05 / <= 0.1) without lowering (d); '
              'that value becomes ego_simplify_rel of the next E configs (spec §15.1).', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    main()
