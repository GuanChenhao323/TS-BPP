"""Where do the geometric localiser's k* errors fall? (diagnostic for G-a §15.4 / §15.9, v9.2 plateau extractor)
§15.9: the localiser is the threshold-free nearest point on the prompt path; every row also carries p*, p_target and
dp = p* - p_target, summarised with ksp9.diagnostics.dp_metrics (rows with |dp| > 0.25 by class: dp_far_by_class).
§15.10: with --world-sidecar every row also carries p_obj = k_hat + rho_obj (object-state reference, validation only);
object_ref / object_ref_by_class report frac(|p* - p_obj| <= 0.25) vs frac(|p_self - p_obj| <= 0.25), medians, sign.

Re-runs ONLY the localiser part of tools/ksp9/k9_gate_a.py (same checkpoint loading, world images, demo choice, partner
pairing and hungarian_adaptive matching; no augmentations) and records every scored row:
  split, task, prompt demo a, partner demo b, row r (partner chunk), k_star, target kh, err = k_star - kh,
  phase of the partner at r, distance (chunks) from r to the nearest partner plateau edge.
Classes of the wrong rows: 'edge' (distance <= 1: the transition band around a plateau edge), 'mid' (distance >= 2
inside a changing phase), 'plateau' (distance >= 2 inside a plateau). Writes OUT/loc_rows_<suite>.json and
OUT/loc_errors_<suite>.json; prints the summary. Read-only w.r.t. the method; the gate numbers come from k9_gate_a.py.

  python tools/ksp9/checks/k9_loc_errors.py --bpp-root $BPP_ROOT --out OUT --suite-run chain=RUN \
      --test-manifest-glob chain='GLOB' [--demos-per-task 5]
"""

from __future__ import annotations

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import argparse
import glob
import json
from collections import Counter

import numpy as np

REPO = Path(__file__).resolve().parents[3]
for sub in ('implementation', 'tools', 'tools/ksp9'):
    if str(REPO / sub) not in sys.path:
        sys.path.insert(0, str(REPO / sub))

import k9_gate_a as GA  # noqa: E402


def edge_distance(r: int, edges) -> int:
    return int(min(abs(int(r) - int(e)) for e in edges)) if len(edges) else 10 ** 6


def run_suite(suite, run_dir, args, device):
    import torch
    from omegaconf import OmegaConf
    from ksp.eval import libero_rollout as lr
    from ksp.eval import prompt_transforms as pt
    from ksp9 import config as C
    from ksp9 import locate as L
    from ksp9 import match as M
    from ksp9.imagesrc import map_path, swap_rgb_source

    ckpt = Path(run_dir) / 'checkpoints' / args.checkpoint
    policy, cfg, _ = lr.load_policy('ksp9', ckpt, args.bpp_root, state_key='auto')
    policy.eval().to(device)
    enc = policy.obs_encoder
    enc.vit_input_check = True
    if getattr(enc, 'extractor', 'gates') != 'plateau':
        raise SystemExit('k9_loc_errors: plateau extractor only (v9.2)')
    shape_meta = cfg.shape_meta
    tc = dict(policy.ksp9_train_cfg)
    paths = [p['path'] if isinstance(p, dict) else p for p in OmegaConf.to_container(cfg.task.dataset.manifest_paths)]
    splits = {'train': [json.loads(Path(p).read_text()) for p in paths]}
    for rec in splits['train']:
        rec['episodes'] = sorted(rec['episodes'], key=lambda e: int(e['demo_key'][5:]))
    tglob = GA.kv(args.test_manifest_glob).get(suite)
    if tglob:
        from tools.evaluation.evaluate_author_bpp import read_test_records
        splits['test'] = read_test_records([Path(p) for p in sorted(glob.glob(tglob))])[0]
    root_map = OmegaConf.select(cfg, 'ksp9_data.image_root_map', default=None)
    root_map = OmegaConf.to_container(root_map, resolve=True) if root_map is not None else None
    rgb_suffix = OmegaConf.select(cfg, 'ksp9_data.rgb_suffix', default='_256')
    cache = Path(args.out) / f'cache_{suite}'
    from ksp9 import diagnostics as G
    sidecar = None
    sdir = GA.kv(args.world_sidecar).get(suite)
    if sdir:
        from ksp7.world import WorldSidecar
        sidecar = WorldSidecar(sdir)
    rows = []
    for split, records in splits.items():
        for ti, record in enumerate(records[:args.max_tasks]):
            role = 'train' if split == 'train' else 'test'
            ps = lr.PromptSource(record, shape_meta, roles=[role], cache_dir=cache, time_protocol='r1_post_action')
            if root_map is not None:
                swap_rgb_source(ps.view, [ps.sampler], root_map, rgb_suffix)
                ps.mask_path = map_path(ps.hdf5_path, root_map)
            idxs = list(range(min(args.demos_per_task, ps.n_prompts)))
            evs = {}
            with torch.no_grad():
                for i in idxs:
                    cp = pt.chunk_identity(ps.raw_actions(i))
                    W, Wp = GA.demo_world(policy, ps, i, cp.frames, args.mask_key, device, args.world_key)
                    evs[i] = (W, enc.events(W, Wp, stochastic=False), np.asarray(cp.frames, np.int64),
                              ps.episode_uid(i), Wp)
                for a, b in zip(idxs, idxs[1:] + idxs[:1]):
                    if a == b:
                        continue
                    (Wa_, ea, _, _, _), (Wb_, eb, frames_b, uid_b, Wpb_) = evs[a], evs[b]
                    tcm = dict(tc, lambda_state=float(tc.get('plateau_lambda_state', 0.0)))
                    inv = M.inv_loss(ea, eb, tcm, Wa_, Wb_, mode=C.match_mode_at(int(tc['stage']), 1.0, tc))
                    r2p = M.partner_to_prompt(inv['pairs'], int(eb['K_hard']))
                    _, mk, kh = L.comparator_targets(eb['k'], eb['rho'], r2p, int(ea['K_hard']))
                    st_on = enc.online_static_rows(Wb_, Wpb_, ea)          # §15.11 online phase (gates)
                    st_or = np.asarray(eb['phase']) == 0                     # oracle: the row's Viterbi phase
                    pm = {}
                    for mode, st in (('online', st_on), ('oracle', st_or), ('off', None)):
                        g_ = enc.geo_localize(Wb_, Wpb_, ea, st)             # §15.12.B localiser metric
                        pm[mode] = np.asarray(g_['p_t'])
                    phase_on = enc.ksp9_cfg.get('localizer_phase', 'static_only') != 'off'
                    geo = dict(k_star=np.clip(np.floor(pm['online' if phase_on else 'off'] + 1e-9), 0, None).astype(int),
                               p_t=pm['online' if phase_on else 'off'])
                    kstar, pstar = np.asarray(geo['k_star']), np.asarray(geo['p_t'])
                    rho_b = np.asarray(eb['rho'].detach().float().cpu() if hasattr(eb['rho'], 'detach') else eb['rho'])
                    rho_obj = (G.object_rho(sidecar.track(uid_b), frames_b, np.asarray(eb['phase']), np.asarray(eb['k']))
                               if sidecar is not None and uid_b in sidecar else np.full(len(rho_b), np.nan))
                    phase = np.asarray(eb['phase'].detach().cpu() if hasattr(eb['phase'], 'detach') else eb['phase'])
                    edges = [int(e) for e in eb['edges']]
                    kh = np.asarray(kh.detach().cpu() if hasattr(kh, 'detach') else kh)
                    for r in np.flatnonzero(np.asarray(mk.detach().cpu() if hasattr(mk, 'detach') else mk)):
                        rows.append(dict(split=split, task=ti, a=a, b=b, r=int(r), k_star=int(kstar[r]), kh=int(kh[r]),
                                         err=int(kstar[r]) - int(kh[r]), p_star=float(pstar[r]),
                                         p_target=float(kh[r] + rho_b[r]),
                                         dp=float(pstar[r] - (kh[r] + rho_b[r])),
                                         p_obj=float(kh[r] + rho_obj[r]),       # §15.10, NaN = no reference
                                         p_online=float(pm['online'][r]), p_oracle=float(pm['oracle'][r]),
                                         p_off=float(pm['off'][r]), static_online=bool(st_on[r]),
                                         static_viterbi=bool(st_or[r]),
                                         phase=phase[r].tolist() if phase.ndim > 1 else int(phase[r]),
                                         edge_dist=edge_distance(r, edges), K_a=int(ea['K_hard']),
                                         K_b=int(eb['K_hard'])))
            ps.close()
    return rows


def summarise(rows):
    out = {}
    for split in sorted({r['split'] for r in rows}):
        rr = [r for r in rows if r['split'] == split]
        wrong = [r for r in rr if r['err'] != 0]

        def cls(r):
            if r['edge_dist'] <= 1:
                return 'edge'
            ph = r['phase']
            changing = bool(ph) if not isinstance(ph, list) else bool(np.argmax(ph))
            return 'mid' if changing else 'plateau'
        c = Counter(cls(r) for r in wrong)
        call = Counter(cls(r) for r in rr)
        from ksp9.diagnostics import dp_metrics
        dps = [r['dp'] for r in rr if 'dp' in r]
        far = [r for r in rr if abs(r.get('dp', 0.0)) > 0.25]
        from ksp9.diagnostics import object_ref_metrics

        def objm(sel):
            return object_ref_metrics([r['p_star'] for r in sel], [r['p_target'] for r in sel],
                                      [r.get('p_obj', np.nan) for r in sel])
        obj_by_class = {k: objm([r for r in rr if cls(r) == k]) for k in ('edge', 'mid', 'plateau')}

        def objm_mode(sel, mode):                     # §15.11: p* of one phase source vs p_obj
            return object_ref_metrics([r[f'p_{mode}'] for r in sel], [r['p_target'] for r in sel],
                                      [r.get('p_obj', np.nan) for r in sel])
        by_mode = {m: dict(all=objm_mode(rr, m), **{k: objm_mode([r for r in rr if cls(r) == k], m)
                                                    for k in ('edge', 'mid', 'plateau')})
                   for m in ('online', 'oracle', 'off') if rr and f'p_{m}' in rr[0]}
        conf = Counter((r.get('static_online'), r.get('static_viterbi')) for r in rr if 'static_online' in r)
        out[split] = dict(rows=len(rr), k_acc=1 - len(wrong) / max(1, len(rr)), wrong=len(wrong), **dp_metrics(dps),
                          object_ref=objm(rr), object_ref_by_class=obj_by_class, object_ref_by_phase_source=by_mode,
                          phase_confusion_online_vs_viterbi={f'online_{"static" if a else "changing"}_viterbi_'
                                                             f'{"static" if b else "changing"}': n
                                                             for (a, b), n in conf.items()},
                          dp_far_by_class={k: v for k, v in Counter(cls(r) for r in far).items()},
                          wrong_by_class={k: c.get(k, 0) for k in ('edge', 'mid', 'plateau')},
                          rows_by_class={k: call.get(k, 0) for k in ('edge', 'mid', 'plateau')},
                          acc_by_class={k: 1 - c.get(k, 0) / call[k] for k in ('edge', 'mid', 'plateau') if call.get(k)},
                          err_hist=dict(sorted(Counter(r['err'] for r in wrong).items())),
                          wrong_by_edge_dist=dict(sorted(Counter(min(r['edge_dist'], 5) for r in wrong).items())),
                          rows_by_edge_dist=dict(sorted(Counter(min(r['edge_dist'], 5) for r in rr).items())),
                          wrong_by_K_pair=dict(Counter(f"{r['K_a']}->{r['K_b']}" for r in wrong).most_common(8)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bpp-root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--suite-run', action='append', required=True)
    ap.add_argument('--test-manifest-glob', action='append', default=[])
    ap.add_argument('--world-sidecar', action='append', default=[],
                    help='suite=DIR: object-state sidecar for the §15.10 reference p_obj (validation only)')
    ap.add_argument('--checkpoint', default='latest.ckpt')
    ap.add_argument('--mask-key', default='agentview_robot_mask')
    ap.add_argument('--world-key', default='agentview_world_256')
    ap.add_argument('--demos-per-task', type=int, default=5)
    ap.add_argument('--max-tasks', type=int, default=10 ** 6)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()
    GA.NORMALIZE[0] = 'prompt'
    args.out.mkdir(parents=True, exist_ok=True)
    for p in (args.bpp_root, args.bpp_root / 'deps/LIBERO'):
        if str(p) not in sys.path:
            sys.path.append(str(p))
    from omegaconf import OmegaConf
    OmegaConf.register_new_resolver('eval', eval, replace=True)
    for suite, run in GA.kv(args.suite_run).items():
        rows = run_suite(suite, run, args, args.device)
        (args.out / f'loc_rows_{suite}.json').write_text(json.dumps(rows))
        s = summarise(rows)
        (args.out / f'loc_errors_{suite}.json').write_text(json.dumps(s, indent=1))
        print(suite, json.dumps(s, indent=1))


if __name__ == '__main__':
    main()
