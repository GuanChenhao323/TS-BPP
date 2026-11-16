"""Gate G-a (v9 spec §8, Stage 0 offline): event statistics of Stage 0 checkpoints on the canonical_256 demos.

Per suite (one Stage 0 run each) and per split (training tasks / held-out tasks):
  * K per demo (hard gates, identity prompt)                        -> K histogram, K median (Chain must exceed Comb.)
  * boundary Jaccard between the clean prompt and its pause / speed augmentations (training ranges, boundaries mapped
    back to original chunks, +-1 chunk)                              -> min over {pause, speed} >= 0.8
  * teacher boundary recall / precision (+-1 chunk) vs ksp7.world teacher keys from the object-state sidecar
    (metrics only)                                                   -> recall >= 0.8
  * comparator on partner demos D' of the same task: k* accuracy and overshoot against the Hungarian-matched target
    event, rows of unmatched events excluded                          -> acc >= 0.8, overshoot < 15 %
Writes OUT/ga_<suite>.json|md and OUT/gate_a.json|md (spec thresholds; ksp9.diagnostics.gate_a).

v9.2 (extractor: plateau, spec §15.4; ksp9.diagnostics.gate_a_plateau):
  * K_detected (Viterbi plateaus) vs K_teacher (= ceil(teacher boundaries / 2) + 1 = rest states) per demo ->
    medians must agree per suite and split; per-demo exact-match rate reported (spec §15.7)
  * plateau edges (both P->T and T->P) vs teacher boundaries (+-1)  -> recall >= 0.8 (precision of all edges and of
    plateau starts T->P reported)
  * plateau-edge Jaccard clean vs pause / speed (training ranges) -> min >= 0.8; speed_0.5 (eval transform) reported
    separately; pause: edges inside the inserted chunks (+-1) excluded on both sides (§15.6.1)
  * GEOMETRIC localiser (parameter- and threshold-free, §15.9.3; phase-aware §15.11: the partner row's phase from the
    online 1-chunk emission (gates; localizer_phase on) - oracle Viterbi phase and unconstrained reported as
    <mode>_obj_* / <mode>_self_*, with the online-vs-Viterbi phase confusion) on partner demos D', continuous criteria on
    dp = p* - p_target (§15.9.4), p_target per --dp-ref (§15.10: object = k_hat + rho_obj from the simulator's object
    state, validation only, default; self = k_hat + the partner's own arc-length rho); both are always reported: frac(|dp| <= 0.25) >= 0.85, wrong plateau frac(|dp| >= 0.75) < 0.10, overshoot
    frac(dp > 0.25) < 0.15, median |dp| reported; integer k* accuracy kept as a reference column
  World images: obs/<--world-key> robot-invisible renders when the run uses world_image: invisible (fallback: masks,
  with a warning); images are normalised with the policy's prompt normaliser as in training.

Usage (server, 1 GPU):
  python tools/ksp9/k9_gate_a.py --bpp-root $BPP_ROOT --out OUT \
      --suite-run chain=RUN_CHAIN_STAGE0 --suite-run combination=RUN_COMB_STAGE0 \
      [--test-manifest-glob chain='GLOB' --test-manifest-glob combination='GLOB'] \
      [--world-sidecar chain=DIR --world-sidecar combination=DIR] [--demos-per-task 5] [--checkpoint latest.ckpt]
"""

from __future__ import annotations

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import argparse
import glob
import json

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for sub in ('implementation', 'tools'):
    if str(REPO / sub) not in sys.path:
        sys.path.insert(0, str(REPO / sub))


def kv(items):
    out = {}
    for it in items or []:
        k, v = it.split('=', 1)
        out[k] = v
    return out


WARNED = set()
NORMALIZE = ['prompt']           # --normalize (module state: set once in main)
WORLD_CACHE = [None, None]       # --world-cache ROOT, canonical_256 root (§15.13.4)


def demo_world(policy, psource, pidx, frames, mask_key, device, world_key=None):
    """World vectors of chunk frames `frames` of prompt demo pidx (eval transform): robot-invisible renders
    (world_image: invisible and obs/<world_key> present) or masked agentview; images normalised like training."""
    import h5py
    import torch
    enc = policy.obs_encoder
    obs = psource.accessor(pidx)(np.asarray(frames, np.int64))
    img = torch.as_tensor(obs[enc.world_key], device=device).float()
    if NORMALIZE[0] == 'prompt':
        img = policy.normalizer.get_prompt_normalizer().normalize({enc.world_key: img})[enc.world_key]
    from ksp9.data import mask_to_image_orientation
    # masks / world renders live in the canonical_256 file (mask_path, set like eval_run --image-root) in the raw
    # robosuite orientation; the prompt images come upright through the BPP loader -> flip like training / eval
    path = getattr(psource, 'mask_path', psource.hdf5_path)
    if WORLD_CACHE[0] and enc.ksp9_cfg.get('world_image') in ('invisible', 'masked_plate'):
        # §15.13.4: world features from the cache (patch_space forced to proj in run_suite)
        from ksp9 import world_cache as WC
        from ksp9.policy import CachedWorld, signature_digest
        cpath = WC.cache_path(path, WORLD_CACHE[1], WORLD_CACHE[0])
        sig = WC.read_signature(cpath) if cpath.exists() else None
        if sig is not None:
            with h5py.File(cpath, 'r') as fc:
                W, Wp = WC.read_frames(fc, psource.demo_key(pidx), [int(t) for t in frames])
            cw = CachedWorld(torch.as_tensor(W, device=device), torch.as_tensor(Wp, device=device),
                             torch.as_tensor(signature_digest(sig)))
            return enc.world_vectors(img, None, augment=False, world=cw)
        if cpath not in WARNED:
            WARNED.add(cpath)
            print(f'WARNING G-a: no world cache file {cpath}: online world branch')
    with h5py.File(path, 'r') as f:
        g = f[f'data/{psource.demo_key(pidx)}/obs']
        if world_key and enc.ksp9_cfg.get('world_image') in ('invisible', 'masked_plate'):
            if world_key in g:
                w = np.stack([np.asarray(g[world_key][int(t)]) for t in frames]).transpose(0, 3, 1, 2)
                w = mask_to_image_orientation(w.astype(np.uint8))
                w = policy.normalize_world(w, prompt_side=True) if NORMALIZE[0] == 'prompt' else \
                    torch.as_tensor(w, device=device).float() / 255.0
                return enc.world_vectors(img, None, augment=False, world=w)
            if path not in WARNED:
                WARNED.add(path)
                print(f'WARNING G-a: world_image=invisible but obs/{world_key} missing in {path}: masks used')
        m = np.stack([np.asarray(g[mask_key][int(t)]) for t in frames])
    m = mask_to_image_orientation((m[..., 0] if m.ndim == 4 else m) > 0)
    m = torch.as_tensor(m, device=device).to(torch.uint8)
    W, Wp = enc.world_vectors(img, m, augment=False)
    return W, Wp


def run_suite(suite, run_dir, args, device):
    import torch
    from omegaconf import OmegaConf
    from ksp.eval import libero_rollout as lr
    from ksp.eval import prompt_transforms as pt
    from ksp9 import augment as A
    from ksp9 import config as C
    from ksp9 import diagnostics as G
    from ksp9 import events as E
    from ksp9 import locate as L
    from ksp9 import match as M

    ckpt = Path(run_dir) / 'checkpoints' / args.checkpoint
    # the encoder is rebuilt from the run's own config: a v9.1 Stage 0 checkpoint (world_proj: fixed) regenerates the
    # same seeded fixed world head, so G-a reads exactly the features Stage 0 was trained on
    policy, cfg, info = lr.load_policy('ksp9', ckpt, args.bpp_root, state_key='auto')
    policy.eval().to(device)
    enc = policy.obs_encoder
    enc.vit_input_check = NORMALIZE[0] == 'prompt'          # §15.6.3: fail loudly on a non-normalised ViT input
    if WORLD_CACHE[0] or args.patch_space == 'proj':
        enc.ksp9_cfg['patch_space'] = 'proj'                # the cache's patch space (§15.13.4)
        enc._cache_sig_digest = None
    shape_meta = cfg.shape_meta
    tc = dict(policy.ksp9_train_cfg)
    # training tasks: the run's converter manifests (episodes of role 'train'; this includes the training tasks' demos
    # outside the 20-demo low-data subset, i.e. unseen demos of seen tasks)
    paths = [p['path'] if isinstance(p, dict) else p for p in OmegaConf.to_container(cfg.task.dataset.manifest_paths)]
    splits = {'train': [json.loads(Path(p).read_text()) for p in paths]}
    for rec in splits['train']:
        rec['episodes'] = sorted(rec['episodes'], key=lambda e: int(e['demo_key'][5:]))
    tglob = kv(args.test_manifest_glob).get(suite)
    if tglob:
        from tools.evaluation.evaluate_author_bpp import read_test_records
        splits['test'] = read_test_records([Path(p) for p in sorted(glob.glob(tglob))])[0]
    sidecar = None
    sdir = kv(args.world_sidecar).get(suite)
    if sdir:
        from ksp7.world import WorldSidecar
        sidecar = WorldSidecar(sdir)
    from ksp9.imagesrc import map_path, swap_rgb_source
    root_map = OmegaConf.select(cfg, 'ksp9_data.image_root_map', default=None)
    root_map = OmegaConf.to_container(root_map, resolve=True) if root_map is not None else None
    rgb_suffix = OmegaConf.select(cfg, 'ksp9_data.rgb_suffix', default='_256')
    rng = np.random.default_rng(0)
    out = {}
    cache = Path(args.out) / f'cache_{suite}'
    plateau = getattr(enc, 'extractor', 'gates') == 'plateau'
    gate_mode = 'online' if enc.ksp9_cfg.get('localizer_phase', 'static_only') != 'off' else 'off'   # §15.11
    kinds = ('pause', 'speed', 'speed_0.5') if plateau else ('pause', 'speed')
    wkey = args.world_key

    def edges(ev):
        return [int(b) for b in (ev['edges'] if plateau else E.boundaries(ev))]

    for split, records in splits.items():
        Ks, Kt, Kexact, jac = [], [], [], {k: [] for k in kinds}
        rec_tp = rec_ref = rec_pred = 0
        st_tp = st_pred = 0
        loc_rows = []
        mode_rows = {}                        # §15.11: p*, p_self, p_obj per phase source
        conf = np.zeros((2, 2), np.int64)     # online static / changing (rows) x Viterbi static / changing (cols)
        for record in records[:args.max_tasks]:
            role = 'train' if split == 'train' else 'test'
            ps = lr.PromptSource(record, shape_meta, roles=[role], cache_dir=cache, time_protocol='r1_post_action')
            if root_map is not None:            # prompt RGB + masks from canonical_256, exactly as eval_run --image-root
                swap_rgb_source(ps.view, [ps.sampler], root_map, rgb_suffix)
                ps.mask_path = map_path(ps.hdf5_path, root_map)
            idxs = list(range(min(args.demos_per_task, ps.n_prompts)))
            evs = {}
            with torch.no_grad():
                for i in idxs:
                    acts = ps.raw_actions(i)
                    cp = pt.chunk_identity(acts)
                    W, Wp = demo_world(policy, ps, i, cp.frames, args.mask_key, device, wkey)
                    ev = enc.events(W, Wp, stochastic=False)
                    evs[i] = (W, ev, np.asarray(cp.frames, np.int64), ps.episode_uid(i), Wp)
                    Ks.append(int(ev['K_hard']))
                    clean_b = edges(ev)
                    for kind in kinds:
                        cpa = pt.global_speed(acts, 0.5) if kind == 'speed_0.5' else A.augment(acts, kind, rng)
                        Wa, Wpa = demo_world(policy, ps, i, cpa.frames, args.mask_key, device, wkey)
                        eva = enc.events(Wa, Wpa, stochastic=False)
                        if plateau and kind == 'pause':       # §15.6.1: edges inside inserted chunks excluded
                            jac[kind].append(G.pause_excluded_jaccard(clean_b, edges(eva), A.inserted_chunk_mask(cpa),
                                                                      A.chunk_source_chunks(cpa)))
                            continue
                        mapped = G.map_boundaries(edges(eva), A.chunk_source_chunks(cpa))
                        jac[kind].append(G.boundary_jaccard(clean_b, mapped))
                    if sidecar is not None and ps.episode_uid(i) in sidecar:
                        tb = G.teacher_boundary_chunks(sidecar.track(ps.episode_uid(i)), acts,
                                                       ps.raw_lowdim(i, 'ee_pos')[:len(acts)])
                        # Fable 2026-10-16 (spec §15.7): under the plateau model K counts world REST states =
                        # grasp/release PAIRS + 1 (one change phase per pair), not segments between boundaries
                        Kt.append((len(tb) + 1) // 2 + 1)
                        Kexact.append(int(ev['K_hard']) == (len(tb) + 1) // 2 + 1)
                        r = G.recall_precision(clean_b, tb)
                        rec_tp += r['tp']; rec_ref += r['n_ref']; rec_pred += r['n_pred']
                        if plateau:
                            r2 = G.recall_precision(G.plateau_starts(ev['phase']), tb)
                            st_tp += r2['tp']; st_pred += r2['n_pred']
                for a, b in zip(idxs, idxs[1:] + idxs[:1]):
                    if a == b:
                        continue
                    (Wa_, ea, _, _, _), (Wb_, eb, frames_b, uid_b, Wpb_) = evs[a], evs[b]
                    # matching as at the END of training (v9.1 curriculum: hungarian_adaptive)
                    tcm = dict(tc, lambda_state=float(tc.get('plateau_lambda_state', 0.0))) if plateau else tc
                    inv = M.inv_loss(ea, eb, tcm, Wa_, Wb_, mode=C.match_mode_at(int(tc['stage']), 1.0, tc))
                    r2p = M.partner_to_prompt(inv['pairs'], int(eb['K_hard']))
                    tgt, mk, kh = L.comparator_targets(eb['k'], eb['rho'], r2p, int(ea['K_hard']))
                    rho_b = np.asarray(eb['rho'].detach().float().cpu() if hasattr(eb['rho'], 'detach') else eb['rho'])
                    modes = {}
                    if plateau:                       # spec §15.9.3 / §15.11: nearest point on the prompt path
                        # phase of the partner rows: online (1-chunk emission, prompt's sigma0; gates), oracle (the
                        # row's own Viterbi phase; upper bound), off (unconstrained, §15.9)
                        st_on = enc.online_static_rows(Wb_, Wpb_, ea)
                        st_or = np.asarray(eb['phase']) == 0
                        conf += np.asarray([[np.sum(st_on[mk] & st_or[mk]), np.sum(st_on[mk] & ~st_or[mk])],
                                            [np.sum(~st_on[mk] & st_or[mk]), np.sum(~st_on[mk] & ~st_or[mk])]])
                        for mode, st in (('online', st_on), ('oracle', st_or), ('off', None)):
                            # §15.12.B: in the localiser's metric (task-weighted by the prompt's change map)
                            geo = enc.geo_localize(Wb_, Wpb_, ea, st)
                            modes[mode] = (np.asarray(geo['k_star']), np.asarray(geo['p_t']))
                        kstar, pstar = modes[gate_mode]
                    else:
                        s = enc.ksp9_comp(Wb_, ea['pre'], ea['post'], ea['reg'])
                        loc = L.localize(Wb_, s, ea['pre'], ea['post'])
                        kstar = np.asarray(loc['k_star'])
                        pstar = kstar + loc['rho_t'].detach().float().cpu().numpy()
                    # (k*, k_hat, p*, p_target = k_hat + rho' of the partner row mapped to the prompt)
                    # §15.10 object-state reference (validation only): p_obj = k_hat + rho_obj of the partner row
                    rho_obj = np.full(len(rho_b), np.nan)
                    if plateau and sidecar is not None and uid_b in sidecar:
                        rho_obj = G.object_rho(sidecar.track(uid_b), frames_b, np.asarray(eb['phase']),
                                               np.asarray(eb['k']))
                    loc_rows += [(int(kstar[r]), int(kh[r]), float(pstar[r]), float(kh[r] + rho_b[r]),
                                  float(kh[r] + rho_obj[r])) for r in np.flatnonzero(mk)]
                    for mode, (ks_, ps_) in modes.items():
                        mode_rows.setdefault(mode, []).extend(
                            (float(ps_[r]), float(kh[r] + rho_b[r]), float(kh[r] + rho_obj[r]))
                            for r in np.flatnonzero(mk))
            ps.close()
        e = np.asarray([r[0] - r[1] for r in loc_rows]) if loc_rows else np.zeros(0)
        lr_ = np.asarray([r[2:] for r in loc_rows], np.float64).reshape(-1, 3)       # p*, p_self, p_obj
        dp_self = lr_[:, 0] - lr_[:, 1]
        has_obj = np.isfinite(lr_[:, 2])
        ref = args.dp_ref
        if ref == 'object' and len(lr_) and not has_obj.any():
            print(f'WARNING G-a ({suite}/{split}): dp_ref=object but no object-state reference (no sidecar rows): '
                  f'dp_ref=self used')
            ref = 'self'
        dp = dp_self if ref == 'self' else (lr_[has_obj, 0] - lr_[has_obj, 2])
        out[split] = dict(K=G.k_histogram(Ks), jaccard_pause=float(np.mean(jac['pause'])) if jac['pause'] else None,
                          jaccard_speed=float(np.mean(jac['speed'])) if jac['speed'] else None,
                          teacher_recall=rec_tp / rec_ref if rec_ref else None,
                          teacher_precision=rec_tp / rec_pred if rec_pred else None,
                          k_acc=float((e == 0).mean()) if len(e) else None,              # reference column
                          overshoot=float((e > 0).mean()) if len(e) else None, loc_rows=int(len(e)),
                          dp_ref=ref, **G.dp_metrics(dp),                              # §15.9.4 criteria
                          **{f'self_{k}': v for k, v in G.dp_metrics(dp_self).items()},
                          **G.object_ref_metrics(lr_[:, 0], lr_[:, 1], lr_[:, 2]))
        if plateau:
            for mode, rws in mode_rows.items():            # every phase source, against both references
                arr = np.asarray(rws, np.float64).reshape(-1, 3)
                fin = np.isfinite(arr[:, 2])
                out[split].update({f'{mode}_obj_{k}': v for k, v in G.dp_metrics(arr[fin, 0] - arr[fin, 2]).items()})
                out[split].update({f'{mode}_self_{k}': v for k, v in G.dp_metrics(arr[:, 0] - arr[:, 1]).items()})
            n_conf = max(1, int(conf.sum()))
            out[split].update(phase_gate=gate_mode, phase_confusion=conf.tolist(),
                              phase_agreement=float(np.trace(conf)) / n_conf,
                              phase_online_static_frac=float(conf[0].sum()) / n_conf,
                              phase_viterbi_static_frac=float(conf[:, 0].sum()) / n_conf)
            out[split].update(K_teacher=G.k_histogram(Kt),
                              K_exact_match=(float(sum(Kexact)) / len(Kexact)) if Kexact else None,
                              jaccard_speed_0_5=float(np.mean(jac['speed_0.5'])) if jac['speed_0.5'] else None,
                              teacher_precision_starts=st_tp / st_pred if st_pred else None)
    G.write_report(args.out, f'ga_{suite}', dict(checkpoint=str(ckpt), world_proj=enc.ksp9_cfg['world_proj'],
                                                 extractor=getattr(enc, 'extractor', 'gates'),
                                                 world_image=enc.ksp9_cfg.get('world_image'), normalize=NORMALIZE[0],
                                                 localizer_metric=enc.ksp9_cfg.get('localizer_metric'),
                                                 localizer_phase=enc.ksp9_cfg.get('localizer_phase'),
                                                 patch_space=enc.ksp9_cfg.get('patch_space'), world_cache=WORLD_CACHE[0],
                                                 **{f'{s}_{k}': v for s, d in out.items() for k, v in d.items()}))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bpp-root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--suite-run', action='append', required=True, help='suite=STAGE0_RUN_DIR')
    ap.add_argument('--test-manifest-glob', action='append', default=[], help='suite=GLOB of held-out manifests')
    ap.add_argument('--world-sidecar', action='append', default=[], help='suite=DIR (tools/ksp7/gen_k8_world_sidecar.py)')
    ap.add_argument('--checkpoint', default='latest.ckpt')
    ap.add_argument('--mask-key', default='agentview_robot_mask')
    ap.add_argument('--world-key', default='agentview_world_256', help='v9.2 robot-invisible renders (obs key)')
    ap.add_argument('--normalize', choices=('prompt', 'none'), default='prompt',
                    help="prompt: the training prompt normaliser + assertion that the ViT input is CLIP-normalised "
                         "(fails loudly); none: raw [0, 1] images as in P1b (comparison only)")
    ap.add_argument('--world-cache', default=None,
                    help='§15.13.4: world-feature cache root (forces patch_space proj; online for files it lacks)')
    ap.add_argument('--data-root-256', default='/data/guanchenhao/ts_bpp/data/canonical_256')
    ap.add_argument('--patch-space', choices=('proj',), default=None,
                    help='online G-a in the cache patch space (the equivalence partner of --world-cache)')
    ap.add_argument('--dp-ref', choices=('object', 'self'), default='object',
                    help="§15.10: reference of dp for the localisation criteria. object (default, SIMULATION "
                         "VALIDATION ONLY): p_obj = k_hat + rho_obj from the object-state sidecar; self: k_hat + the "
                         "partner's own arc-length rho (§15.9)")
    ap.add_argument('--demos-per-task', type=int, default=5)
    ap.add_argument('--max-tasks', type=int, default=10 ** 6)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()
    NORMALIZE[0] = args.normalize
    WORLD_CACHE[0], WORLD_CACHE[1] = args.world_cache, args.data_root_256
    if args.normalize == 'none':
        print('WARNING G-a: --normalize none (raw [0, 1] images, P1b comparison only; not a gate result)')
    args.out.mkdir(parents=True, exist_ok=True)
    for p in (args.bpp_root, args.bpp_root / 'deps/LIBERO'):
        if str(p) not in sys.path:
            sys.path.append(str(p))
    from omegaconf import OmegaConf
    OmegaConf.register_new_resolver('eval', eval, replace=True)
    from ksp9 import diagnostics as G
    res = {s: run_suite(s, d, args, args.device) for s, d in kv(args.suite_run).items()}

    def pick(split, key, suite=None, agg=min):
        vals = [res[s][split][key] for s in res if (suite is None or s == suite) and split in res[s]
                and res[s][split].get(key) is not None]
        return agg(vals) if vals else None
    if any('K_teacher' in d.get('train', {}) for d in res.values()):       # v9.2 plateau extractor, spec §15.4
        def med(suite, key):
            return (res.get(suite, {}).get('train', {}).get(key) or {}).get('median')
        def medt(suite, key):
            return (res.get(suite, {}).get('test', {}).get(key) or {}).get('median')
        stats = dict(K_median_chain=med('chain', 'K'), K_teacher_median_chain=med('chain', 'K_teacher'),
                     K_median_combination=med('combination', 'K'),
                     K_teacher_median_combination=med('combination', 'K_teacher'),
                     K_median_chain_heldout=medt('chain', 'K'), K_teacher_median_chain_heldout=medt('chain', 'K_teacher'),
                     K_median_combination_heldout=medt('combination', 'K'),
                     K_teacher_median_combination_heldout=medt('combination', 'K_teacher'),
                     K_exact_match_chain=pick('train', 'K_exact_match', suite='chain'),
                     K_exact_match_combination=pick('train', 'K_exact_match', suite='combination'),
                     K_exact_match_chain_heldout=pick('test', 'K_exact_match', suite='chain'),
                     K_exact_match_combination_heldout=pick('test', 'K_exact_match', suite='combination'),
                     jaccard=min([v for v in (pick('train', 'jaccard_pause'), pick('train', 'jaccard_speed'))
                                  if v is not None], default=None),
                     jaccard_speed_0_5=pick('train', 'jaccard_speed_0_5'),
                     recall=pick('train', 'teacher_recall'), precision=pick('train', 'teacher_precision'),
                     precision_starts=pick('train', 'teacher_precision_starts'),
                     dp_ref=pick('train', 'dp_ref', agg=lambda v: ','.join(sorted(set(v)))),
                     **{f'{m}_obj_dp_within{sfx}': pick(sp, f'{m}_obj_dp_within')
                        for m in ('online', 'oracle', 'off') for sp, sfx in (('train', ''), ('test', '_heldout'))},
                     obj_within_star=pick('train', 'obj_within_star'), obj_within_self=pick('train', 'obj_within_self'),
                     obj_within_star_heldout=pick('test', 'obj_within_star'),
                     obj_within_self_heldout=pick('test', 'obj_within_self'),
                     dp_median=pick('train', 'dp_median', agg=max), dp_within=pick('train', 'dp_within'),
                     dp_wrong=pick('train', 'dp_wrong', agg=max), dp_overshoot=pick('train', 'dp_overshoot', agg=max),
                     dp_median_heldout=pick('test', 'dp_median', agg=max), dp_within_heldout=pick('test', 'dp_within'),
                     dp_wrong_heldout=pick('test', 'dp_wrong', agg=max),
                     dp_overshoot_heldout=pick('test', 'dp_overshoot', agg=max),
                     k_acc=pick('train', 'k_acc'), overshoot=pick('train', 'overshoot', agg=max),
                     k_acc_heldout=pick('test', 'k_acc'), overshoot_heldout=pick('test', 'overshoot', agg=max),
                     recall_heldout=pick('test', 'teacher_recall'))
        G.write_report(args.out, 'gate_a', stats, G.gate_a_plateau(stats))
        print(json.dumps(dict(stats=stats, gate=G.gate_a_plateau(stats)), indent=2, default=str))
        return
    stats = dict(K_median_chain=(res.get('chain', {}).get('train', {}).get('K') or {}).get('median'),
                 K_median_combination=(res.get('combination', {}).get('train', {}).get('K') or {}).get('median'),
                 jaccard=min([v for v in (pick('train', 'jaccard_pause'), pick('train', 'jaccard_speed')) if v is not None],
                             default=None),
                 recall=pick('train', 'teacher_recall'),
                 k_acc=pick('train', 'k_acc'), overshoot=pick('train', 'overshoot', agg=max),
                 k_acc_heldout=pick('test', 'k_acc'), overshoot_heldout=pick('test', 'overshoot', agg=max))
    G.write_report(args.out, 'gate_a', stats, G.gate_a(stats))
    print(json.dumps(dict(stats=stats, gate=G.gate_a(stats)), indent=2, default=str))


if __name__ == '__main__':
    main()
