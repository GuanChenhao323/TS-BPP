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

Usage (server, 1 GPU):
  python tools/ksp9/k9_gate_a.py --bpp-root $BPP_ROOT --out OUT \
      --suite-run chain=RUN_CHAIN_STAGE0 --suite-run combination=RUN_COMB_STAGE0 \
      [--test-manifest-glob chain='GLOB' --test-manifest-glob combination='GLOB'] \
      [--world-sidecar chain=DIR --world-sidecar combination=DIR] [--demos-per-task 5] [--checkpoint latest.ckpt]
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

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


def demo_world(enc, psource, pidx, frames, mask_key, device):
    """World vectors of chunk frames `frames` of prompt demo pidx (masked agentview, eval transform)."""
    import h5py
    import torch
    obs = psource.accessor(pidx)(np.asarray(frames, np.int64))
    img = torch.as_tensor(obs[enc.world_key], device=device).float()
    from ksp9.data import mask_to_image_orientation
    # masks live in the canonical_256 file (mask_path, set like eval_run --image-root) in the raw robosuite
    # orientation; the prompt images come upright through the BPP loader -> flip like training / eval
    with h5py.File(getattr(psource, 'mask_path', psource.hdf5_path), 'r') as f:
        ds = f[f'data/{psource.demo_key(pidx)}/obs/{mask_key}']
        m = np.stack([np.asarray(ds[int(t)]) for t in frames])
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
        from evaluate_author_bpp import read_test_records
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
    for split, records in splits.items():
        Ks, jac = [], {'pause': [], 'speed': []}
        rec_tp = rec_ref = rec_pred = 0
        loc_rows = []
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
                    W, Wp = demo_world(enc, ps, i, cp.frames, args.mask_key, device)
                    ev = enc.events(W, Wp, stochastic=False)
                    evs[i] = (W, ev)
                    Ks.append(int(ev['K_hard']))
                    clean_b = E.boundaries(ev).tolist()
                    for kind in ('pause', 'speed'):
                        cpa = A.augment(acts, kind, rng)
                        Wa, Wpa = demo_world(enc, ps, i, cpa.frames, args.mask_key, device)
                        eva = enc.events(Wa, Wpa, stochastic=False)
                        mapped = G.map_boundaries(E.boundaries(eva), A.chunk_source_chunks(cpa))
                        jac[kind].append(G.boundary_jaccard(clean_b, mapped))
                    if sidecar is not None and ps.episode_uid(i) in sidecar:
                        tb = G.teacher_boundary_chunks(sidecar.track(ps.episode_uid(i)), acts,
                                                       ps.raw_lowdim(i, 'ee_pos')[:len(acts)])
                        r = G.recall_precision(clean_b, tb)
                        rec_tp += r['tp']; rec_ref += r['n_ref']; rec_pred += r['n_pred']
                for a, b in zip(idxs, idxs[1:] + idxs[:1]):
                    if a == b:
                        continue
                    (Wa_, ea), (Wb_, eb) = evs[a], evs[b]
                    # matching as at the END of training (v9.1 curriculum: hungarian_adaptive)
                    inv = M.inv_loss(ea, eb, tc, Wa_, Wb_, mode=C.match_mode_at(int(tc['stage']), 1.0, tc))
                    r2p = M.partner_to_prompt(inv['pairs'], int(eb['K_hard']))
                    s = enc.ksp9_comp(Wb_, ea['pre'], ea['post'], ea['reg'])
                    tgt, mk, kh = L.comparator_targets(eb['k'], eb['rho'], r2p, int(ea['K_hard']))
                    pi = L.first_unmet(s).float().cpu().numpy()
                    loc_rows += [(int(pi[r].argmax()), int(kh[r])) for r in np.flatnonzero(mk)]
            ps.close()
        e = np.asarray([p - t for p, t in loc_rows]) if loc_rows else np.zeros(0)
        out[split] = dict(K=G.k_histogram(Ks), jaccard_pause=float(np.mean(jac['pause'])) if jac['pause'] else None,
                          jaccard_speed=float(np.mean(jac['speed'])) if jac['speed'] else None,
                          teacher_recall=rec_tp / rec_ref if rec_ref else None,
                          teacher_precision=rec_tp / rec_pred if rec_pred else None,
                          k_acc=float((e == 0).mean()) if len(e) else None,
                          overshoot=float((e > 0).mean()) if len(e) else None, loc_rows=int(len(e)))
    G.write_report(args.out, f'ga_{suite}', dict(checkpoint=str(ckpt), world_proj=enc.ksp9_cfg['world_proj'], **{f'{s}_{k}': v for s, d in out.items()
                                                                         for k, v in d.items()}))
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
    ap.add_argument('--demos-per-task', type=int, default=5)
    ap.add_argument('--max-tasks', type=int, default=10 ** 6)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()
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
