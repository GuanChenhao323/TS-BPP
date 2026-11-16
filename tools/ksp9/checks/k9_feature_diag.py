"""K9 feature-level diagnostics before the Stage 0 re-run (v9.1 pre-check). Reads data / checkpoints only.

World vectors are FIXED: the frozen CLIP ViT-B/16 weights of a BPP R1 checkpoint (loaded into the ViT of a ksp9 run so
that the canonical_256 image path, eval transform, mask fill and token layout are exactly the ones v9 uses), applied to
the agentview image with the robot masked (canonical_256 mask, flipped to the loader orientation, dilated 7 px, fill as
the run config), patch tokens -> (a) mean-pooled 768-d, (b) the 14 x 14 patch grid. No trainable projection.
Reference columns: the UNMASKED agentview and the (unmasked) wrist camera through the same frozen ViT.

Check 1 (are events visible?): per chunk i, d_pool[i] = |w_{i+1} - w_i|, d_patch[i] = sum_p |patch_{i+1,p} - patch_{i,p}|,
d_top8[i] = mean of the 8 largest patch changes; teacher boundaries from ksp7.world (ksp9.diagnostics.
teacher_boundary_chunks, the teacher of k9_gate_a.py); recall@K_teacher (+-1 chunk) of the top-K_teacher change chunks and
median(d at teacher boundaries) / median(d elsewhere); one PNG per suite (8 demos, curves + teacher boundaries).
Check 2 (reconstruction landscape): ksp9.events with HARD memberships on the fixed pooled vectors (and the flattened
patch grid): L_rec (variance-normalised) for K = 2 (no interior boundary; last gate forced as in the code), the teacher
segmentation, uniform and random (5 draws) segmentations with the teacher's number of boundaries.

Usage (server, 1 GPU):
  python tools/ksp9/checks/k9_feature_diag.py --bpp-root $BPP_ROOT --r1-checkpoint R1.ckpt \
      --suite-run chain=RUN --suite-run combination=RUN --world-sidecar chain=DIR --world-sidecar combination=DIR \
      --test-manifest-glob chain='GLOB' --test-manifest-glob combination='GLOB' --out OUT [--n-train 20 --test-demos 2]
Writes OUT/k9_feature_diag.json (summary), OUT/demos_<suite>.json (per-demo tables), OUT/feature_curves_<suite>.png.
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

import numpy as np

REPO = Path(__file__).resolve().parents[3]
for sub in ('implementation', 'tools'):
    if str(REPO / sub) not in sys.path:
        sys.path.insert(0, str(REPO / sub))

VIT_TAG = 'prompt_obs_encoder.key_model_map.'
FEATURES = ('masked', 'unmasked', 'wrist')


def kv(items):
    return dict(it.split('=', 1) for it in items or [])


# ------------------------------------------------------------------------------------------------ features
def load_encoder(run_dir, r1_ckpt, bpp_root, device):
    """ksp9 policy of `run_dir` (image path / transforms / mask fill) with the ViT weights of the R1 checkpoint."""
    import dill
    import hydra
    import torch
    # only the run's CONFIG is used (image path, transforms, mask fill, token layout); its trained ksp9 heads are never
    # read by these diagnostics, so the model is instantiated fresh (this also works when the run predates a change of
    # the ksp9 head layout) and receives the R1 ViT weights below
    run_payload = torch.load(str(Path(run_dir) / 'checkpoints' / 'latest.ckpt'), map_location='cpu', pickle_module=dill,
                             weights_only=False)
    cfg = run_payload['cfg']
    run_sd = run_payload['state_dicts'].get('ema_model', run_payload['state_dicts']['model'])
    norm_sd = {k: v for k, v in run_sd.items() if k.startswith('normalizer.')}
    del run_payload, run_sd
    torch.manual_seed(0)
    policy = hydra.utils.instantiate(cfg.model)
    if not norm_sd:
        raise ValueError('run checkpoint has no normalizer state')
    payload = torch.load(str(r1_ckpt), map_location='cpu', pickle_module=dill, weights_only=False)
    sd = payload['state_dicts'].get('ema_model', payload['state_dicts']['model'])
    vit = {k: v for k, v in sd.items() if VIT_TAG in k}
    own = {k for k in policy.state_dict() if VIT_TAG in k}
    if not vit or set(vit) != own:
        raise ValueError(f'R1 ViT keys do not match the ksp9 ViT ({len(vit)} vs {len(own)})')
    res = policy.load_state_dict(vit, strict=False)
    if res.unexpected_keys:
        raise ValueError(f'unexpected keys {res.unexpected_keys[:3]}')
    # the run's (training) normaliser for --normalize prompt, loaded LAST: BPP's policy.load_state_dict rebuilds the
    # normaliser from the given dict (the ViT-only dict above empties it), and LinearNormalizer builds its parameters
    # only through its own load_state_dict
    policy.normalizer.load_state_dict({k[len('normalizer.'):]: v for k, v in norm_sd.items()})
    policy.eval().to(device)
    enc = policy.obs_encoder
    # §15.6.3: the images go through the TRAINING prompt normaliser, and the ViT input is asserted to be
    # CLIP-normalised (the P1b run fed raw [0, 1]); --normalize none reproduces P1b
    enc.ksp9_prompt_norm = policy.normalizer.get_prompt_normalizer() if NORMALIZE[0] == 'prompt' else None
    enc.vit_input_check = NORMALIZE[0] == 'prompt'
    return enc, cfg, len(vit)


NORMALIZE = ['prompt']           # --normalize (set once in main)


def prompt_normalize(enc, key, img):
    norm = getattr(enc, 'ksp9_prompt_norm', None)
    return img if norm is None else norm.normalize({key: img})[key]


def vit_feats(enc, key, img):
    """img (N, 3, H, W) -> (pooled (N, C), patches (N, P, C)) float32 numpy, frozen ViT tokens (prefix dropped)."""
    import torch
    with torch.no_grad():
        out = enc._vit_tokens(key, img, augment=False)
    pre = int(getattr(enc.obs_encoder.prompt_obs_encoder.key_model_map[key], 'num_prefix_tokens', 1))
    patches = out[:, pre:].float()
    return patches.mean(1).cpu().numpy(), patches.cpu().numpy()


def demo_features(enc, ps, pidx, frames, mask_key, device):
    import h5py
    import torch
    from ksp9.data import mask_to_image_orientation
    obs = ps.accessor(pidx)(np.asarray(frames, np.int64))
    agent = prompt_normalize(enc, 'agentview_rgb', torch.as_tensor(obs['agentview_rgb'], device=device).float())
    wrist = prompt_normalize(enc, 'eye_in_hand_rgb', torch.as_tensor(obs['eye_in_hand_rgb'], device=device).float())
    with h5py.File(getattr(ps, 'mask_path', ps.hdf5_path), 'r') as f:
        ds = f[f'data/{ps.demo_key(pidx)}/obs/{mask_key}']
        m = np.stack([np.asarray(ds[int(t)]) for t in frames])
    m = mask_to_image_orientation((m[..., 0] if m.ndim == 4 else m) > 0)
    mask = torch.as_tensor(m, device=device).to(torch.uint8)
    masked_img = enc._world_images(agent, mask)            # dilation / fill exactly as the run config
    return dict(masked=vit_feats(enc, 'agentview_rgb', masked_img), unmasked=vit_feats(enc, 'agentview_rgb', agent),
                wrist=vit_feats(enc, 'eye_in_hand_rgb', wrist)), float(m.mean())


# ------------------------------------------------------------------------------------------------ check 1
def change_curves(pooled, patches):
    dp = np.linalg.norm(np.diff(pooled, axis=0), axis=-1)                          # (N-1,)
    per = np.linalg.norm(np.diff(patches, axis=0), axis=-1)                        # (N-1, P)
    top = np.sort(per, axis=1)[:, -8:].mean(1)
    return dict(d_pool=dp, d_patch=per.sum(1), d_top8=top)


def recall_at_k(d, teacher, tol=1, order='top'):
    """Fraction of teacher boundaries b within tol of a predicted boundary (change index i -> boundary i + 1).
    order 'top': the K_teacher LARGEST changes (the requested metric); 'low': the K_teacher SMALLEST changes
    (reference: completion = the arm slowing / stopping); 'random': chance level, mean over 200 random rankings."""
    if not teacher:
        return None
    k = len(teacher)
    def rec(pred):
        return float(np.mean([np.any(np.abs(pred - b) <= tol) for b in teacher]))
    if order == 'random':
        r = np.random.default_rng(0)
        return float(np.mean([rec(r.permutation(len(d))[:k] + 1) for _ in range(200)]))
    idx = np.argsort(-d if order == 'top' else d, kind='stable')[:k]
    return rec(idx + 1)


def boundary_ratio(d, teacher):
    at = [b - 1 for b in teacher if 0 <= b - 1 < len(d)]
    if not at:
        return None
    rest = np.setdiff1d(np.arange(len(d)), at)
    if not len(rest):
        return None
    den = float(np.median(d[rest]))
    return float(np.median(d[at]) / den) if den > 0 else None


# ------------------------------------------------------------------------------------------------ check 2
def seg_recon(W, bounds, cfg):
    """Variance-normalised L_rec of the hard segmentation with interior boundaries `bounds` (event starts), the last
    gate forced open as in ksp9.events.extract."""
    from ksp9 import events as E
    n = W.shape[0]
    g = np.zeros(n - 1)
    for b in bounds:
        if 1 <= b <= n - 1:
            g[b - 1] = 1.0
    g = E.force_gates(g, bool(cfg.get('force_last_gate', True)))
    c = E.soft_count(g)
    m, logm = E.membership(c, E.kmax_for(c), float(cfg.get('sigma_m', 0.5)), hard=True)
    desc = E.descriptors(W, logm, float(cfg.get('tau_s', 2.0)), mode=str(cfg.get('descriptor_mode', 'rank')))
    rho = E.projection(W, desc['pre'], desc['post'])
    return float(E.recon_loss(W, m, rho, desc['pre'], desc['post'], normalize='variance'))


def check2(W, teacher, cfg, rng):
    n = W.shape[0]
    kt = len(teacher)
    out = dict(K2=seg_recon(W, [], cfg), teacher=seg_recon(W, teacher, cfg))
    pos = np.arange(1, n - 1)                       # free boundary positions (n - 1 is the forced terminal one)
    kk = min(kt, len(pos))
    uni = sorted(set(int(round(x)) for x in np.linspace(0, n - 1, kk + 2)[1:-1])) if kk else []
    out['uniform'] = seg_recon(W, uni, cfg)
    out['random'] = [seg_recon(W, sorted(rng.choice(pos, kk, replace=False).tolist()), cfg) for _ in range(5)] if kk else []
    return out


# ------------------------------------------------------------------------------------------------ main
def demos_for(suite, run_cfg, args, rng):
    from omegaconf import OmegaConf
    from tools.evaluation.evaluate_author_bpp import read_test_records
    paths = [p['path'] if isinstance(p, dict) else p for p in OmegaConf.to_container(run_cfg.task.dataset.manifest_paths)]
    recs = [json.loads(Path(p).read_text()) for p in paths]
    pick = rng.choice(len(recs), min(args.n_train, len(recs)), replace=False)
    out = [('train', recs[int(i)], [0]) for i in sorted(pick)]
    tg = kv(args.test_manifest_glob).get(suite)
    if tg:
        for rec in read_test_records([Path(p) for p in sorted(glob.glob(tg))])[0]:
            out.append(('test', rec, list(range(args.test_demos))))
    for _, rec, _ in out:
        rec['episodes'] = sorted(rec['episodes'], key=lambda e: int(e['demo_key'][5:]))
    return out


def run_suite(suite, run_dir, args, device):
    from omegaconf import OmegaConf
    from ksp.eval import libero_rollout as lr
    from ksp.eval import prompt_transforms as pt
    from ksp7.world import WorldSidecar
    from ksp9 import diagnostics as G
    from ksp9.imagesrc import map_path, swap_rgb_source
    enc, cfg, n_vit = load_encoder(run_dir, args.r1_checkpoint, args.bpp_root, device)
    kcfg = dict(enc.ksp9_cfg)
    root_map = OmegaConf.select(cfg, 'ksp9_data.image_root_map', default=None)
    root_map = OmegaConf.to_container(root_map, resolve=True) if root_map is not None else None
    suffix = OmegaConf.select(cfg, 'ksp9_data.rgb_suffix', default='_256')
    side = WorldSidecar(kv(args.world_sidecar)[suite])
    rng = np.random.default_rng(0)
    rows = []
    for split, rec, idxs in demos_for(suite, cfg, args, rng):
        ps = lr.PromptSource(rec, cfg.shape_meta, roles=['train' if split == 'train' else 'test'],
                             cache_dir=Path(args.out) / f'cache_{suite}', time_protocol='r1_post_action')
        if root_map is not None:
            swap_rgb_source(ps.view, [ps.sampler], root_map, suffix)
            ps.mask_path = map_path(ps.hdf5_path, root_map)
        for i in idxs:
            if i >= ps.n_prompts:
                continue
            acts = ps.raw_actions(i)
            frames = pt.chunk_identity(acts).frames
            uid = ps.episode_uid(i)
            teacher = (G.teacher_boundary_chunks(side.track(uid), acts, ps.raw_lowdim(i, 'ee_pos')[:len(acts)])
                       if uid in side else None)
            feats, mfrac = demo_features(enc, ps, i, frames, args.mask_key, device)
            row = dict(suite=suite, split=split, task=str(rec['task_uid']).split('/')[-1], demo=ps.demo_key(i), uid=uid,
                       n_chunks=int(len(frames)), teacher=teacher, mask_frac=mfrac, check1={}, curves={})
            for name in FEATURES:
                cur = change_curves(*feats[name])
                row['curves'][name] = {k: v.tolist() for k, v in cur.items()}
                row['check1'][name] = {k: dict(recall=recall_at_k(v, teacher or []), ratio=boundary_ratio(v, teacher or []),
                                               recall_low=recall_at_k(v, teacher or [], order='low'),
                                               recall_random=recall_at_k(v, teacher or [], order='random'))
                                       for k, v in cur.items()}
            if teacher and len(frames) >= 3:
                pooled, patches = feats['masked']
                row['check2'] = dict(pooled=check2(pooled.astype(np.float64), teacher, kcfg, rng),
                                     patch=check2(patches.reshape(len(patches), -1).astype(np.float64), teacher, kcfg, rng))
            rows.append(row)
        ps.close()
    return rows, n_vit


def summarise(rows):
    def mean_of(vals):
        v = [x for x in vals if x is not None]
        return (float(np.mean(v)), float(np.std(v)), len(v)) if v else (None, None, 0)
    out = {}
    for split in ('train', 'test', 'all'):
        sel = [r for r in rows if split == 'all' or r['split'] == split]
        s = dict(demos=len(sel), with_teacher=sum(1 for r in sel if r['teacher']),
                 teacher_boundaries_mean=mean_of([len(r['teacher']) for r in sel if r['teacher'] is not None])[0],
                 n_chunks_mean=mean_of([r['n_chunks'] for r in sel])[0], check1={}, check2={})
        for name in FEATURES:
            for k in ('d_pool', 'd_patch', 'd_top8'):
                rc = mean_of([r['check1'][name][k]['recall'] for r in sel])
                ra = [r['check1'][name][k]['ratio'] for r in sel if r['check1'][name][k]['ratio'] is not None]
                s['check1'][f'{name}/{k}'] = dict(recall_mean=rc[0], recall_std=rc[1], n=rc[2],
                                                  ratio_median=float(np.median(ra)) if ra else None,
                                                  recall_low_mean=mean_of([r['check1'][name][k]['recall_low'] for r in sel])[0],
                                                  recall_random_mean=mean_of([r['check1'][name][k]['recall_random'] for r in sel])[0])
        for space in ('pooled', 'patch'):
            c2 = [r['check2'][space] for r in sel if 'check2' in r]
            if not c2:
                continue
            d = {}
            for k in ('K2', 'teacher', 'uniform'):
                m, sd, n = mean_of([c[k] for c in c2])
                d[k] = dict(mean=m, std=sd, n=n)
            rnd = [float(np.mean(c['random'])) for c in c2 if c['random']]
            d['random'] = dict(mean=float(np.mean(rnd)) if rnd else None, std=float(np.std(rnd)) if rnd else None, n=len(rnd))
            t = np.array([c['teacher'] for c in c2]); k2 = np.array([c['K2'] for c in c2])
            u = np.array([c['uniform'] for c in c2]); rr = np.array([np.mean(c['random']) if c['random'] else np.nan for c in c2])
            d['teacher_vs_K2_rel_reduction_of_means'] = float(1 - t.mean() / k2.mean()) if k2.mean() > 0 else None
            d['frac_demos_teacher_lt_uniform'] = float(np.mean(t < u))
            d['frac_demos_teacher_lt_random_mean'] = float(np.nanmean(t < rr))
            s['check2'][space] = d
        out[split] = s
    a = out['all']
    c1 = any((a['check1'][f'masked/{k}']['recall_mean'] or 0) >= 0.6 and (a['check1'][f'masked/{k}']['ratio_median'] or 0) >= 2
             for k in ('d_pool', 'd_patch', 'd_top8'))
    p = a['check2'].get('pooled', {})
    c2 = bool(p) and (p['teacher_vs_K2_rel_reduction_of_means'] or 0) >= 0.3 and \
        p['teacher']['mean'] < p['uniform']['mean'] and p['teacher']['mean'] < (p['random']['mean'] or np.inf)
    out['interpretation'] = dict(check1_pass=bool(c1), check2_pass_pooled=bool(c2),
                                 rule='check1: masked recall@K >= 0.6 and boundary/elsewhere ratio >= 2 for one feature '
                                      'type; check2: L_rec(teacher) <= 0.7 L_rec(K=2) and < uniform and < random (means)')
    return out


def plot(rows, suite, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sel = [r for r in rows if r['teacher']][:8]
    if not sel:
        return
    fig, ax = plt.subplots(len(sel), 1, figsize=(11, 1.9 * len(sel)), sharex=False)
    ax = np.atleast_1d(ax)
    for a, r in zip(ax, sel):
        x = np.arange(1, r['n_chunks'])                         # change into chunk x
        for name, key, st, lab in (('masked', 'd_pool', '-', 'masked pool'), ('masked', 'd_patch', '-', 'masked patch'),
                                   ('masked', 'd_top8', '-', 'masked top8'), ('unmasked', 'd_pool', ':', 'unmasked pool'),
                                   ('wrist', 'd_pool', '--', 'wrist pool')):
            y = np.asarray(r['curves'][name][key]); y = y / (y.max() + 1e-12)
            a.plot(x, y, st, lw=1.2, label=lab)
        for b in r['teacher']:
            a.axvline(b, color='k', lw=1.0, alpha=0.6)
        a.set_title(f"{r['split']} {r['task'][:70]} {r['demo']} (teacher {r['teacher']})", fontsize=7)
        a.tick_params(labelsize=6)
    ax[0].legend(fontsize=6, ncol=5, loc='upper right')
    fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bpp-root', type=Path, required=True)
    ap.add_argument('--r1-checkpoint', type=Path, required=True)
    ap.add_argument('--suite-run', action='append', required=True, help='suite=KSP9 run dir (image path / config)')
    ap.add_argument('--world-sidecar', action='append', required=True)
    ap.add_argument('--test-manifest-glob', action='append', default=[])
    ap.add_argument('--n-train', type=int, default=20)
    ap.add_argument('--test-demos', type=int, default=2)
    ap.add_argument('--mask-key', default='agentview_robot_mask')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--normalize', choices=('prompt', 'none'), default='prompt',
                    help="prompt (default): training prompt normaliser + loud CLIP-range assertion on the ViT input; "
                         "none: raw [0, 1] as the P1b run")
    args = ap.parse_args()
    NORMALIZE[0] = args.normalize
    import torch
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    summary = dict(r1_checkpoint=str(args.r1_checkpoint), normalize=args.normalize, suites={})
    for suite, run in kv(args.suite_run).items():
        rows, n_vit = run_suite(suite, run, args, device)
        (args.out / f'demos_{suite}.json').write_text(json.dumps(rows) + '\n')
        plot(rows, suite, args.out / f'feature_curves_{suite}.png')
        summary['suites'][suite] = dict(run=str(run), vit_tensors_from_r1=n_vit, **summarise(rows))
        print(json.dumps({suite: summary['suites'][suite]['interpretation']}), flush=True)
    (args.out / 'k9_feature_diag.json').write_text(json.dumps(summary, indent=1, default=float) + '\n')


if __name__ == '__main__':
    main()
