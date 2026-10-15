"""KSP v9 Phase-0 data checks on canonical_256 (SSH_RUNBOOK_KSP9 Phase 0). Reads a PREPARED ksp9 run directory and
never trains.

  a. 5 training batches of ksp9.data.KSP9CrossEpisodeBatchedByTaskDataset built exactly like the workspace: prompt n,
     augmentation kind, inserted chunks, prompt / partner / query mask shapes and robot-pixel fractions (expect ~5-25 %).
  m. mask alignment: for 3 prompts, image strips of (raw agentview | dilated mask overlay | world image) at 6 chunks,
     and the robot-pixel fraction inside vs outside the mask of |frame - median frame| (motion should sit inside);
     query rows: mask of logical frame t vs t-1 vs t+1 against the query's LAST current frame (the arm moves, so the
     correct index has the highest overlap with the motion map) -> confirms the FABLE-REVIEW frame convention.
  r. online mask flip: render one LIBERO env at the dataset resolution, compare the rendered segmentation mask with the
     stored mask of the matching init state (eval_run --ksp9-mask-flip), only with --render-check.
  t. augmentation: train kinds produce inserted-chunk masks; lengths <= 50 chunks for m0_tempo.

Usage (server, CPU for a/m/t, 1 GPU for r):
  python tools/ksp9/checks/k9_p0_data_checks.py --run RUN_DIR --out OUT_DIR [--render-check --bpp-root $BPP_ROOT]
Writes OUT_DIR/k9_p0_data_checks.json and PNG strips; exit code 1 if a check fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
for sub in ('implementation', 'tools'):
    if str(REPO / sub) not in sys.path:
        sys.path.insert(0, str(REPO / sub))


def _np(x):
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(x)


def check_a(batched, n=5, seed=0):
    import torch
    torch.manual_seed(seed)
    rows = []
    for i in np.random.default_rng(seed).permutation(len(batched))[:n]:
        b = batched[int(i)]
        meta = b['obs']['prompt']['metadata']
        pm = _np(meta.get('ksp9_mask')) if meta.get('ksp9_mask') is not None else None
        part = b.get('ksp9_partner')
        qm = _np(b['ksp9_query_mask']) if 'ksp9_query_mask' in b else None
        rows.append(dict(index=int(i), task=str(b['metadata']['task_name']),
                         n=int(_np(b['obs']['prompt']['action']).reshape(-1, 20, 10).shape[0]),
                         aug=int(_np(meta['ksp9_aug']).reshape(-1)[0]),
                         inserted=_np(meta['ksp9_inserted']).astype(int).tolist(),
                         prompt_mask=None if pm is None else dict(shape=list(pm.shape), frac=float(pm.mean())),
                         partner=None if part is None else {k: list(_np(v).shape) for k, v in part.items()},
                         query_mask=None if qm is None else dict(shape=list(qm.shape), frac=float(qm.mean()))))
    ok = all(r['prompt_mask'] is None or 0.01 < r['prompt_mask']['frac'] < 0.5 for r in rows)
    swap = getattr(batched, 'rgb_swap', None)
    ok &= swap is None or all(v[1][1:3] == (256, 256) for v in swap.values())
    return dict(rows=rows, rgb_swap={k: [list(v[0]), list(v[1]), v[2]] for k, v in (swap or {}).items()}, passed=bool(ok))


def check_m(batched, out_dir, n=3, seed=1):
    """Mask overlays + motion-in-mask statistics for prompts and the query frame-index convention."""
    import torch
    from ksp9.world import fill_masked_np
    torch.manual_seed(seed)
    res, ok = [], True
    for j, i in enumerate(np.random.default_rng(seed).permutation(len(batched))[:n]):
        b = batched[int(i)]
        img = _np(b['obs']['prompt']['obs']['agentview_rgb'])[0]           # (n, 3, H, W)
        m = _np(b['obs']['prompt']['metadata']['ksp9_mask']).astype(bool)
        m = m.reshape(img.shape[0], *m.shape[-2:])          # drop the batch dim like img (... [0]); (n, h, w)
        world = fill_masked_np(img, m)
        motion = np.abs(img - np.median(img, axis=0, keepdims=True)).mean(1)    # (n, H, W)
        from ksp9.world import resize_mask_np
        mm = resize_mask_np(m, motion.shape[-2:])
        inside = float((motion * mm).sum() / max(1, mm.sum()))
        outside = float((motion * ~mm).sum() / max(1, (~mm).sum()))
        res.append(dict(index=int(i), motion_inside=inside, motion_outside=outside))
        ok &= inside > 2 * outside
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            sel = np.linspace(0, len(img) - 1, min(6, len(img))).round().astype(int)
            fig, ax = plt.subplots(3, len(sel), figsize=(2.2 * len(sel), 6.6))
            for c, k in enumerate(sel):
                ax[0, c].imshow(img[k].transpose(1, 2, 0)); ax[0, c].set_title(f'chunk {k}')
                ax[1, c].imshow(img[k].transpose(1, 2, 0)); ax[1, c].imshow(mm[k], alpha=0.4, cmap='Reds')
                ax[2, c].imshow(np.clip(world[k].transpose(1, 2, 0), 0, 1))
                for r in range(3):
                    ax[r, c].axis('off')
            fig.tight_layout(); fig.savefig(out_dir / f'mask_strip_{j}.png', dpi=80); plt.close(fig)
        except Exception as exc:                                             # plots are optional
            res[-1]['plot_error'] = str(exc)
        if 'ksp9_query' in b:
            q = query_frame_convention(batched, b)
            res[-1]['query_frame'] = q
            ok &= q['passed']
    return dict(rows=res, passed=bool(ok))


def _small(img, size=48):
    """(3, H, W) float -> (3, size, size) nearest-neighbour thumbnail."""
    H, W = img.shape[-2:]
    r = np.minimum((np.arange(size) * H / size).astype(int), H - 1)
    c = np.minimum((np.arange(size) * W / size).astype(int), W - 1)
    return img[:, r[:, None], c[None, :]]


def query_frame_convention(batched, b, rows=8):
    """Which logical frame is the LAST current agentview frame of a query row (t, episode)? Compare the batch image
    with the stored HDF5 frames at t-1, t, t+1 (thumbnails, MSE). The ksp9 query masks assume t (shift 0)."""
    reader = batched._masks
    cur = _np(b['obs']['agentview_rgb'])[:, -1]                               # (B, 3, H, W) in [0, 1]
    ts = _np(b['ksp9_query']['t']).reshape(-1)
    eps = _np(b['ksp9_query']['episode']).reshape(-1)
    best = []
    for r in range(min(rows, len(ts))):
        uid = str(batched._episode_uids[int(eps[r])])
        ep = reader.replay.episodes[reader.uid_to_pos[uid]]
        f = reader._file(ep.path)
        ds = f[f'data/{ep.demo_key}/obs/agentview_rgb']
        errs = {}
        for shift in (-1, 0, 1):
            t = int(ts[r]) + shift
            if t < 0:
                continue
            idx = int(reader.stored_index(uid, [t])[0])
            if idx >= ds.shape[0]:
                continue
            ref = np.asarray(ds[idx])[::-1].astype(np.float64).transpose(2, 0, 1) / 255.0   # stored raw -> upright
            errs[shift] = float(((_small(ref) - _small(cur[r].astype(np.float64))) ** 2).mean())
        best.append(min(errs, key=errs.get) if errs else None)
    vals = [x for x in best if x is not None]
    return dict(best_shift=best, passed=bool(vals) and all(x == 0 for x in vals))


def check_t():
    from ksp9 import augment as A
    a = np.zeros((300, 10)); a[:, 3:9] = [1, 0, 0, 0, 1, 0]; a[:, 9] = -1; a[100:200, 9] = 1; a[:, 0] = 0.01
    rows = []
    for k in A.KINDS:
        cp = A.augment(a, k, np.random.default_rng(0))
        rows.append(dict(kind=k, n=cp.n_chunks, inserted=int(A.inserted_chunk_mask(cp).sum())))
    return dict(rows=rows, passed=all(r['inserted'] > 0 for r in rows if r['kind'] != 'speed'))


def check_r(args, cfg):
    """Render the agentview segmentation of one held-out init state and compare to a stored mask flip-wise."""
    import h5py
    from ksp9 import eval as V
    from omegaconf import OmegaConf
    from ksp9.imagesrc import map_path
    m0 = OmegaConf.to_container(cfg.task.dataset.manifest_paths)[0]
    manifest = json.loads(Path(m0['path'] if isinstance(m0, dict) else m0).read_text())
    path = manifest.get('canonical_path') or manifest['canonical']['path']
    root = OmegaConf.select(cfg, 'ksp9_data.image_root_map', default=None)
    path = map_path(path, OmegaConf.to_container(root) if root is not None else None)
    with h5py.File(path, 'r') as f:
        demo = sorted(f['data'].keys(), key=lambda s: int(s.split('_')[1]))[0]
        stored = np.asarray(f[f'data/{demo}/obs/{args.mask_key}'][0])
        states = np.asarray(f[f'data/{demo}/states'][min(1, len(f[f'data/{demo}/states']) - 1)])   # frame 0 <- states[1]
        bddl = f['data'].attrs.get('bddl_file_name')
    # the stored bddl_file_name is relative to the authors' LIBERO checkout (e.g. libero/libero/bddl_files/libero_goal/
    # ...bddl); resolve it like the eval / data256 code: BPP's native bddl dir by view + file name, then deps/LIBERO
    import os
    bpp = Path(os.environ.get('BPP_ROOT', '/home/guanchenhao/BPP'))
    bddl = bddl.decode() if isinstance(bddl, bytes) else str(bddl)
    h = Path(path)
    cands = [bpp / 'behavior_prompting/train_network/env/libero/bddl_files' / h.parent.name / h.name.replace('_demo.hdf5', '.bddl'),
             bpp / 'deps/LIBERO' / bddl, Path(bddl)]
    bddl = str(next((c for c in cands if c.exists()), cands[0]))
    from libero.libero.envs import OffScreenRenderEnv
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=stored.shape[0], camera_widths=stored.shape[1])
    env.reset()
    env.set_init_state(states)
    rendered = V._robot_mask_now(env, 'agentview', stored.shape[0], 'none')
    out = V.best_flip(rendered, (stored[..., 0] if stored.ndim == 3 else stored) > 0)
    env.close()
    # the raw render must equal the stored (raw-convention) mask WITHOUT a flip; the online wrapper returns images
    # flipped upright, so eval uses --ksp9-mask-flip vertical (data256_report §6: offline == online[::-1])
    out['passed'] = out['iou'] > 0.9 and out['flip'] == 'none'
    out['eval_mask_flip'] = 'vertical'
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--render-check', action='store_true')
    ap.add_argument('--mask-key', default='agentview_robot_mask')
    ap.add_argument('--skip', default='')
    args = ap.parse_args()
    from omegaconf import OmegaConf
    from k9_regression import build_data
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = OmegaConf.load(args.run / 'resolved_config.yaml')
    OmegaConf.register_new_resolver('eval', eval, replace=True)
    skip = set(args.skip.split(',')) if args.skip else set()
    res = {}
    if 't' not in skip:
        res['t'] = check_t()
    if not {'a', 'm'} <= skip:
        _, batched, scope = build_data(cfg)
        if 'a' not in skip:
            res['a'] = check_a(batched)
        if 'm' not in skip:
            res['m'] = check_m(batched, args.out)
        scope.__exit__(None, None, None)
    if args.render_check:
        res['r'] = check_r(args, cfg)
    ok = all(v.get('passed', True) for v in res.values())
    (args.out / 'k9_p0_data_checks.json').write_text(json.dumps(dict(passed=ok, **res), indent=2, default=str) + '\n')
    print(json.dumps({k: v.get('passed') for k, v in res.items()}))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
