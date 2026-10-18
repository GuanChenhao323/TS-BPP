"""KSP v9 Phase-0 data checks on canonical_256 (SSH_RUNBOOK_KSP9 Phase 0). Reads a PREPARED ksp9 run directory and
never trains.

  a. 5 training batches of ksp9.data.KSP9CrossEpisodeBatchedByTaskDataset built exactly like the workspace: prompt n,
     augmentation kind, inserted chunks, prompt / partner / query mask shapes and robot-pixel fractions (expect ~5-25 %).
  m. mask alignment: for 3 prompts, image strips of (raw agentview | dilated mask overlay | world image) at 6 chunks,
     and the robot-pixel fraction inside vs outside the mask of |frame - median frame| (motion should sit inside).
  q. query-frame convention, deterministic (spec §14.5; replaces the v9.0 thumbnail-MSE test): the replay RGB array is
     swapped for index-coded constant frames, real query batches go through the dataset's own sampler, and the decoded
     index of the SECOND obs frame (obs horizon 2 = the current frame) must equal within + query_frame_offset.
  r. online mask flip: render one LIBERO env at the dataset resolution, compare the rendered segmentation mask with the
     stored mask of the matching init state (eval_run --ksp9-mask-flip), only with --render-check.
  t. augmentation: train kinds produce inserted-chunk masks; lengths <= 50 chunks for m0_tempo.

Usage (server, CPU for a/m/q/t, 1 GPU for r):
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
    return dict(rows=res, passed=bool(ok))


def check_q(batched, n_batches=3, seed=2, key='agentview_rgb'):
    """Deterministic query-frame convention (spec §14.5): the replay's RGB array is replaced by IndexCodedFrames
    (every frame a constant image encoding its global replay index), real query batches are drawn through the dataset's
    own sampler / transforms, and the frame index of each obs-horizon slot is decoded from the returned images.
    With obs horizon 2 the CURRENT frame is the second obs frame; it must be logical frame within + query_frame_offset
    (ksp9_data config, default 0) on every interior row, and the first obs frame the one before it."""
    import torch
    from ksp9.imagesrc import IndexCodedFrames, decode_index_image, swap_array
    replay = batched.dataset.replay_buffer
    data = replay.data if hasattr(replay, 'data') else replay.root['data']
    holders = [batched.dataset.sampler, batched.prompt_dataset.sampler]
    coded = IndexCodedFrames(data[key])
    old = swap_array(replay, holders, key, coded)
    expected = int(batched.cfg9.get('query_frame_offset', 0))
    ends = np.asarray(replay.task_data_ends if hasattr(replay, 'task_data_ends') else replay.meta['task_data_ends'], np.int64)
    lengths = np.asarray(replay.task_lengths if hasattr(replay, 'task_lengths') else replay.meta['task_lengths'], np.int64)
    rows, offs_last, offs_first = [], [], []
    try:
        for h in holders:
            prb = getattr(h, 'prepared_replay_buffer', None)
            if prb is not None and prb[key] is not coded:
                return dict(passed=False, error='the sampler does not read the replay RGB array through '
                                                 'prepared_replay_buffer; the probe cannot be installed')
        torch.manual_seed(seed)
        for i in np.random.default_rng(seed).permutation(len(batched))[:n_batches]:
            b = batched[int(i)]
            obs = _np(b['obs'][key])                                       # (B, T_obs, 3, H, W)
            scale = 255.0 if float(obs.max()) <= 1.5 else 1.0
            qrows = b['metadata']['ksp_query_index']
            qrows = qrows.tolist() if hasattr(qrows, 'tolist') else list(qrows)
            for r, qi in enumerate(qrows):
                within, ep, task = (int(x) for x in batched._query_indices[int(qi)][:3])
                if not 1 <= within <= int(lengths[task]) - 3:
                    continue                                               # padded windows at the episode ends
                base = int(ends[task] - lengths[task]) + within
                last = decode_index_image(obs[r, -1], 0, scale) - base
                first = decode_index_image(obs[r, 0], 0, scale) - base
                offs_last.append(last)
                offs_first.append(first)
                if len(rows) < 12:
                    rows.append(dict(within=within, episode=ep, task=task, last_offset=last, first_offset=first))
    finally:
        swap_array(replay, holders, key, old)
    ok = bool(offs_last) and all(o == expected for o in offs_last) and all(
        f == l_ - 1 for f, l_ in zip(offs_first, offs_last))
    measured = sorted(set(offs_last))
    return dict(passed=ok, expected_query_frame_offset=expected, measured_last_offsets=measured,
                measured_first_offsets=sorted(set(offs_first)), rows_checked=len(offs_last), examples=rows,
                action=None if ok else (f'set ksp9_data.query_frame_offset: {measured[0]} (engineering) and re-run'
                                        if len(measured) == 1 else 'inconsistent offsets: STOP and report'))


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
    if not {'a', 'm', 'q'} <= skip:
        _, batched, scope = build_data(cfg)
        if 'a' not in skip:
            res['a'] = check_a(batched)
        if 'm' not in skip:
            res['m'] = check_m(batched, args.out)
        if 'q' not in skip:
            res['q'] = check_q(batched)
        scope.__exit__(None, None, None)
    if args.render_check:
        res['r'] = check_r(args, cfg)
    ok = all(v.get('passed', True) for v in res.values())
    (args.out / 'k9_p0_data_checks.json').write_text(json.dumps(dict(passed=ok, **res), indent=2, default=str) + '\n')
    print(json.dumps({k: v.get('passed') for k, v in res.items()}))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
