"""K9 plateau diagnostics (v9.2 pre-check). Reads data / checkpoints only; never changes method code.

Same 40 + 40 demos and the same frozen CLIP ViT (BPP R1 weights inside the ksp9 run's ViT) as k9_feature_diag.py.
Three world images per chunk-start frame, each through the frozen ViT, mean-pooled patch tokens:
  (a) masked   : canonical_256 rgb, robot masked (loader orientation, dilated, run-config fill)        [as P1b]
  (b) unmasked : canonical_256 rgb                                                                     [as P1b]
  (c) invisible: the stored MuJoCo state replayed with every robot geom (robot0_* / gripper0_* bodies) made invisible
                 (rgba alpha 0) and rendered at 256 (tools/data256 render path, frame t <- states[t+1]); rendered here
                 for these demos only (a few PNGs to the audit dir), never written to the dataset. A robot-VISIBLE
                 render of the same frames is compared with (b) (PSNR) to confirm frame / orientation alignment.
Phases from the object-state sidecar (the source of the ksp7.world teacher): the interval between chunk starts c and c+1
is CHANGING if any object moved >= --move-m (or any articulation joint >= --joint-delta) within it, else STATIC.
Per demo / image type:
  1. sigma0 = median |dw| of the first 2 and last 2 intervals (the world is at rest at both ends by definition).
  2. median |dw| changing / median |dw| static, and median |dw| static / sigma0.
  3. plateau detector: static interval iff |dw| < 2 sigma0; a plateau = a run of >= 1 (and, second version, >= 2)
     static intervals; K_detected vs K_teacher (runs of static intervals under the sidecar phases); plateau-start
     edges vs the ksp7.world teacher boundaries (+-1 chunk): recall / precision.
  4. plateau reconstruction: chunks inside static runs reconstructed by their plateau mean, changing chunks ignored;
     normalised residual (/ total variance) of the teacher (sidecar-phase) plateaus vs uniform and random plateau
     layouts with the same K and the same plateau lengths.
  (d) masked_plate (§16.1.2 non-privileged view): canonical_256 rgb with the robot mask (dilated --plate-dilate-px)
      pasted back from the last-seen background plate (ksp9.plate); per image: false_changing_on_static = fraction of
      the sidecar's static intervals the |dw| < 2 sigma0 detector calls changing (invisible vs masked_plate).
Usage: python tools/ksp9/checks/k9_plateau_diag.py <same args as k9_feature_diag.py> [--move-m 0.01 --joint-delta 0.01]
Writes OUT/k9_plateau_diag.json, OUT/plateau_demos_<suite>.json, OUT/plateau_curves_<suite>.png, OUT/invisible_*.png.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for p in (REPO / 'implementation', REPO, REPO / 'tools', REPO / 'tools' / 'data256', HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import k9_feature_diag as FD  # noqa: E402

IMAGES = ('masked', 'unmasked', 'invisible', 'masked_plate')    # §16.1.2: + the non-privileged background-plate view


# ------------------------------------------------------------------------------------------------ rendering
class InvisibleRenderer:
    """data256 DemoRenderer at 256 with a robot-visibility switch (rgba alpha of the robot geoms)."""

    def __init__(self, bpp_root, hdf5):
        import render_core as rc
        rc.libero_config(bpp_root, Path(hdf5).parent.parent)
        self.rc = rc
        self.r = rc.DemoRenderer(bpp_root, rc.bddl_for(bpp_root, hdf5), 256, ['/chiliocosm/assets/'])

    def render(self, xml, seed, states, joints, frames):
        """-> (visible (F, 256, 256, 3), invisible (F, ...)) uint8 in the UPRIGHT orientation (BPP loader)."""
        from robot_mask import robot_geom_ids
        self.r.load(xml, seed)
        sim = self.r.env.sim
        ids = robot_geom_ids(sim)
        alpha = sim.model.geom_rgba[ids, 3].copy()
        post = self.rc.post_action_mapping(states, joints)
        vis, inv = [], []
        for t in frames:
            s = min(int(t) + (1 if post else 0), len(states) - 1)
            sim.model.geom_rgba[ids, 3] = alpha
            vis.append(np.asarray(self.r.env.regenerate_obs_from_state(states[s])['agentview_image'])[::-1].copy())
            sim.model.geom_rgba[ids, 3] = 0.0
            inv.append(np.asarray(self.r.env.regenerate_obs_from_state(states[s])['agentview_image'])[::-1].copy())
        sim.model.geom_rgba[ids, 3] = alpha
        return np.stack(vis), np.stack(inv)

    def close(self):
        self.r.close()


def to_like(imgs_hwc, like):
    """uint8 (F, H, W, 3) -> tensor shaped / scaled like the accessor's agentview tensor `like` (F, 3, H, W)."""
    import torch
    x = torch.as_tensor(np.ascontiguousarray(imgs_hwc.transpose(0, 3, 1, 2)), device=like.device).float()
    return x / 255.0 if float(like.max()) <= 1.5 else x


def to_ref_size(x, ref):
    import torch
    return x if x.shape == ref.shape else torch.nn.functional.interpolate(x, size=tuple(ref.shape[-2:]), mode='area')


def psnr(a, b, peak):
    mse = float(((a - b) ** 2).mean())
    return float('inf') if mse == 0 else float(10 * np.log10(peak ** 2 / mse))


# ------------------------------------------------------------------------------------------------ phases / plateaus
def interval_phase(track, frames, move_m, joint_delta):
    """(F-1,) bool: True = the world changes between chunk starts c and c+1 (sidecar object / joint motion)."""
    T = track.obj_pos.shape[0]
    out = []
    for a, b in zip(frames[:-1], frames[1:]):
        a, b = min(int(a), T - 1), min(int(b), T - 1)
        seg = track.obj_pos[a:b + 1]
        moved = float(np.max(np.linalg.norm(seg - seg[0], axis=-1))) if len(seg) else 0.0
        jv = track.joints[a:b + 1]
        jmov = float(np.max(np.abs(jv - jv[0]))) if jv.size else 0.0
        out.append(moved >= move_m or jmov >= joint_delta)
    return np.asarray(out, bool)


def runs(static, min_len=1):
    """Runs of True in static (intervals) with length >= min_len -> list of (start, end) interval index, end excl."""
    out, i, n = [], 0, len(static)
    while i < n:
        if static[i]:
            j = i
            while j < n and static[j]:
                j += 1
            if j - i >= min_len:
                out.append((i, j))
            i = j
        else:
            i += 1
    return out


def edge_scores(plateaus, teacher, n_intervals, tol=1):
    """Plateau edges vs teacher boundaries (+-tol chunks). A plateau of intervals [s, e) spans chunks s..e; its END
    edge (chunk e, the world starts changing: e.g. an object grasped and lifted) and its START edge (chunk s, the
    world stopped changing: e.g. an object placed) are both event edges; the demo's own first / last chunk are not."""
    starts = sorted(set([s for s, _ in plateaus if s > 0] + [e for _, e in plateaus if e < n_intervals]))
    rec = float(np.mean([any(abs(s - b) <= tol for s in starts) for b in teacher])) if teacher else None
    prec = float(np.mean([any(abs(s - b) <= tol for b in teacher) for s in starts])) if starts and teacher else None
    return rec, prec


def plateau_residual(W, plats):
    """Plateau chunks reconstructed by their plateau mean (a plateau of intervals [s, e) covers chunks s..e);
    residual / (n_static_chunks * total variance)."""
    var = float(((W - W.mean(0)) ** 2).sum(-1).mean()) + 1e-12
    err, n = 0.0, 0
    for s, e in plats:
        seg = W[s:e + 1]
        err += float(((seg - seg.mean(0)) ** 2).sum()); n += len(seg)
    return err / (max(n, 1) * var) if n else None


def layouts(plats, n_intervals, rng, draws=5):
    """Uniform and random plateau layouts with the same number and lengths of plateaus (separated by >= 1 interval)."""
    lens = [e - s for s, e in plats]
    K, tot = len(lens), sum(lens)
    free = n_intervals - tot
    if K == 0 or free < K - 1:
        return None, []
    gap = free / (K + 1)
    uni, pos = [], gap
    for L in lens:
        s = int(round(pos)); uni.append((s, min(s + L, n_intervals))); pos += L + gap
    rnd = []
    for _ in range(draws):
        g = rng.multinomial(free - (K - 1), np.ones(K + 1) / (K + 1)) + np.r_[0, np.ones(K - 1, int), 0]
        order = rng.permutation(lens)
        cur, lay = int(g[0]), []
        for k, L in enumerate(order):
            lay.append((cur, cur + int(L))); cur += int(L) + int(g[k + 1])
        rnd.append(lay)
    return uni, rnd


# ------------------------------------------------------------------------------------------------ main
def run_suite(suite, run_dir, args, device, out_dir):
    import cv2
    import torch
    from omegaconf import OmegaConf
    from ksp.eval import libero_rollout as lr
    from ksp.eval import prompt_transforms as pt
    from ksp7.world import WorldSidecar
    from ksp9 import diagnostics as G
    from ksp9.imagesrc import map_path, swap_rgb_source
    import h5py
    enc, cfg, n_vit = FD.load_encoder(run_dir, args.r1_checkpoint, args.bpp_root, device)
    root_map = OmegaConf.select(cfg, 'ksp9_data.image_root_map', default=None)
    root_map = OmegaConf.to_container(root_map, resolve=True) if root_map is not None else None
    suffix = OmegaConf.select(cfg, 'ksp9_data.rgb_suffix', default='_256')
    side = WorldSidecar(FD.kv(args.world_sidecar)[suite])
    rng = np.random.default_rng(0)                      # same draws as k9_feature_diag -> same demos
    rows, saved = [], 0
    for split, rec, idxs in FD.demos_for(suite, cfg, args, rng):
        ps = lr.PromptSource(rec, cfg.shape_meta, roles=['train' if split == 'train' else 'test'],
                             cache_dir=Path(args.out) / f'cache_{suite}', time_protocol='r1_post_action')
        if root_map is not None:
            swap_rgb_source(ps.view, [ps.sampler], root_map, suffix)
            ps.mask_path = map_path(ps.hdf5_path, root_map)
        rend = InvisibleRenderer(args.bpp_root, ps.hdf5_path)
        for i in idxs:
            if i >= ps.n_prompts:
                continue
            acts = ps.raw_actions(i)
            frames = np.asarray(pt.chunk_identity(acts).frames, np.int64)
            uid = ps.episode_uid(i)
            if uid not in side or len(frames) < 6:
                continue
            track = side.track(uid).truncate(len(acts))
            teacher = G.teacher_boundary_chunks(track, acts, ps.raw_lowdim(i, 'ee_pos')[:len(acts)])
            feats, _ = FD.demo_features(enc, ps, i, frames, args.mask_key, device)
            with h5py.File(ps.hdf5_path, 'r') as f:
                g = f[f'data/{ps.demo_key(i)}']
                states, joints = np.asarray(g['states']), np.asarray(g['obs/joint_states'])
                xml, seed = g.attrs['model_file'], int(g.attrs['seed']) if 'seed' in g.attrs else 0
            vis, inv = rend.render(xml, seed, states, joints, frames)
            ref = torch.as_tensor(ps.accessor(i)(frames)['agentview_rgb'], device=device).float()
            peak = 1.0 if float(ref.max()) <= 1.5 else 255.0
            vt = to_ref_size(to_like(vis, ref), ref)      # the loader delivers 224 px: area-resize the 256 render
            align = psnr(vt.cpu().numpy(), ref.cpu().numpy(), peak)
            pooled = {'masked': feats['masked'][0], 'unmasked': feats['unmasked'][0],
                      'invisible': FD.vit_feats(enc, 'agentview_rgb', FD.prompt_normalize(
                          enc, 'agentview_rgb', to_ref_size(to_like(inv, ref), ref)))[0]}   # == policy.normalize_world
            # §16.1.2 non-privileged view: robot mask (dilated) + last-seen background plate over EVERY frame up to the
            # last chunk frame (raw robosuite orientation as stored), then the chunk frames like the other images
            from ksp9.plate import plate_sequence
            with h5py.File(getattr(ps, 'mask_path', ps.hdf5_path), 'r') as f:
                g = f[f'data/{ps.demo_key(i)}/obs']
                last = int(frames.max()) + 1
                rgb_all, m_all = np.asarray(g['agentview_rgb_256'][:last]), np.asarray(g[args.mask_key][:last]) > 0
            plate = plate_sequence(rgb_all, m_all, args.plate_dilate_px)[frames]          # (n, H, W, 3) uint8
            plate = plate[:, ::-1]                                    # loader orientation (as mask_to_image_orientation)
            pooled['masked_plate'] = FD.vit_feats(enc, 'agentview_rgb', FD.prompt_normalize(
                enc, 'agentview_rgb', to_ref_size(to_like(np.ascontiguousarray(plate), ref), ref)))[0]
            if saved < 4:
                sel = np.linspace(0, len(frames) - 1, 5).round().astype(int)
                cv2.imwrite(str(out_dir / f'invisible_{suite}_{saved}.png'),
                            np.concatenate([np.concatenate([vis[k], inv[k]], 0) for k in sel], 1)[..., ::-1])
                saved += 1
            phase = interval_phase(track, frames, args.move_m, args.joint_delta)      # True = changing
            t_plats = runs(~phase, 1)
            row = dict(suite=suite, split=split, task=str(rec['task_uid']).split('/')[-1], demo=ps.demo_key(i), uid=uid,
                       n_chunks=int(len(frames)), teacher=teacher, phase_changing=phase.astype(int).tolist(),
                       K_teacher_plateaus=len(t_plats), K_teacher_boundaries_plus1=len(teacher) + 1,
                       render_vs_dataset_psnr=align, dataset_image_shape=list(ref.shape), render_shape=list(vis.shape),
                       images={})
            for name in IMAGES:
                W = pooled[name].astype(np.float64)
                d = np.linalg.norm(np.diff(W, axis=0), axis=-1)
                ends = np.r_[d[:2], d[-2:]]
                s0 = float(np.median(ends))
                st, ch = d[~phase], d[phase]
                det = d < 2 * s0
                im = dict(d=d.tolist(), sigma0=s0,
                          # §16.2.4: plateau-detector false "changing" rate on the sidecar's static intervals
                          false_changing_on_static=float(np.mean(~det[~phase])) if (~phase).any() else None,
                          change_over_static=float(np.median(ch) / np.median(st)) if len(ch) and len(st) and np.median(st) > 0 else None,
                          static_over_sigma0=float(np.median(st) / s0) if len(st) and s0 > 0 else None)
                for ml in (1, 2):
                    pl = runs(det, ml)
                    r_, p_ = edge_scores(pl, teacher, len(d))
                    im[f'min{ml}'] = dict(K_detected=len(pl), plateaus=pl, edge_recall=r_, edge_precision=p_)
                uni, rnd = layouts(t_plats, len(d), rng)
                im['recon'] = dict(teacher=plateau_residual(W, t_plats),
                                   uniform=plateau_residual(W, uni) if uni else None,
                                   random=[plateau_residual(W, l) for l in rnd])
                row['images'][name] = im
            rows.append(row)
        rend.close()
        ps.close()
    return rows, n_vit


def summarise(rows):
    def stat(v):
        v = [x for x in v if x is not None and np.isfinite(x)]
        return dict(median=float(np.median(v)), mean=float(np.mean(v)), n=len(v)) if v else None
    out = dict(demos=len(rows), K_teacher_plateaus=dict(median=float(np.median([r['K_teacher_plateaus'] for r in rows])),
                                                       hist=hist([r['K_teacher_plateaus'] for r in rows])),
               K_teacher_boundaries_plus1_median=float(np.median([r['K_teacher_boundaries_plus1'] for r in rows])),
               render_alignment_psnr=stat([r['render_vs_dataset_psnr'] for r in rows]), images={})
    for name in IMAGES:
        ims = [r['images'][name] for r in rows]
        s = dict(change_over_static=stat([m['change_over_static'] for m in ims]),
                 static_over_sigma0=stat([m['static_over_sigma0'] for m in ims]),
                 false_changing_on_static=stat([m.get('false_changing_on_static') for m in ims]))
        for ml in (1, 2):
            ks = [m[f'min{ml}']['K_detected'] for m in ims]
            s[f'min{ml}'] = dict(K_detected_median=float(np.median(ks)), K_detected_hist=hist(ks),
                                 edge_recall=stat([m[f'min{ml}']['edge_recall'] for m in ims]),
                                 edge_precision=stat([m[f'min{ml}']['edge_precision'] for m in ims]))
        rc = [m['recon'] for m in ims if m['recon']['teacher'] is not None and m['recon']['uniform'] is not None and m['recon']['random']]
        if rc:
            t = np.array([c['teacher'] for c in rc]); u = np.array([c['uniform'] for c in rc])
            r = np.array([np.mean(c['random']) for c in rc])
            s['recon'] = dict(n=len(rc), teacher_mean=float(t.mean()), uniform_mean=float(u.mean()), random_mean=float(r.mean()),
                              teacher_vs_uniform_rel=float(1 - t.mean() / u.mean()) if u.mean() > 0 else None,
                              teacher_vs_random_rel=float(1 - t.mean() / r.mean()) if r.mean() > 0 else None,
                              frac_teacher_lt_uniform=float(np.mean(t < u)), frac_teacher_lt_random=float(np.mean(t < r)))
        out['images'][name] = s
    inv = out['images']['invisible']
    kt = out['K_teacher_plateaus']['median']
    out['interpretation'] = dict(
        invisible_K_median_equals_teacher=bool(inv['min1']['K_detected_median'] == kt),
        invisible_edge_recall_ge_0_8=bool((inv['min1']['edge_recall'] or {}).get('mean', 0) >= 0.8),
        invisible_recon_teacher_better_by_30pct=bool(inv.get('recon') and (inv['recon']['teacher_vs_uniform_rel'] or 0) >= 0.3
                                                     and (inv['recon']['teacher_vs_random_rel'] or 0) >= 0.3),
        rule='(c) K_detected median == K_teacher median and edge recall >= 0.8 (min1 detector); plateau reconstruction: '
             'teacher better than uniform and random by >= 30 % (means)')
    return out


def hist(v):
    vals, cnt = np.unique(np.asarray(v, int), return_counts=True)
    return {int(a): int(b) for a, b in zip(vals, cnt)}


def plot(rows, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sel = rows[:8]
    fig, ax = plt.subplots(len(sel), 1, figsize=(11, 2.0 * len(sel)))
    ax = np.atleast_1d(ax)
    for a, r in zip(ax, sel):
        x = np.arange(len(r['phase_changing'])) + 0.5
        for (s, e) in [(i, i + 1) for i, c in enumerate(r['phase_changing']) if c]:
            a.axvspan(s, e, color='orange', alpha=0.15, lw=0)               # sidecar: world changing
        for name, st in (('invisible', '-'), ('masked', '--'), ('unmasked', ':')):
            im = r['images'][name]
            y = np.asarray(im['d']) / (im['sigma0'] + 1e-12)
            a.plot(x, y, st, lw=1.3, label=f'{name} |dw|/sigma0')
        a.axhline(2.0, color='gray', lw=0.8)
        for s, e in r['images']['invisible']['min1']['plateaus']:
            a.hlines(-0.3, s, e, color='green', lw=4)                        # detected plateaus (invisible, min1)
        for b in r['teacher']:
            a.axvline(b, color='k', lw=1.0, alpha=0.7)
        a.set_title(f"{r['split']} {r['task'][:70]} {r['demo']} teacher {r['teacher']} K_t={r['K_teacher_plateaus']} "
                    f"K_det={r['images']['invisible']['min1']['K_detected']}", fontsize=7)
        a.tick_params(labelsize=6)
    ax[0].legend(fontsize=6, ncol=3, loc='upper right')
    fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bpp-root', type=Path, required=True)
    ap.add_argument('--r1-checkpoint', type=Path, required=True)
    ap.add_argument('--suite-run', action='append', required=True)
    ap.add_argument('--world-sidecar', action='append', required=True)
    ap.add_argument('--test-manifest-glob', action='append', default=[])
    ap.add_argument('--n-train', type=int, default=20)
    ap.add_argument('--test-demos', type=int, default=2)
    ap.add_argument('--mask-key', default='agentview_robot_mask')
    ap.add_argument('--plate-dilate-px', type=int, default=7, help='§16.1.2 masked_plate: robot-mask dilation (px)')
    ap.add_argument('--move-m', type=float, default=0.01, help='object motion within an interval that counts as change')
    ap.add_argument('--joint-delta', type=float, default=0.01, help='articulation change that counts as change')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--normalize', choices=('prompt', 'none'), default='prompt',
                    help='prompt (default, spec 15.6.3): training prompt normaliser on all three image types + the '
                         'CLIP-range assertion on the ViT input; none: raw [0, 1] as the first P1c run')
    args = ap.parse_args()
    FD.NORMALIZE[0] = args.normalize
    import torch
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    summary = dict(r1_checkpoint=str(args.r1_checkpoint), move_m=args.move_m, joint_delta=args.joint_delta,
                   normalize=args.normalize, suites={})
    for suite, run in FD.kv(args.suite_run).items():
        rows, n_vit = run_suite(suite, run, args, device, args.out)
        (args.out / f'plateau_demos_{suite}.json').write_text(json.dumps(rows) + '\n')
        plot(rows, args.out / f'plateau_curves_{suite}.png')
        summary['suites'][suite] = dict(run=str(run), vit_tensors_from_r1=n_vit, all=summarise(rows),
                                        train=summarise([r for r in rows if r['split'] == 'train']),
                                        test=summarise([r for r in rows if r['split'] == 'test']))
        print(json.dumps({suite: summary['suites'][suite]['all']['interpretation']}), flush=True)
    (args.out / 'k9_plateau_diag.json').write_text(json.dumps(summary, indent=1, default=float) + '\n')


if __name__ == '__main__':
    main()
