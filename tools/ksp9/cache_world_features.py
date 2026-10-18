#!/usr/bin/env python3
"""Build the precomputed world-feature cache (spec §15.13 item 4; layout and signature: ksp9.world_cache).

One pass over the canonical_256 task files' obs/agentview_world_256 with the model's FROZEN world branch: the
world-ViT copy (its sha256 `world_vit_hash` goes into every file's signature), the deterministic eval transform,
bf16 autocast (as in training), the fixed world head and the projected patch space (patch_space: proj). The images go
through exactly the online path (loader orientation flip, prompt normaliser, resize to the policy image size,
encoder.world_vectors), so cached == online up to the float16 storage.

Sharding by file (`--shard i --num-shards n`, one process per GPU); resumable (complete files with the same signature
are skipped; files are written to a temporary name and renamed); `manifest` merges the per-file frame counts and
sha256 into <cache_root>/manifest.json (the data path uses the cache only when the manifest exists).

usage:
  cache_world_features.py build    --checkpoint CKPT --bpp-root BPP --data-root DATA256 --cache-root OUT \
                                   --localizer-proj-dim 64 \
                                   [--files-glob 'GLOB'] [--shard I --num-shards N] [--batch 128] [--device cuda:0]
  cache_world_features.py manifest --checkpoint CKPT --bpp-root BPP --cache-root OUT
  cache_world_features.py verify   --checkpoint CKPT --bpp-root BPP --data-root DATA256 --cache-root OUT \
                                   [--demos 3 --random-frames 50]      (cached vs online, float16 tolerance)
The checkpoint only provides the world branch (frozen ViT copy / v92c content ViT, head settings); any Stage 0 or
Stage 1 v9.4 checkpoint of the same world branch gives the same hash. patch_space is forced to 'proj'.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for sub in ('implementation', 'tools'):
    if str(REPO / sub) not in sys.path:
        sys.path.insert(0, str(REPO / sub))

WORLD_KEY = 'agentview_world_256'


def load(args):
    for p in (args.bpp_root, args.bpp_root / 'deps/LIBERO'):
        if str(p) not in sys.path:
            sys.path.append(str(p))
    from omegaconf import OmegaConf
    OmegaConf.register_new_resolver('eval', eval, replace=True)
    from ksp.eval import libero_rollout as lr
    policy, cfg, _ = lr.load_policy('ksp9', args.checkpoint, args.bpp_root, state_key='auto')
    enc = policy.obs_encoder
    if not getattr(enc, 'world_vit_frozen_copy', False):
        raise SystemExit('the checkpoint\'s encoder has no frozen world ViT copy (world_vit: frozen_copy, v9.4)')
    enc.ksp9_cfg['patch_space'] = 'proj'                      # the cacheable patch space
    # §15.15.6: the projection width comes from the CLI / the run config, never from the checkpoint
    enc.ksp9_cfg['localizer_proj_dim'] = int(args.localizer_proj_dim)
    enc._loc_R_cache = None
    enc._cache_sig_digest = None
    policy.eval().to(args.device)
    return policy, enc, None


def image_shape(f, dk, fallback):
    """(3, H, W) of the policy's world-camera images in training / eval: the canonical_256 RGB frames the loader feeds
    (obs/agentview_rgb_256; the world render is resized to this size online, so the cache must match it)."""
    g = f[f'data/{dk}/obs']
    for key in ('agentview_rgb_256', 'agentview_rgb'):
        if key in g:
            return (3, *g[key].shape[1:3])
    return (3, *fallback.shape[1:3])


def features(policy, enc, shape, frames_u8, device, batch: int):
    """uint8 (T, H, W, 3) raw renders -> (W (T, d) fp16, Wp (T, P, r) fp16) through the online world path."""
    import torch
    from ksp9.data import mask_to_image_orientation
    Ws, Wps = [], []
    for s in range(0, len(frames_u8), batch):
        x = mask_to_image_orientation(np.asarray(frames_u8[s:s + batch]).transpose(0, 3, 1, 2))
        world = policy.normalize_world(torch.as_tensor(x), prompt_side=True)
        dummy = torch.zeros((len(x), *shape), device=device)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=str(device).startswith('cuda')):
            W, Wp = enc.world_vectors(dummy, None, augment=False, world=world)
        Ws.append(W.float().cpu().numpy().astype(np.float16))
        Wps.append(Wp.float().cpu().numpy().astype(np.float16))
    return np.concatenate(Ws), np.concatenate(Wps)


def task_files(args):
    pattern = args.files_glob or str(Path(args.data_root) / '**' / '*.hdf5')
    return sorted(p for p in glob.glob(pattern, recursive=True) if not Path(p).name.endswith('.tmp'))


def cmd_build(args):
    import h5py
    from ksp9 import world_cache as WC
    policy, enc, shape = load(args)
    sig = WC.signature(enc.world_vit_hash, enc.ksp9_cfg, WORLD_KEY)
    files = WC.shard(task_files(args), args.shard, args.num_shards)
    done = skipped = frames = 0
    t0 = time.time()
    for src in files:
        dst = WC.cache_path(src, args.data_root, args.cache_root)
        if WC.is_complete(dst, sig):
            skipped += 1
            continue
        demos = {}
        with h5py.File(src, 'r') as f:
            for dk in sorted(f['data'].keys()):
                g = f[f'data/{dk}/obs']
                if WORLD_KEY not in g:
                    continue
                shape = image_shape(f, dk, g[WORLD_KEY])
                W, Wp = features(policy, enc, shape, g[WORLD_KEY], args.device, args.batch)
                demos[dk] = dict(W=W, Wp=Wp)
        if not demos:
            print(json.dumps(dict(file=src, warning=f'no obs/{WORLD_KEY}')), flush=True)
            continue
        frames += WC.write_file(dst, demos, sig)
        done += 1
        print(json.dumps(dict(file=Path(src).name[:60], demos=len(demos), frames_total=frames,
                              seconds=round(time.time() - t0, 1))), flush=True)
    print(json.dumps(dict(shard=args.shard, files=len(files), built=done, skipped=skipped, frames=frames,
                          world_vit_hash=enc.world_vit_hash, seconds=round(time.time() - t0, 1))), flush=True)


def cmd_manifest(args):
    from ksp9 import world_cache as WC
    _, enc, _ = load(args)
    sig = WC.signature(enc.world_vit_hash, enc.ksp9_cfg, WORLD_KEY)
    files = [p for p in glob.glob(str(Path(args.cache_root) / '**' / '*.hdf5'), recursive=True)
             if WC.is_complete(p, sig)]
    m = WC.write_manifest(args.cache_root, files, sig)
    print(json.dumps(dict(files=len(m['files']), total_frames=m['total_frames'], signature=sig)), flush=True)


def cmd_verify(args):
    """Equivalence (§15.13 item 3): for `--demos` demos, every chunk frame and `--random-frames` random frames:
    cached == online within float16 / bf16 tolerance."""
    import h5py
    from ksp9 import world_cache as WC
    policy, enc, shape = load(args)
    rng = np.random.default_rng(0)
    out = []
    for src in task_files(args)[:args.demos]:
        dst = WC.cache_path(src, args.data_root, args.cache_root)
        with h5py.File(src, 'r') as f, h5py.File(dst, 'r') as fc:
            dk = sorted(f['data'].keys())[0]
            imgs = f[f'data/{dk}/obs/{WORLD_KEY}']
            T = len(imgs)
            idx = np.sort(np.unique(np.r_[np.arange(0, T, 20), rng.integers(0, T, args.random_frames)]))
            # online = the policy's world_vectors on the real RGB-sized inputs (the training / eval route);
            # cached = the same call with the CachedWorld the data path ships
            import torch
            from ksp9.data import mask_to_image_orientation
            from ksp9.policy import CachedWorld, signature_digest
            shape = image_shape(f, dk, imgs)
            W, Wp = features(policy, enc, shape, np.asarray(imgs[idx]), args.device, args.batch)
            Wc_raw, Wpc_raw = WC.read_frames(fc, dk, idx)
            cw = CachedWorld(torch.as_tensor(Wc_raw), torch.as_tensor(Wpc_raw),
                             torch.as_tensor(signature_digest(WC.read_signature(dst))))
            dummy = torch.zeros((len(idx), *shape), device=args.device)
            Wc, Wpc = (x.cpu().numpy() for x in enc.world_vectors(dummy, None, augment=False, world=cw))
            dW = float(np.abs(W.astype(np.float32) - Wc.astype(np.float32)).max())
            dWp = float(np.abs(Wp.astype(np.float32) - Wpc.astype(np.float32)).max())
            out.append(dict(file=Path(src).name[:60], demo=dk, frames=int(len(idx)), max_abs_W=dW, max_abs_Wp=dWp,
                            ok=bool(dW <= args.atol and dWp <= args.atol * 10)))
    print(json.dumps(dict(results=out, passed=all(r['ok'] for r in out)), indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=('build', 'manifest', 'verify'))
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--bpp-root', type=Path, required=True)
    ap.add_argument('--data-root', default='/data/guanchenhao/ts_bpp/data/canonical_256')
    ap.add_argument('--cache-root', required=True)
    ap.add_argument('--files-glob')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--localizer-proj-dim', type=int, required=True,
                    help='per-patch projection width (must equal encoder.localizer_proj_dim of the runs using the cache; '
                         '64 for the v9.5 proj line)')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--demos', type=int, default=3)
    ap.add_argument('--random-frames', type=int, default=50)
    ap.add_argument('--atol', type=float, default=2e-2, help='verify: max |cached - online| on W (Wp: 10x)')
    args = ap.parse_args()
    dict(build=cmd_build, manifest=cmd_manifest, verify=cmd_verify)[args.cmd](args)


if __name__ == '__main__':
    main()
