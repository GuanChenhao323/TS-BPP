#!/usr/bin/env python3
"""Write the non-privileged world view obs/agentview_plate_256 (spec §16.1.2, `world_image: masked_plate`) into the
canonical_256 task files: canonical_256 agentview rgb + the stored robot mask (dilated) pasted back from the
last-seen background plate (ksp9.plate.plate_sequence; same raw orientation as agentview_rgb_256). Each file is
copied to local scratch, extended and copied back with an atomic rename (as tools/data256/render256.py); demos that
already have the key are skipped (resumable); shard by file for several processes. No GPU needed.

usage: make_plate_world.py --data-root DATA256 [--files-glob 'GLOB'] [--dilate-px 7] [--shard I --num-shards N]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'implementation'))

KEY, RGB, MASK = 'agentview_plate_256', 'agentview_rgb_256', 'agentview_robot_mask'


def process(src: Path, dilate_px: int) -> dict:
    import h5py
    from ksp9.plate import plate_sequence
    local = Path(os.environ.get('DATA256_LOCAL_TMP', '/dev/shm/data256')) / f'plate_{os.getpid()}.hdf5'
    local.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, local)
    done = skipped = 0
    with h5py.File(local, 'a') as f:
        for dk in sorted(f['data'].keys()):
            g = f[f'data/{dk}/obs']
            if KEY in g:
                skipped += 1
                continue
            if RGB not in g or MASK not in g:
                continue
            plate = plate_sequence(np.asarray(g[RGB]), np.asarray(g[MASK]) > 0, dilate_px)
            g.create_dataset(KEY, data=plate, chunks=(1,) + plate.shape[1:], compression='gzip', compression_opts=4)
            g[KEY].attrs['dilate_px'] = int(dilate_px)
            g[KEY].attrs['definition'] = 'robot mask (dilated) pasted back from the last-seen background plate'
            done += 1
    if done:
        tmp = src.with_name(src.name + f'.tmp_plate_{os.getpid()}')
        shutil.copyfile(local, tmp)
        os.replace(tmp, src)
    local.unlink()
    return dict(file=src.name[:60], demos_written=done, demos_skipped=skipped)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-root', default='/data/guanchenhao/ts_bpp/data/canonical_256')
    ap.add_argument('--files-glob')
    ap.add_argument('--dilate-px', type=int, default=7)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--num-shards', type=int, default=1)
    args = ap.parse_args()
    from ksp9.world_cache import shard
    files = shard(glob.glob(args.files_glob or str(Path(args.data_root) / '**' / '*.hdf5'), recursive=True),
                  args.shard, args.num_shards)
    t0 = time.time()
    for p in files:
        print(json.dumps(dict(process(Path(p), args.dilate_px), seconds=round(time.time() - t0, 1))), flush=True)


if __name__ == '__main__':
    main()
