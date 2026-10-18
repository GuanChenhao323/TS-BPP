"""Build the pack-and-ship job list: per group, walk the paths, drop excluded entries, split the files into N parts of
about equal bytes, write one tar list per part (relative to the group's source root; files + symlinks; directories
only in part 0, tarred with --no-recursion). Output: jobs.tsv = name, src_root, dest_root, list_file, bytes."""
import json
import os
import sys
from pathlib import Path

M = Path(sys.argv[1])          # work dir, e.g. /data/guanchenhao/ts_bpp/migrate/pack
D, H = '/mnt/data/gch/data_guanchenhao', '/mnt/data/gch/home_guanchenhao'
DATA, HOME = '/data/guanchenhao', '/home/guanchenhao'
EXCL_DIRS = {'__pycache__', 'training_state', 'forbidden_replay_cache', 'perf08_20261006'}
EXCL_SUFFIX = ('.lock',)


def k7_runs():
    base = Path(DATA, 'ts_bpp/runs')
    return sorted(f'ts_bpp/runs/{p.name}' for p in base.glob('k7_*') if not p.name.startswith('k7_v731'))


GROUPS = [   # (name, src_root, dest_root, paths, parts) in priority order
    ('env_bpp', DATA, D, ['envs/bpp-cu128'], 2),
    ('comb', DATA, D, ['ts_bpp/data/canonical/libero_gen_spatial_combination_hdf5'], 2),
    ('models', DATA, D, ['ts_bpp/models'], 1),
    ('chain', DATA, D, ['ts_bpp/data/canonical/libero_gen_goal_chain_hdf5'], 4),
    ('b3_home', HOME, H, ['umi_remote', 'TS_BPP', 'bpp_repro_tools', 'libero_config', '.libero', '.robosuite'], 1),
    ('b3_data', DATA, D, ['miniforge3', 'bpp_runs', 'bpp_review', 'data', 'bootstrap', 'ts_bpp/diagnostics',
                          'ts_bpp/labels_privileged_diagnostic'], 1),
    ('k7runs', DATA, D, k7_runs(), 2),
    ('ta_home', HOME, H, ['CHORDCode', 'chord_jobs', 'TransArt3D_additional_experience', 'env/chord_official_20261006'], 2),
    ('ta_data', DATA, D, ['chord_20261006'], 6),
]


def walk(root, rel):
    files, dirs = [], []
    top = os.path.join(root, rel)
    if os.path.islink(top) or os.path.isfile(top):
        return [(rel, os.lstat(top).st_size)], []
    for dp, dn, fn in os.walk(top):
        dn[:] = [d for d in dn if d not in EXCL_DIRS]
        rdp = os.path.relpath(dp, root)
        dirs.append(rdp)
        for d in dn:                                   # symlinked dirs are not walked into; keep them as links
            if os.path.islink(os.path.join(dp, d)):
                files.append((os.path.join(rdp, d), 0))
        for f in fn:
            if f.endswith(EXCL_SUFFIX):
                continue
            p = os.path.join(dp, f)
            try:
                files.append((os.path.join(rdp, f), os.lstat(p).st_size))
            except FileNotFoundError:
                pass
    return files, dirs


rows = []
for name, src, dst, paths, parts in GROUPS:
    files, dirs = [], []
    for rel in paths:
        if not os.path.lexists(os.path.join(src, rel)):
            print('missing', src, rel, file=sys.stderr)
            continue
        f, d = walk(src, rel)
        files += f
        dirs += d
    files.sort(key=lambda x: -x[1])
    bins = [[0, []] for _ in range(parts)]
    for rel, size in files:                            # greedy: largest file into the lightest part
        b = min(bins, key=lambda x: x[0])
        b[0] += size
        b[1].append(rel)
    for i, (size, lst) in enumerate(bins):
        if not lst and i > 0:
            continue
        job = f'{name}_{i}'
        entries = (sorted(set(dirs)) if i == 0 else []) + sorted(lst)
        (M / f'{job}.list').write_text('\n'.join(entries) + '\n')
        rows.append((job, src, dst, str(M / f'{job}.list'), size))
with open(M / 'jobs.tsv', 'w') as fh:
    for r in rows:
        fh.write('\t'.join(map(str, r)) + '\n')
tot = sum(r[4] for r in rows)
for r in rows:
    print(f'{r[0]:12s} {r[4] / 1e9:8.2f} GB')
print(f'TOTAL {tot / 1e9:.1f} GB in {len(rows)} jobs')
