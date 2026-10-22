"""Filtered Combination aug root (placement <= 1 cm): rewrite the per-task manifests of $R into $RN (canonical_path -> $RN,
episodes = the kept ones; the HDF5 / 256 files are hard-linked by the caller) and link the kept episodes' labels $L -> $LN with
a filtered index. $FJ = aug_place_filter.py output."""
import glob
import json
import os

R, RN, L, LN, FJ = (os.environ[k] for k in ('R', 'RN', 'L', 'LN', 'FJ'))
keep = {(r['task'], r['key']) for r in json.load(open(FJ))['rows']
        if r['place_err'] is not None and r['place_err'] <= 0.01}
kept_uids, n_all, n_tasks, n_src = set(), 0, 0, 0
for mf in glob.glob(f'{R}/libero_gen_*/**/*.manifest.json', recursive=True):
    m = json.load(open(mf))
    task = os.path.basename(m['canonical_path']).replace('_demo.hdf5', '')
    eps = m['episodes']
    k = [e for e in eps if (task, e['demo_key']) in keep]
    n_all += len(eps); n_src += 1
    new = m['canonical_path'].replace(R + '/', RN + '/')
    assert os.path.exists(new), new
    m['canonical_path'] = new
    if isinstance(m.get('canonical'), dict):
        m['canonical']['path'] = new
    m['episodes'] = k
    m['aug_filter'] = dict(rule='placement <= 1 cm (Fable 2220b9d / d7fe631)', n_before=len(eps), n_kept=len(k))
    kept_uids |= {e['episode_uid'] for e in k}
    if k:
        n_tasks += 1
        json.dump(m, open(mf.replace(R + '/', RN + '/'), 'w'), indent=1)
a = json.load(open(f'{L}/index.json'))
idx = {k: v for k, v in a.items() if k not in ('episodes', 'failures')}
idx['episodes'] = {}
for uid, e in a['episodes'].items():
    if uid in kept_uids:
        os.link(f"{L}/ep/{e['file']}", f"{LN}/ep/{e['file']}")
        idx['episodes'][uid] = e
idx['failures'] = {}
idx['filter'] = 'placement <= 1 cm'
idx['merged_from'] = [L]
json.dump(idx, open(f'{LN}/index.json', 'w'))
print(f'tasks {n_src} (with kept episodes {n_tasks}), episodes {n_all}, kept {len(kept_uids)}, labelled {len(idx["episodes"])}')
