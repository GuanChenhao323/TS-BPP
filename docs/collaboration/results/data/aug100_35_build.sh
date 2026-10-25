#!/bin/bash
# Fable e886628 (2): v12 screen data canonical_aug100_35 = the aug-100 Chain set restricted to delta in {3, 5} cm AND
# placement <= 1 cm (aug_place_filter.json), hard-linked (raw + 256 whole; manifests list the kept episodes only; labels of
# the kept episodes from chain_aug100), strict labels check, counts by distance / mode / direction. 8 cm and the "away"
# direction stay untrained test cells for the v12 screens.
set -u
source /data/guanchenhao/ts_bpp/k7/env.sh
K=/data/guanchenhao/ts_bpp/k7/k11; D=/data/guanchenhao/ts_bpp/data
R=$D/canonical_aug100; O=$D/canonical_256_aug100; L=$AUD/k11_labels/chain_aug100
RN=$D/canonical_aug100_35; ON=$D/canonical_256_aug100_35; LN=$AUD/k11_labels/chain_aug100_35
rm -rf $RN $ON $LN; mkdir -p $RN $ON $LN/ep
echo "### $(date -u) link raw + 256"
(cd $R && find libero_gen_goal_chain_hdf5 -name "*.hdf5" | while read f; do mkdir -p $RN/$(dirname $f); ln $R/$f $RN/$f; done)
(cd $O && find libero_gen_goal_chain_hdf5 -type f | while read f; do mkdir -p $ON/$(dirname $f); ln $O/$f $ON/$f; done)
python3 - <<PY
import json, glob, os, collections
rows = json.load(open('$K/aug_place_filter.json'))['rows']
keep = {(r['task'], r['key']) for r in rows
        if r['place_err'] is not None and r['place_err'] <= 0.01 and round(float(r['distance']), 3) in (0.03, 0.05)}
c = collections.Counter((round(float(r['distance']), 3), r['mode'], r.get('direction')) for r in rows if (r['task'], r['key']) in keep)
kept_uids, n_all = set(), 0
for mf in glob.glob('$R/libero_gen_goal_chain_hdf5/**/*.manifest.json', recursive=True):
    m = json.load(open(mf)); task = os.path.basename(m['canonical_path']).replace('_demo.hdf5', '')
    eps = m['episodes']; k = [e for e in eps if (task, e['demo_key']) in keep]; n_all += len(eps)
    new = m['canonical_path'].replace('$R/', '$RN/'); assert os.path.exists(new), new
    m['canonical_path'] = new
    if isinstance(m.get('canonical'), dict): m['canonical']['path'] = new
    m['episodes'] = k
    m['aug_filter'] = dict(rule='delta in {3, 5} cm and placement <= 1 cm (Fable e886628)', n_before=len(eps), n_kept=len(k))
    kept_uids |= {e['episode_uid'] for e in k}
    if k:
        json.dump(m, open(mf.replace('$R/', '$RN/'), 'w'), indent=1)
a = json.load(open('$L/index.json')); idx = {k: v for k, v in a.items() if k not in ('episodes', 'failures', 'merged_from')}
idx['episodes'] = {}
for uid, e in a['episodes'].items():
    if uid in kept_uids:
        os.link('$L/ep/' + e['file'], '$LN/ep/' + e['file']); idx['episodes'][uid] = e
idx['failures'] = {}; idx['filter'] = 'delta in {3, 5} cm and placement <= 1 cm'; idx['merged_from'] = ['$L']
json.dump(idx, open('$LN/index.json', 'w'))
print('episodes', n_all, 'kept', len(kept_uids), 'labelled', len(idx['episodes']))
for d in (0.03, 0.05):
    print(d, {mo: sum(v for (dd, m2, di), v in c.items() if dd == d and m2 == mo) for mo in ('independent', 'relational')},
          {di: sum(v for (dd, m2, d2), v in c.items() if dd == d and d2 == di) for di in ('sideways', 'toward', 'away')})
PY
echo "hdf5 raw $(find $RN -name '*.hdf5' | wc -l), manifests $(find $RN -name '*.manifest.json' | wc -l), label files $(ls $LN/ep | wc -l)"
export CODE=/home/guanchenhao/BPP_cvpr_k111E
export PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP_ROOT
M=$(ls $RN/libero_gen_goal_chain_hdf5/demonstration_data/*/*.manifest.json)
cd $CODE; $PY tools/ksp11/labels.py check --root $LN --manifest $M --roles train --strict 2>&1 | tail -1
echo "### $(date -u) AUG100_35_DONE"
