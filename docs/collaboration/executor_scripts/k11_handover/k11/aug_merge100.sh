#!/bin/bash
# Fable bc810d4 item 2/3: one 100-task aug root for the 7-ep baselines = the 20-task set + the 80-task set, by HARD LINKS
# (no file moved or changed): raw (canonical_aug100), 256 (canonical_256_aug100), labels (chain_aug100, merged index.json).
# Manifests are copied with canonical_path rewritten to the new root. Runs after the 80-task labels check.
set -u
source /data/guanchenhao/ts_bpp/k7/env.sh
until grep -q CHECK_DONE /data/guanchenhao/ts_bpp/k7/k11/aug_more_labels.log; do sleep 60; done
grep -q "missing 0 invalid 0" /data/guanchenhao/ts_bpp/k7/k11/aug_more_labels.log || { echo "STOP: 80-task labels check not clean"; exit 1; }
D=/data/guanchenhao/ts_bpp/data
R1=$D/canonical_aug; R2=$D/canonical_aug_more; RN=$D/canonical_aug100
O1=$D/canonical_256_aug; O2=$D/canonical_256_aug_more; ON=$D/canonical_256_aug100
L1=$AUD/k11_labels/chain_aug; L2=$AUD/k11_labels/chain_aug_more; LN=$AUD/k11_labels/chain_aug100
rm -rf $RN $ON $LN; mkdir -p $RN $ON $LN/ep
echo "### $(date -u) link raw + 256"
for src in $R1 $R2; do (cd $src && find libero_gen_goal_chain_hdf5 -name "*.hdf5" | while read f; do mkdir -p $RN/$(dirname $f); ln $src/$f $RN/$f; done); done
for src in $O1 $O2; do (cd $src && find libero_gen_goal_chain_hdf5 -type f | while read f; do mkdir -p $ON/$(dirname $f); ln $src/$f $ON/$f; done); done
python3 - <<PY
import json, glob, os
for src in ('$R1', '$R2'):
    for mf in glob.glob(src + '/libero_gen_goal_chain_hdf5/**/*.manifest.json', recursive=True):
        m = json.load(open(mf))
        new = m['canonical_path'].replace(src + '/', '$RN/')
        assert os.path.exists(new), new
        m['canonical_path'] = new
        if isinstance(m.get('canonical'), dict): m['canonical']['path'] = new
        dst = mf.replace(src + '/', '$RN/')
        json.dump(m, open(dst, 'w'), indent=1)
print('manifests', len(glob.glob('$RN/libero_gen_goal_chain_hdf5/**/*.manifest.json', recursive=True)))
PY
echo "### $(date -u) link labels"
for src in $L1 $L2; do (cd $src/ep && for f in *; do ln $src/ep/$f $LN/ep/$f; done); done
python3 - <<PY
import json
a, b = json.load(open('$L1/index.json')), json.load(open('$L2/index.json'))
assert a['schema'] == b['schema'] and a['image_size'] == b['image_size'] and a['convention'] == b['convention']
ov = set(a['episodes']) & set(b['episodes']); assert not ov, list(ov)[:3]
out = dict(a); out['episodes'] = {**a['episodes'], **b['episodes']}; out['failures'] = {**a.get('failures', {}), **b.get('failures', {})}
out['merged_from'] = ['$L1', '$L2']
json.dump(out, open('$LN/index.json', 'w'))
print('label episodes', len(out['episodes']), 'failures', len(out['failures']))
PY
echo "hdf5 raw $(find $RN -name '*.hdf5' | wc -l), 256 files $(find $ON -type f | wc -l), label files $(ls $LN/ep | wc -l)"
export CODE=/home/guanchenhao/BPP_cvpr_k111E
export PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP_ROOT
M=$(ls $RN/libero_gen_goal_chain_hdf5/demonstration_data/*/*.manifest.json)
cd $CODE; $PY tools/ksp11/labels.py check --root $LN --manifest $M --roles train --strict 2>&1 | tail -1
echo "### $(date -u) MERGE_DONE"
