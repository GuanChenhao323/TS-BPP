#!/bin/bash
# Fable 2220b9d: canonical_aug127_f = (aug-100 with placement <= 1 cm) U (27 open/push tasks with placement <= 1 cm).
# Waits for aug_oc_chain.sh (OC_CHAIN_DONE + clean strict labels check), runs the placement filter on the 27-task set, then
# builds by HARD LINKS (no source file moved or changed): raw HDF5 + 256 files linked whole; the per-task manifests are
# rewritten (canonical_path -> new root, episodes = the kept ones only; the trainer reads aug episodes from the manifest);
# labels: only the kept episodes' files linked, merged index of the kept ones; strict check; counts per task family.
set -u
source /data/guanchenhao/ts_bpp/k7/env.sh
K=/data/guanchenhao/ts_bpp/k7/k11; D=/data/guanchenhao/ts_bpp/data
until grep -q OC_CHAIN_DONE $K/aug_oc_chain.log; do sleep 120; grep -q "^STOP" $K/aug_oc_chain.log && { echo "STOP: oc chain stopped"; exit 1; }; done
echo "### $(date -u) placement filter, 27-task set"
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=5 MUJOCO_EGL_DEVICE_ID=5 nice -n 10 $PY $K/aug_place_filter.py --aug-root $D/canonical_aug_oc \
  --canon $D/canonical --bpp-root /dev/shm/BPP_local --tools /home/guanchenhao/BPP_cvpr_k111f/tools --out $K/aug_place_filter_oc.json \
  --workers 12 2>&1 | grep -E "SUMMARY|DONE|Traceback|Error" | cut -c1-600
grep -q '"missing 0 invalid 0"\|missing 0 invalid 0' $K/aug_oc_chain.log || echo "WARNING: oc labels strict check line not clean - see aug_oc_chain.log"
RN=$D/canonical_aug127_f; ON=$D/canonical_256_aug127_f; LN=$AUD/k11_labels/chain_aug127_f
rm -rf $RN $ON $LN; mkdir -p $RN $ON $LN/ep
echo "### $(date -u) link raw + 256"
for src in $D/canonical_aug100 $D/canonical_aug_oc; do (cd $src && find libero_gen_goal_chain_hdf5 -name "*.hdf5" | while read f; do mkdir -p $RN/$(dirname $f); ln $src/$f $RN/$f; done); done
for src in $D/canonical_256_aug100 $D/canonical_256_aug_oc; do (cd $src && find libero_gen_goal_chain_hdf5 -type f | while read f; do mkdir -p $ON/$(dirname $f); ln $src/$f $ON/$f; done); done
python3 - <<PY
import json, glob, os, collections
K, RN, LN, AUD = '$K', '$RN', '$LN', '$AUD'
keep = set()
for f in ('aug_place_filter.json', 'aug_place_filter_oc.json'):
    for r in json.load(open(f'{K}/{f}'))['rows']:
        if r['place_err'] is not None and r['place_err'] <= 0.01:
            keep.add((r['task'], r['key']))
fam = lambda t: 'open' if t.startswith('open') else 'push' if t.startswith('push') else 'turn_on' if t.startswith('turn_on') else 'pick_place'
counts = collections.defaultdict(lambda: [0, 0, 0])   # family -> [tasks, episodes before, kept]
kept_uids = set()
for src in ('$D/canonical_aug100', '$D/canonical_aug_oc'):
    for mf in glob.glob(src + '/libero_gen_goal_chain_hdf5/**/*.manifest.json', recursive=True):
        m = json.load(open(mf))
        task = os.path.basename(m['canonical_path']).replace('_demo.hdf5', '')
        eps = m['episodes']; k = [e for e in eps if (task, e['demo_key']) in keep]
        new = m['canonical_path'].replace(src + '/', RN + '/'); assert os.path.exists(new), new
        m['canonical_path'] = new
        if isinstance(m.get('canonical'), dict): m['canonical']['path'] = new
        m['episodes'] = k
        m['aug_filter'] = dict(rule='placement <= 1 cm (Fable 2220b9d)', n_before=len(eps), n_kept=len(k))
        c = counts[fam(task)]; c[0] += 1; c[1] += len(eps); c[2] += len(k)
        kept_uids |= {e['episode_uid'] for e in k}
        if k:
            json.dump(m, open(mf.replace(src + '/', RN + '/'), 'w'), indent=1)
        else:
            print('no kept episode, manifest dropped:', task)
idx = {}; fails = {}
for L in (AUD + '/k11_labels/chain_aug100', AUD + '/k11_labels/chain_aug_oc'):
    a = json.load(open(L + '/index.json'))
    if not idx: idx = {k: v for k, v in a.items() if k not in ('episodes', 'failures', 'merged_from')}; idx['episodes'] = {}
    assert a['schema'] == idx['schema'] and a['image_size'] == idx['image_size'] and a['convention'] == idx['convention']
    for uid, e in a['episodes'].items():
        if uid in kept_uids:
            assert uid not in idx['episodes'], uid
            os.link(f"{L}/ep/{e['file']}", f"{LN}/ep/{e['file']}"); idx['episodes'][uid] = e
idx['failures'] = {}; idx['merged_from'] = [AUD + '/k11_labels/chain_aug100', AUD + '/k11_labels/chain_aug_oc']
idx['filter'] = 'placement <= 1 cm (Fable 2220b9d)'
json.dump(idx, open(LN + '/index.json', 'w'))
missing = kept_uids - set(idx['episodes']); print('kept episodes', len(kept_uids), 'labelled', len(idx['episodes']), 'missing labels', len(missing))
print('| family | tasks | episodes | kept (placement <= 1 cm) | % |'); print('|---|---|---|---|---|')
for f, (t, n, k) in sorted(counts.items()):
    print(f'| {f} | {t} | {n} | {k} | {100 * k / max(n, 1):.1f} |')
T = [sum(v[i] for v in counts.values()) for i in range(3)]
print(f'| total | {T[0]} | {T[1]} | {T[2]} | {100 * T[2] / max(T[1], 1):.1f} |')
PY
echo "hdf5 raw $(find $RN -name '*.hdf5' | wc -l), manifests $(find $RN -name '*.manifest.json' | wc -l), 256 files $(find $ON -type f | wc -l), label files $(ls $LN/ep | wc -l)"
export CODE=/home/guanchenhao/BPP_cvpr_k111E
export PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP_ROOT
M=$(ls $RN/libero_gen_goal_chain_hdf5/demonstration_data/*/*.manifest.json)
cd $CODE; $PY tools/ksp11/labels.py check --root $LN --manifest $M --roles train --strict 2>&1 | tail -1
echo "### $(date -u) BUILD127F_DONE"
