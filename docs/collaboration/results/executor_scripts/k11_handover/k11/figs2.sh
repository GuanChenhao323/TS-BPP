#!/bin/bash
# M9 progress (L2-aug vs BPP-aug, reloc 5 cm, same task / init) + aug (one 8 cm independent child)
source /data/guanchenhao/ts_bpp/k7/env.sh
CODE=/home/guanchenhao/BPP_cvpr_k13; cd $CODE
export PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP_ROOT:$BPP_ROOT/deps/LIBERO:$BPP_ROOT/deps/robomimic
F=tools/ksp11/figs/paper_figs.py; O=$AUD/paper_figs; A=$AUD/k11G
TK=open_the_top_drawer_and_then_put_the_wine_bottle_on_top_of_the_cabinet_demo
T=$A/k11G_l2_aug7/reloc_0.05/trials/$TK/init_010.json; B=$A/k11G_bpp_aug7/reloc_0.05/trials/$TK/init_010.json
echo "### $(date -u) progress"
$PY $F progress --trial $T --compare $B --label 'L2-aug (ours)' --compare-label BPP-aug --data256 /data/guanchenhao/ts_bpp/data/canonical_256 --out $O/progress_wine_top_drawer 2>&1 | tail -3
REL=libero_gen_goal_chain_hdf5/demonstration_data/libero_goal_chain_selected_inverse_view/put_the_bowl_on_the_stove_and_then_put_the_wine_bottle_on_top_of_the_cabinet_demo.hdf5
echo "### $(date -u) aug"
$PY $F aug --src /data/guanchenhao/ts_bpp/data/canonical_256/$REL --child /data/guanchenhao/ts_bpp/data/canonical_256_aug100/$REL --aug-name demo_0_aug04 \
  --camera $AUD/k11_labels/cam_agentview_chain.npz --out $O/aug_bowl_stove_wine 2>&1 | tail -3
echo "### $(date -u) FIGS2_DONE"
