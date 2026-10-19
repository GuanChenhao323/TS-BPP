# K11 P0 — Combination 13 ep: BPP R1@256 61.4, M0_tempo 73.0, L2 (ksp10) 66.4 — L2 − BPP +5.0 [+0.6, +9.4], L2 − M0 −6.6 [−10.4, −2.8]

SSH executor, 2026-10-18 (UTC). v11 pre-work item 2 (Fable). Both runs: Combination suite, official 13 epochs, seed 0,
`canonical_256`, ws6 × batch 100, the recipe of the matching Chain runs (`k9_bppr1_256_chain` / `k9_m0tempo_chain`),
code `cvpr27-dev` 58096cd (`BPP_cvpr_k9`, `tools/ksp9/train_ksp9.py`). Plan
`audit/libero_formal_data_plan_200gb_20260930.json`, sidecar `audit/source_protocol_snapshot_20261001_v1/manifest.json`.
- `k9_bppr1_256_comb` (config `bpp_r1_256`): 0414 g0,1,3,5,6,7, 2026-10-18 11:53 → 16:28 UTC (≈ 17 min / epoch training,
  ≈ 21 min incl. saves; 4.6 h).
- `k9_m0tempo_comb` (M0_tempo): 1010; epochs 1–8 on 2026-10-17 (the run died at the epoch-8 save on the storage-walk race,
  fixed in d7e7ba0); resumed from the complete epoch-8 `training_state` 2026-10-18 15:35 → 17:20 UTC (≈ 16 min / epoch).

Eval: held-out Combination clean, 10 tasks × 50 inits, `--seed 2`, `r1_post_action`, `--ksp9-mask-flip vertical`, image root
`canonical_256`, at the epoch-2 EMA and at the final checkpoint. **Checkpoint note**: "final selected" = the epoch-13 EMA;
no checkpoint selection on the held-out tasks was done (the runs have no in-training rollout eval, so
`unseen_test_mean_score` selection would select on the test set).

## Result
| model (Combination) | epoch 2 EMA | epoch 13 EMA |
|---|---|---|
| BPP R1@256 (`k9_bppr1_256_comb`) | 32.6 [29.0, 36.4] | **61.4** [58.0, 64.8] |
| M0_tempo (`k9_m0tempo_comb`) | 36.2 [32.2, 40.2] | **73.0** [70.0, 76.0] |
| L2 (`k10_comb`, ksp10_combination) | 46.6 [42.8, 50.4] (re-run 48.4) | **66.4** [63.2, 69.4] |
| reference: BPP R1 (224) `bpp_r1_combination164_13epochs_seed0_20261001`, latest | – | 63.2 (`k7_r1_comb_clean50_r1_post_action`, same seed / inits) |

Paired on (task, init), task-stratified bootstrap 10 000:
- M0_tempo − BPP@256, epoch 13: **+11.6 [+7.4, +16.0]**; epoch 2: +3.6 [−0.8, +8.0].
- L2 − BPP@256, epoch 13: **+5.0 [+0.6, +9.4]**; epoch 2: +14.0 [+9.6, +18.4].
- L2 − M0_tempo, epoch 13: **−6.6 [−10.4, −2.8]**; epoch 2: +10.4 [+6.0, +14.8].
- L2 epoch 2, the two evals of the same checkpoint (early check on 1010 g7 / post-training on 0414 g0, same seed / inits):
  48.4 vs 46.6, paired +1.8 [−0.8, +4.4] — rollout nondeterminism across machines / runs; the early value is used above.
- BPP@256 epoch 13 − the earlier BPP R1 (224) Combination: −1.8 [−6.4, +2.8] (the 256 re-train reproduces the reference).

Per task (success %, 50 inits each):
| task | BPP ep2 | BPP ep13 | M0 ep2 | M0 ep13 | L2 ep2 | L2 ep13 | old BPP R1 |
|---|---|---|---|---|---|---|---|
| pick_up_the_black_bowl_from_table_center_and_place_it_on_the_cookie_box | 32 | 78 | 32 | 98 | 46 | 86 | 70 |
| pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate | 12 | 66 | 20 | 86 | 20 | 64 | 56 |
| pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_in_the_black_bowl_next_to_the_ramekin | 34 | 48 | 38 | 60 | 46 | 38 | 74 |
| pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_stove | 74 | 90 | 66 | 90 | 90 | 90 | 90 |
| pick_up_the_black_bowl_on_the_cookie_box_and_place_it_in_the_black_bowl_on_the_wooden_cabinet | 24 | 74 | 34 | 90 | 28 | 94 | 80 |
| pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_wooden_cabinet | 0 | 0 | 2 | 0 | 0 | 2 | 4 |
| pick_up_the_black_bowl_on_the_plate_and_place_it_in_the_black_bowl_on_the_table_center | 16 | 38 | 22 | 58 | 46 | 28 | 26 |
| pick_up_the_black_bowl_on_the_plate_and_place_it_on_the_table_center | 28 | 40 | 38 | 64 | 62 | 78 | 52 |
| pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_ramekin | 40 | 84 | 52 | 100 | 54 | 92 | 100 |
| pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_between_the_plate_and_the_ramekin | 66 | 96 | 58 | 84 | 74 | 92 | 80 |

`pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_wooden_cabinet` is ≈ 0 for every model and checkpoint.

## L2 Combination (third set)
`k10_comb` = `implementation/ksp10/configs/ksp10_combination.yaml` (body identical to `ksp10_chain` = the L2 switches;
`test_configs.py` 9 passed), `--suite combination`, init = the v92c Combination Stage 0 (`k9_s0v92c_comb`, complete),
`cvpr27-v10` 33ecae1, 0414 g0,1,3,5,6,7, 2026-10-18 16:31 → 21:38 UTC (resolved `num_epochs` 13, batch 100; ≈ 23 min /
epoch incl. saves; train rc 0). Evals as above plus `--ksp9-world-key agentview_world_256 --log-attention`.

Reading: on Combination, L2 is ahead of both baselines early (epoch 2: +14.0 vs BPP, +10.4 vs M0) but at 13 epochs it is
between them: above BPP@256 (+5.0, CI just excluding 0) and below M0_tempo (−6.6, CI excluding 0). Per task, L2 is
below M0 on 5 of 10 tasks at epoch 13 (largest: `…next_to_the_cookie_box…next_to_the_ramekin` 38 vs 60,
`…on_the_plate…in_the_black_bowl_on_the_table_center` 28 vs 58), and both of those L2 tasks drop from epoch 2 to 13
(46 → 38, 46 → 28). (On Chain at 7 ep: L2 81.6, BPP@256 81.8, M0 79.4.)

## Files
`$AUD/k11_p0/{bppr1_256_comb,m0tempo_comb}_ep{2,0002,13,0013}_clean` (+ `.log`); launch scripts `k7/k9/post_chain.sh`,
`bppcomb_final.sh`, `comb_ep2_eval.sh`, `m0comb_resume.sh`, `k10comb.sh`, `l2comb_ep2_early.sh`.
