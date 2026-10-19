# K11 P0 — CPU diagnosis of the L2 Combination traces (epoch 2 vs 13): p_t is monotone everywhere; the two two-bowl tasks do not share a p_t / static signature; sink mass rises for every task

SSH executor, 2026-10-19 (UTC). Runbook Phase 1e, "CPU diagnosis while the GPUs train". Evals: `k10_comb` (L2 Combination,
`ksp10_combination`) held-out Combination clean, seed 2, 50 inits, `--log-attention`: epoch-2 EMA (`l2_comb_ep0002_clean_early`
= the reported 46.6; `l2_comb_ep0002_clean` = its re-run 48.4) and epoch-13 EMA (`l2_comb_ep0013_clean`, 66.4). Script
`k7/k11/comb_diag.py` → `$AUD/k11_p0/comb_diag_L2.json`. Per trial from `ksp10_summary`: static fraction, p_t over the policy
calls (drop = consecutive calls with p_t decreasing by > 0.5), final p_t, K (= 2 for every trial), "reached" = final
p_t ≥ K − 1, attention mass sink / chunk (mean over calls and layers; event mass is 0 for L2).

## Per task (means over 50 trials; ep2 = the reported epoch-2 eval)
| task (pick_up_the_black_bowl…) | success ep2 → ep13 | static ep2 → ep13 | p_t drops ep2 → ep13 | final p_t ep2 → ep13 | reached ep2 → ep13 | sink ep2 → ep13 |
|---|---|---|---|---|---|---|
| …from_table_center…on_the_cookie_box | 0.46 → 0.86 | 0.62 → 0.54 | 0.004 → 0.002 | 0.94 → 0.98 | 0.70 → 0.80 | 0.42 → 0.57 |
| …in_the_top_drawer…on_the_plate | 0.20 → 0.64 | 0.56 → 0.70 | 0.011 → 0.005 | 0.52 → 0.74 | 0.42 → 0.70 | 0.47 → 0.61 |
| **…next_to_the_cookie_box…in_the_black_bowl_next_to_the_ramekin** (two bowls) | **0.46 → 0.38** | 0.60 → 0.62 | 0.002 → 0.000 | 0.78 → 0.69 | **0.64 → 0.38** | 0.52 → 0.62 |
| …next_to_the_plate…on_the_stove | 0.90 → 0.90 | 0.60 → 0.59 | 0.004 → 0.004 | 1.00 → 0.97 | 0.86 → 0.70 | 0.60 → 0.67 |
| …on_the_cookie_box…in_the_black_bowl_on_the_wooden_cabinet | 0.28 → 0.94 | 0.33 → 0.37 | 0.004 → 0.006 | 0.86 → 0.91 | 0.32 → 0.64 | 0.46 → 0.62 |
| …on_the_cookie_box…on_the_wooden_cabinet | 0.00 → 0.02 | 0.48 → 0.63 | 0.025 → 0.006 | 0.55 → 0.88 | 0.26 → 0.74 | 0.60 → 0.68 |
| **…on_the_plate…in_the_black_bowl_on_the_table_center** (two bowls) | **0.46 → 0.28** | **0.75 → 0.81** | 0.009 → 0.005 | 0.95 → 0.98 | 0.90 → **0.96** | 0.57 → 0.64 |
| …on_the_plate…on_the_table_center | 0.62 → 0.78 | 0.81 → 0.81 | 0.003 → 0.000 | 0.96 → 0.98 | 0.94 → 0.86 | 0.59 → 0.67 |
| …on_the_stove…on_the_ramekin | 0.54 → 0.92 | 0.62 → 0.45 | 0.013 → 0.001 | 0.86 → 0.95 | 0.66 → 0.30 | 0.57 → 0.67 |
| …on_the_wooden_cabinet…between_the_plate_and_the_ramekin | 0.74 → 0.92 | 0.67 → 0.60 | 0.000 → 0.000 | 0.99 → 0.98 | 0.84 → 0.44 | 0.41 → 0.61 |
The epoch-2 re-run (`l2_comb_ep0002_clean`) agrees within ±0.12 on success and ±0.10 on every trace column per task.

## Reading (numbers only)
1. p_t is monotone on every task at both epochs (drops ≤ 0.025 of the calls; ≤ 0.006 at epoch 13); no task shows a stuck or
   oscillating p_t.
2. The two two-bowl tasks do not share a signature: next_to_the_cookie_box… reaches the last segment less often at epoch 13
   (0.64 → 0.38, final p_t 0.78 → 0.69), on_the_plate…table_center reaches it more often (0.90 → 0.96) with the highest static
   fraction (0.81).
3. "Reached the last segment" does not track success across tasks (on_the_stove…ramekin 92 % success with 0.30 reached;
   between_the_plate_and_the_ramekin 92 % with 0.44).
4. Static fraction changes from epoch 2 to 13 in both directions (−0.17 … +0.15) without a pattern tied to the falling tasks.
5. Sink attention mass rises for every task (0.41–0.60 → 0.57–0.68; chunk mass falls correspondingly): epoch 13 reads the
   prompt chunks less on all tasks, the two falling tasks included.
