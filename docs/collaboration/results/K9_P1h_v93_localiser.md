# K9 P1h: v9.3 localiser (spec §15.12) — G-a against p_obj on the v92c checkpoints: PASSES

SSH executor, 2026-10-16 19:17 → 21:21 UTC (12:17 → 14:21 PDT). Code `cvpr27-dev` ca28519 + 30319a2 (test fix, see
K9_P2a). `k9_gate_a.py --dp-ref object` (online phase gate, oracle / off reported) and `k9_loc_errors.py
--world-sidecar` on the v92c Stage 0 checkpoints, no retraining; g6 Chain / g7 Combination (sharing with the BPP
2-epoch reference). `ga_*.json` record `localizer_metric: task_weighted`, `localizer_phase: static_only`. Outputs
`audit/k9_ga_v93_{chain,comb}/`, `audit/k9_loc_v93/`; copies in `results/K9_P1h/`.

## Headline

**Chain frac(|p* − p_obj| ≤ 0.25) = 0.877 (train) / 0.885 (held-out) ≥ 0.85 — passes. Combination 0.923 / 0.965.**
The task-weighted metric does most of the work: without any phase constraint (`off`) Chain is already 0.854 / 0.853
(P1g `off`: 0.803 / 0.782). Plateau-interior rows are now right (0.941 / 0.977); mid-transit remains the weakest class
(0.759 / 0.728), as Fable expected.

## Localisation against p_obj (frac within 0.25)

| | Chain train | Chain held-out | Comb. train | Comb. held-out |
|---|---|---|---|---|
| **online phase (gate)** | **0.877** | **0.885** | 0.923 | 0.965 |
| oracle phase | 0.888 | 0.900 | 0.929 | 0.967 |
| off (no phase) | 0.854 | 0.853 | 0.924 | 0.965 |
| P1g online (b30b1ce, for comparison) | 0.838 | 0.825 | 0.900 | 0.939 |
| p_self vs p_obj | 0.990 | 0.990 | 0.999 | 0.998 |
| median \|p* − p_obj\| (online) | 0.036 | 0.031 | 0.022 | 0.020 |
| wrong plateau frac(\|dp\| ≥ 0.75) | 0.043 | 0.029 | 0.016 | 0.000 |
| over / under | 0.060 / 0.063 | 0.060 / 0.056 | 0.047 / 0.030 | 0.020 / 0.016 |
| integer k* accuracy (reference) | 0.834 | 0.831 | 0.883 | 0.900 |
| rows with p_obj (undefined) | 18 077 (220) | 788 (10) | 7 746 (0) | 512 (0) |

All three §15.9.4 criteria pass on both suites (within ≥ 0.85, wrong plateau < 0.10, overshoot < 0.15).
K, edge recall and Jaccard are unchanged (same checkpoints, same extractor).

## By class (`k9_loc_errors`, p* vs p_obj / p_self vs p_obj)

| class | Chain train (n) | Chain held-out (n) | Comb. train (n) | Comb. held-out (n) |
|---|---|---|---|---|
| edge band | 0.880 / 0.998 (10 723) | 0.896 / 0.998 (481) | 0.907 / 0.999 (3 924) | 0.947 / 0.996 (247) |
| mid transit | **0.759** / 0.943 (2 810) | **0.728** / 0.949 (136) | 0.859 / 0.999 (1 064) | 0.939 / 1.000 (82) |
| plateau interior | 0.941 / 1.000 (4 544) | 0.977 / 1.000 (171) | 0.971 / 1.000 (2 758) | 1.000 / 1.000 (183) |
| rows far (\|dp\| > 0.25): edge / mid / plateau | 1 289 / 686 / 270 | 46 / 36 / 4 | 324 / 154 / 81 | 14 / 5 / 0 |

P1f → P1h (Chain train): edge 0.800 → 0.880, plateau 0.859 → 0.941, mid 0.725 → 0.759.

## Online phase
Confusion unchanged from P1g (same phase rule on the same features; rows = online static / changing, columns =
Viterbi static / changing): Chain train [[6602, 468], [2793, 8434]], held-out [[297, 15], [98, 388]]; Combination
[[3156, 11], [1271, 3308]] / [[201, 2], [83, 226]]. With `static_only` the 30 % Viterbi-static rows called changing are
unconstrained, and the oracle-vs-online gap is now only 0.011 / 0.015 (Chain).

## Next
Phase 2 under v9.4 (§15.13) is running: Stage 1 Chain smoke #5 passed G-a′ at step 500 (0.840, flat, no l_seq
collapse; details in K9_P2). G-b follows the 2-epoch end.
