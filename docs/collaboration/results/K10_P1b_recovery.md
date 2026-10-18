# K10 Phase 1b.1 — recovery on the existing epoch-2 checkpoints (P4 row first) + attention calibration

SSH executor, 2026-10-18 01:10 UTC (2026-10-17 18:10 PDT). All 1b.1 cells are in (4 models × P2 / P3 / P4). Held-out Chain, 10 tasks × 50 inits = 500 episodes per cell, `--seed 2 --n-inits 50`,
E0 / K7 P1h protocol (`--perturbation P4|P2|P3`, P2 `distance_m=0.08`), policy kind and flags of K9 P2d / P2e
(ksp9 path, `--ksp9-mask-flip vertical`, canonical_256). Recovery stats: `tools/ksp/eval_analyze.py recovery`; paired
differences: `eval_analyze.py compare` (task-stratified bootstrap, 10 000 resamples).

Checkpoints (epoch-2 EMA of the official 7-epoch schedule, ws6): abs-PE + bias = `k9_s1v96abspe_chain_smoke`
(sha e57bf7a7…, the K9 P2e 60.8 cell), M0_tempo = `k9_m0tempo_chain` (93200b31…), BPP R1@256 = `k9_bppr1_256_chain`
(117e3831…); L3 = `k10_ksp10_L3_full` epoch_0002_ema (ksp10 path, `--ksp9-world-key agentview_world_256 --log-attention`).

Deviation: the three ksp9-path recovery evals were started before 1b.1 asked for `--log-attention` and run without it
(as their clean references); RSR / time-to-recovery do not use attention. L3 runs with `--log-attention` (as its clean).
Machines: P4 and P2 for all models on 0414; P3 for all models on the A100 box (same BPP commit ec29e62, same
checkpoints by sha256, same data by file sizes), so every row compares models on one machine.

## P4 (0414)
| model | clean (ref) | P4 success [95 % CI] | triggered / applied | RSR [95 % CI] | time to recovery (s, n) | recovered-stage frac |
|---|---|---|---|---|---|---|
| abs-PE + bias | 60.8 | **10.6** [8.2, 13.0] | 379 / 378 | 13.8 [10.6, 17.2] | 6.9 (86) | 0.23 |
| M0_tempo | 60.0 | 15.6 [13.0, 18.4] | 383 / 380 | 20.5 [17.1, 23.9] | 6.6 (116) | 0.31 |
| BPP R1@256 | 57.6 | 12.2 [9.6, 14.8] | 371 / 370 | 16.2 [13.0, 19.5] | 7.2 (104) | 0.28 |
| L3 | 52.0 | 14.4 [11.8, 17.2] | 355 / 355 | 19.7 [16.1, 23.4] | 6.2 (107) | 0.30 |
| **L2 (MAIN)** | 61.2 | 14.2 [11.4, 17.0] | 373 / 373 | 19.0 [15.5, 22.5] | 7.0 (115) | 0.31 |

Paired success differences on P4: abs-PE + bias − BPP **−1.6** [−4.6, +1.4]; M0_tempo − BPP +3.4 [−0.2, +6.8];
**abs-PE + bias − M0_tempo −5.0 [−8.4, −1.4]**; L3 − BPP +2.2 [−1.2, +5.6], L3 − M0_tempo −1.2 [−4.8, +2.6],
L3 − abs-PE + bias +3.8 [+0.8, +6.8]; L2 − BPP +2.0 [−1.2, +5.2], L2 − M0_tempo −1.4 [−5.0, +2.2],
L2 − abs-PE + bias +3.6 [+0.2, +7.0].

Per task, P4 success (BPP / abs-PE + bias / M0_tempo): middle_drawer 0.24 / 0.30 / 0.38; top_drawer 0 / 0 / 0;
push_plate 0 / 0 / 0; bowl_on_plate 0.04 / 0.08 / 0.00; bowl_on_cabinet 0.10 / 0.06 / 0.24; cheese_on_plate
0.04 / 0.08 / 0.12; cheese_on_cabinet 0 / 0 / 0; wine_front_of_stove 0.28 / 0.22 / 0.28; wine_on_rack 0.06 / 0.02 / 0.00;
turn_on_stove 0.46 / 0.30 / 0.54.

Reading (executor): on P4 the world-coordinate bias on top of absolute slots does **not** recover better than the
clock-only models; it is 5 points below M0_tempo (CI excludes 0) and level with BPP. The expected "abs-PE + bias ≫
M0_tempo on P4" is not observed at epoch 2. Re-localisation time from the p_t trace and the recovery curve
(`k9_recovery_curve.py`) follow with the full set.

## P2, 8 cm (0414)
| model | P2 success [95 % CI] | triggered / applied | RSR [95 % CI] | time to recovery (s, n) | recovered-stage frac |
|---|---|---|---|---|---|
| abs-PE + bias | **23.4** [20.2, 26.6] | 392 / 389 | 11.6 [8.5, 14.9] | 5.5 (146) | 0.38 |
| M0_tempo | 18.6 [15.6, 21.8] | 407 / 397 | 9.1 [6.5, 11.8] | 5.4 (129) | 0.32 |
| BPP R1@256 | 17.6 [14.6, 20.8] | 399 / 394 | 7.4 [5.1, 9.9] | 5.1 (124) | 0.31 |
| L3 | 18.0 [15.0, 21.0] | 403 / 395 | 9.6 [6.8, 12.4] | 5.4 (136) | 0.34 |
| **L2 (MAIN)** | 20.6 [17.6, 23.6] | 391 / 386 | 8.0 [5.4, 10.9] | 5.2 (129) | 0.33 |

Paired: **abs-PE + bias − BPP +5.8 [+2.0, +9.6]**; M0_tempo − BPP +1.0 [−2.8, +4.8]; **abs-PE + bias − M0_tempo
+4.8 [+1.0, +8.6]**; L3 − BPP +0.4 [−3.2, +4.0], L3 − M0_tempo −0.6 [−4.2, +2.8], **L3 − abs-PE + bias −5.4
[−9.4, −1.4]**; L2 − BPP +3.0 [−0.8, +6.8], L2 − M0_tempo +2.0 [−1.8, +5.8], L2 − abs-PE + bias −2.8 [−6.8, +1.0]. Unlike P4 / P3, on object displacement the world term helps: it is the only condition so far
where abs-PE + bias beats both clock-only models with CIs excluding 0.

## P3 (A100, all three models on the same machine)
| model | P3 success [95 % CI] | triggered / applied | RSR [95 % CI] | time to recovery (s, n) | recovered-stage frac |
|---|---|---|---|---|---|
| abs-PE + bias | **10.8** [8.2, 13.6] | 429 / 429 | 7.9 [5.6, 10.5] | 4.6 (109) | 0.25 |
| M0_tempo | 13.2 [10.4, 16.2] | 438 / 438 | 10.7 [8.0, 13.7] | 4.7 (110) | 0.25 |
| BPP R1@256 | 10.0 [7.6, 12.6] | 445 / 445 | 9.0 [6.5, 11.5] | 4.0 (109) | 0.24 |
| L3 | 11.4 [8.8, 14.2] | 438 / 438 | 10.0 [7.3, 12.8] | 5.3 (120) | 0.27 |
| **L2 (MAIN)** | 11.4 [8.8, 14.2] | 447 / 447 | 10.5 [7.8, 13.2] | 4.9 (115) | 0.26 |

Paired: abs-PE + bias − BPP +0.8 [−2.4, +4.0]; M0_tempo − BPP +3.2 [+0.0, +6.4]; abs-PE + bias − M0_tempo
−2.4 [−5.6, +0.8]; L3 − BPP +1.4 [−1.6, +4.4], L3 − M0_tempo −1.8 [−5.2, +1.6], L3 − abs-PE + bias
+0.6 [−3.0, +4.2]; L2 − BPP +1.4 [−1.6, +4.4], L2 − M0_tempo −1.8 [−5.2, +1.6], L2 − abs-PE + bias
+0.6 [−2.8, +4.0]. Same picture as P4: the world term on top of the slots does not help recovery; M0_tempo is the best
of the three on both P4 and P3.

## Summary so far (success, 500 episodes per cell)
| model | clean | P2 8 cm | P3 | P4 |
|---|---|---|---|---|
| abs-PE + bias | 60.8 | **23.4** | 10.8 | 10.6 |
| M0_tempo | 60.0 | 18.6 | **13.2** | **15.6** |
| BPP R1@256 | 57.6 | 17.6 | 10.0 | 12.2 |
| L3 | 52.0 | 18.0 | 11.4 | 14.4 |
| **L2 (MAIN)** | 61.2 | 20.6 | 11.4 | 14.2 |

abs-PE + bias − M0_tempo: P2 +4.8 [+1.0, +8.6], P3 −2.4 [−5.6, +0.8], P4 −5.0 [−8.4, −1.4]. Mixed at epoch 2: the
world term helps on P2 (8 cm object displacement) and does not on P3 / P4.

## Recovery curve, P4 (`tools/ksp9/k9_recovery_curve.py`, `audit/k10_P1b/recovery/curve_P4/recovery_curve.json`)
Recovery rate by time-of-perturbation bin (5 bins; `null` = no triggered trial in the bin):
| model | n triggered | rate by time bin |
|---|---|---|
| L3 | 355 | — / 0.21 / 0.20 / 0.07 / 0.00 |
| abs-PE + bias (v9.6) | 379 | 0.00 / 0.16 / 0.14 / 0.00 / 0.14 |
| M0_tempo | 383 | — / 0.24 / 0.19 / 0.17 / 0.00 |
| BPP R1@256 | 371 | 0.00 / 0.19 / 0.16 / 0.00 / 0.11 |
`rate_by_progress` (by the model's own p_t at the perturbation) exists only for the two models with a localiser
(L3: 0.38 / 0.21 / 0.19 / 0.00 / 0.10; v9.6: 0.21 / 0.16 / 0.13 / 0.00 / 0.06). Most triggers fall in bins 2–3; the
end bins hold few trials.

## Attention calibration (A100, 50 clean trials each: 10 tasks × inits 0–4, `--log-attention`)
| model | clean (these 50) | sink mass | prompt mass |
|---|---|---|---|
| BPP R1@256 ep2 | 68 % | 0.39 | 0.61 (chunks) |
| M0_tempo ep2 | 62 % | 0.47 | 0.53 (chunks) |
| L3 ep2 (first 50 clean trials of its 500, 0414) | — | 0.75 | 0.25 (chunk 0.11 + event 0.14) |
| L4 ep2 (same) | — | 0.999 | 0.001 |

BPP / M0 from the ksp9 trial field `attention_summary.sink_mass` (per call, mean over calls); L3 / L4 from
`ksp10_summary.attn_mass_mean` (mean over calls and layers) — the layer / head averaging of the two paths may differ.
Cross-machine note: the BPP calibration trials did not reproduce per trial against the same inits on 0414 (26 / 50
agree, 34 vs 26 successes; p ≈ 0.14) — outcomes are not bit-reproducible run to run, so only rates are compared.
