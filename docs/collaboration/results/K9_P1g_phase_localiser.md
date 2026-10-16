# K9 P1g: phase-aware nearest-point localiser (spec §15.11) — G-a against p_obj, smoke stopped

SSH executor, 2026-10-16 14:42 → 16:42 UTC (07:42 → 09:42 PDT). Code `cvpr27-dev` b30b1ce (`pytest ksp9/tests` on the
server: **106 passed**, incl. the eval 1-chunk ring buffer and the loader's t−20 world frame). G-a `--dp-ref object` on
the v92c Stage 0 checkpoints (no retraining), online 1-chunk phase as the gate, oracle (Viterbi) phase and the
unconstrained localiser (`off` = P1f) reported alongside. g6 Chain / g7 Combination, sharing the GPUs with the BPP
2-epoch reference. Outputs `audit/k9_ga_v92c_phase_{chain,comb}/`; copies in `results/K9_P1g/`.

## Headline

**Chain still below 0.85: p* vs p_obj = 0.838 (train) / 0.825 (held-out) with the online phase. Per instruction the
Stage 1 smoke was STOPPED (16:42 UTC, epoch 2 at 61 %, progress 0.23).** Combination: 0.900 / 0.939.

* The phase constraint helps Chain by +0.035 (0.803 → 0.838) and Combination by +0.001. Even the ORACLE phase gives
  only 0.852 / 0.835 (Chain) and 0.908 / 0.951 (Combination): **most of the remaining Chain error is not a phase error**.
* The online phase says "changing" too often: of the rows the Viterbi path calls static, 30 % (Chain train) / 25 %
  (held-out) / 29 % (Combination train) are called changing online and therefore still go to a transit polyline;
  changing rows are recognised in 95–96 %.
* Median |p* − p_obj| dropped a lot (Chain 0.093 → 0.041): the rows that are right are now exactly right; the far
  fraction moved little.

## Localisation against p_obj (frac |p* − p_obj| ≤ 0.25; criterion ≥ 0.85 on the training split)

| | Chain train | Chain held-out | Comb. train | Comb. held-out |
|---|---|---|---|---|
| **online phase (gate)** | **0.838** | **0.825** | 0.900 | 0.939 |
| oracle phase (Viterbi) | 0.852 | 0.835 | 0.908 | 0.951 |
| no phase (`off`, = P1f) | 0.803 | 0.782 | 0.899 | 0.930 |
| p_self vs p_obj (reference) | 0.990 | 0.990 | 0.999 | 0.998 |
| online: median \|p* − p_obj\| | 0.041 | 0.047 | — | — |
| online: wrong plateau frac(\|dp\| ≥ 0.75) | 0.056 | 0.058 | — | — |
| online: over / under (> 0.25 / < −0.25) | 0.075 / 0.087 | 0.075 / 0.100 | — | — |
| integer k* accuracy (reference) | 0.823 | 0.811 | — | — |
| rows with p_obj (undefined) | 18 077 (220) | 788 (10) | 7 746 (0) | 512 (0) |

Against p_self (the P1e target) the online numbers are 0.842 / 0.831 (Chain). Wrong plateau and overshoot pass.

## Online vs Viterbi phase (rows = online static / changing, columns = Viterbi static / changing)

| | Chain train | Chain held-out | Comb. train | Comb. held-out |
|---|---|---|---|---|
| matrix | [[6602, 468], [2793, 8434]] | [[297, 15], [98, 388]] | [[3156, 11], [1271, 3308]] | [[201, 2], [83, 226]] |
| Viterbi-static rows called static online | 70 % | 75 % | 71 % | 71 % |
| Viterbi-changing rows called changing online | 95 % | 96 % | 100 % | 99 % |

## Stage 1 Chain smoke (stopped) — what it showed before the stop

Run `k9_s1_chain_smoke` (b30b1ce, init v92c Chain Stage 0, ws6, real 7-epoch schedule), 14:42 → 16:42 UTC, stopped at
step 7 011 (progress 0.230, epoch 2 of 2 at 61 %). (The 13:54 UTC launch with the pre-§15.11 localiser was stopped at
14:40 when b30b1ce arrived; its logs are in `audit/k9_s1_smoke_oldloc_20261016/`.) Checkpoints kept:
`epoch_0001_ema.ckpt`, `latest.ckpt` (the localiser has no parameters: re-scorable with any later localiser).
Per-decile means of the 702 logged rows (log_every 10):

| decile | steps | progress | l_diff | l_seq | l_static | l_inv | l_loc | K | K_partner | n_pause_plateaus | beta_value | geo_dp_within | geo_overshoot | k_star_mean | rho_t_mean | w_diff | step_seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1-701 | 0.023 | 0.307 | 2.397 | 0.096 | 9.669 | 0.000 | 2.085 | 2.042 | 0.099 | 0.000 | 0.515 | 0.260 | 0.464 | 0.115 | 0.152 | 0.916 |
| 2 | 711-1411 | 0.046 | 0.065 | 0.554 | 0.023 | 8.694 | 0.000 | 2.000 | 2.000 | 0.070 | 0.000 | 0.445 | 0.294 | 0.430 | 0.031 | 0.257 | 0.907 |
| 3 | 1421-2111 | 0.069 | 0.042 | 1.199 | 0.020 | 9.847 | 0.000 | 2.000 | 2.000 | 0.014 | 0.000 | 0.451 | 0.252 | 0.399 | 0.042 | 0.361 | 0.907 |
| 4 | 2121-2811 | 0.092 | 0.036 | 0.975 | 0.034 | 10.520 | 0.000 | 2.057 | 2.014 | 0.014 | 0.000 | 0.418 | 0.279 | 0.411 | 0.033 | 0.464 | 0.909 |
| 5 | 2821-3511 | 0.115 | 0.031 | 1.600 | 0.021 | 8.363 | 0.000 | 2.043 | 2.100 | 0.043 | 0.040 | 0.408 | 0.282 | 0.441 | 0.051 | 0.567 | 0.901 |
| 6 | 3521-4211 | 0.138 | 0.028 | 1.777 | 0.111 | 8.364 | 0.000 | 2.071 | 2.057 | 0.029 | 0.068 | 0.477 | 0.257 | 0.455 | 0.048 | 0.671 | 0.903 |
| 7 | 4221-4911 | 0.161 | 0.027 | 1.020 | 0.218 | 11.373 | 0.000 | 2.029 | 2.014 | 0.000 | 0.070 | 0.475 | 0.220 | 0.403 | 0.041 | 0.774 | 1.191 |
| 8 | 4921-5611 | 0.184 | 0.026 | 1.003 | 0.014 | 12.342 | 0.000 | 2.057 | 2.014 | 0.057 | 0.076 | 0.415 | 0.293 | 0.430 | 0.037 | 0.877 | 0.906 |
| 9 | 5621-6311 | 0.207 | 0.025 | 1.550 | 0.018 | 10.400 | 0.000 | 2.100 | 2.071 | 0.043 | 0.081 | 0.415 | 0.251 | 0.398 | 0.062 | 0.976 | 0.905 |
| 10 | 6321-7011 | 0.230 | 0.024 | 1.452 | 0.081 | 14.405 | 0.000 | 2.086 | 2.029 | 0.057 | 0.088 | 0.411 | 0.256 | 0.418 | 0.045 | 1.000 | 0.904 |

* **β**: frozen at 0 until progress 0.10, then 0.040 → 0.089 at progress 0.23, still rising ≈ +0.005 per decile; at
  the G-b point (end of epoch 2, progress ≈ 0.29) the trend gives ≈ 0.10 — borderline for β > 0.1.
* **Training-time localiser on the training batches is much weaker than in G-a**: geo_dp_within 0.41–0.52 and
  geo_overshoot 0.22–0.29 over the whole run (G-a on the same Stage 0 features: 0.84 / 0.075). The two are not the same
  rows (G-a: partner demo rows D′ vs prompt D; training: the logged batch's query frames, with the t−20 world frame and
  the training transforms), but the gap is large — worth a look before the main run.
* l_diff 0.024 at the end (BPP R1@256 Chain at the same point of its schedule: ≈ 0.02); l_loc 0 throughout as required;
  K ≈ 2.0–2.1 per batch (Chain training demos are mostly single-skill); step time 0.90 s (one decile 1.19 s, cause not
  identified).

## Other
* BPP 2-epoch Chain reference (ws2, g6 / g7) keeps running (≈ 38 % of epoch 1 at 15:37 UTC; ETA ≈ 19:50 UTC). Its
  training step time is inflated while G-a shared g6 / g7 (14:42 → 16:38 UTC); step time is reported only.
* g0–5 are free since 16:42 UTC; nothing launched (waiting for Fable / Opus). The Combination baselines remain queued
  on 1010 (watcher: no 6 free GPUs there yet).
