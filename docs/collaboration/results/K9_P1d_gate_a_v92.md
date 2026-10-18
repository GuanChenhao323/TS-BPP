# K9 P1d: v9.2 Stage 0 → G-a §15.4

SSH executor, 2026-10-16 (UTC; PDT = UTC − 7). Code `cvpr27-dev` 8a035d7 + engineering fixes (below). Machine 0414,
GPUs 6 / 7 (world size 1 each; GPUs 0–5 run the Chain baselines). Server outputs `/data/guanchenhao/ts_bpp/audit/
k9_ga_v92/` (G-a), `.../k9_ga_v92/render/` (render checks); copies in `results/K9_P1d/`.

## Headline

**G-a v9.2 (as run): FAIL on two checks, pass on the others — but the Stage 0 schedule was broken (engineering bug,
fix 3 below), so these numbers are from an under-trained Stage 0. A schedule-fixed rerun (v92c) is running.**

* Boundaries are found: teacher recall **0.91 / 0.89** (Chain train / held-out), **0.95 / 0.97** (Combination);
  precision 0.90 / 0.87, 0.93 / 0.97. (v9.0: recall 0, every demo K = 2.)
* Jaccard pass: pause (inserted-chunk edges excluded, §15.6.1) 0.94 / 0.95 Chain, 0.90 / 0.85 Combination; speed
  0.87 / 0.85, 0.94 / 0.93; speed_0.5 (reported separately) 0.91 / 0.90, 0.97 / 0.96.
* Geometric k*: **Chain 0.783 / 0.721 — FAIL** (≥ 0.8); Combination 0.890 / 0.898 pass; overshoot 0–3 % (pass).
* K median: **detected K Chain 2 (train; 1 018 × 2, 537 × 3) / 3 (held-out), Combination 2 / 2.** Against the target
  in the task (3 / 2) Chain train fails, Combination passes. The script's own check compares with K_teacher =
  teacher boundaries + 1 (Chain 3 / 5, Combination 3 / 3) and fails both suites — that K_teacher counts segments
  between boundaries, while the plateau K counts plateaus (P1c: plateaus = ⌈n_b / 2⌉ + 1 → Chain 3, Combination 2).
  **The two counts are not the same quantity; the method owners should say which one the gate means.** Not changed.
* **Stage 0 schedule bug (fix 3)**: `training.max_train_steps = 3000` capped the epoch, but BPP sized the LR
  scheduler and the KSP9 curriculum from the full epoch (324 062 / 109 552 batches). Effects in these runs: progress
  ended at 0.009 / 0.027, **match_mode stayed forced_monotone for all 3 000 steps** (the 30 % switch to
  hungarian_adaptive never happened) and **the LR never left the 5 % warm-up** (ended at ~19 % / ~55 % of the configured
  LR). The v9.0 Stage 0 runs had the same defect. Fixed in 1038c8b (cap-aware schedule, test); rerun v92c on g6 / g7
  with G-a per suite — results to follow in an addendum. Per runbook: report, no tuning.

## G-a §15.4 (`k9_gate_a.py`, Stage 0 v92 latest.ckpt, 5 demos per training task, all held-out demos)

| metric | Chain train | Chain held-out | Comb. train | Comb. held-out | threshold | pass |
|---|---|---|---|---|---|---|
| demos | 1 555 | 50 | 820 | 50 | | |
| K detected median (hist) | 2 ({2: 1018, 3: 537}) | 3 ({2: 10, 3: 40}) | 2 (all 820) | 2 (all 50) | target 3 / 2 | Chain **no**, Comb. yes |
| K_teacher (boundaries + 1) median (hist) | 3 ({1: 38, 2: 16, 3: 865, 4: 149, 5: 485, 6: 2}) | 5 ({3: 5, 4: 14, 5: 30, 6: 1}) | 3 ({1: 5, 2: 24, 3: 791}) | 3 (all 50) | script: K = K_teacher ± 0.5 | **no** / **no** |
| plateau-edge recall (±1 chunk) | 0.913 | 0.887 | 0.948 | 0.970 | ≥ 0.8 | yes |
| edge precision (all / plateau starts) | 0.904 / 0.955 | 0.872 / 0.967 | 0.929 / 0.985 | 0.970 / 1.000 | — | — |
| Jaccard pause (inserted chunks excluded) | 0.940 | 0.954 | 0.895 | 0.847 | ≥ 0.8 | yes |
| Jaccard speed (training range) | 0.874 | 0.852 | 0.942 | 0.933 | ≥ 0.8 | yes |
| Jaccard speed_0.5 (separate) | 0.914 | 0.904 | 0.971 | 0.960 | ≥ 0.8 | yes |
| geometric k* accuracy | **0.783** | **0.721** | 0.890 | 0.898 | ≥ 0.8 | Chain **no** |
| overshoot | 0.026 | 0.020 | 0.000 | 0.000 | < 15 % | yes |
| localiser rows | 18 158 | 796 | 7 746 | 512 | | |

`gate_a.json`: passed = false (K_chain_eq_teacher, K_combination_eq_teacher, k_star_accuracy false; jaccard,
teacher_recall, overshoot true). Files `K9_P1d/gate_a.json`, `ga_chain.{json,md}`, `ga_combination.{json,md}`.

Reading the K rows: Combination demos have 2 teacher boundaries (grasp, release); the detector finds one changing
segment between two plateaus (K = 2) whose two edges are the two boundaries (recall 0.95–0.97) — consistent with the
plateau count, inconsistent with "boundaries + 1". Chain train demos with 3 detected plateaus are the minority (35 %);
held-out Chain demos have more teacher boundaries than training ones (K_teacher median 5 vs 3, i.e. 4 vs 2 boundaries).

## Stage 0 training logs (log-only rerun `k9_s0v92b_*`, mean per decile)

The v92 runs logged only step 1 (fix 2); the logs below come from reruns of the identical config / code + the logging
fix (e9a0b5d), 3 000 rows each. Both runs still have the schedule defect (fix 3). The gate numbers above are from
the original v92 checkpoints.

Chain `k9_s0v92b_chain` (3 000 steps, 05:41 → 06:11 UTC, ws1, bs 8):

| decile | steps | loss | l_seq | l_static | l_inv | K | K_soft | n_edges | sigma0 | sigma_s | sigma_c | p_pt | p_tp | qP_static | geo_acc | geo_overshoot | step_seconds | match_mode |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1-300 | 30.647 | 9.414 | 0.423 | 20.811 | 2.387 | 2.509 | 2.773 | 0.032 | 1.000 | 4.000 | 0.200 | 0.300 | 0.771 | 0.751 | 0.067 | 0.320 | forced_monotone:300 |
| 2 | 301-600 | 30.553 | 9.471 | 0.394 | 20.687 | 2.373 | 2.480 | 2.747 | 0.034 | 1.000 | 4.002 | 0.200 | 0.300 | 0.799 | 0.771 | 0.053 | 0.310 | forced_monotone:300 |
| 3 | 601-900 | 29.128 | 9.454 | 0.319 | 19.354 | 2.363 | 2.477 | 2.727 | 0.032 | 1.001 | 4.005 | 0.200 | 0.300 | 0.802 | 0.770 | 0.056 | 0.297 | forced_monotone:300 |
| 4 | 901-1200 | 29.798 | 9.300 | 0.313 | 20.186 | 2.363 | 2.489 | 2.727 | 0.032 | 1.002 | 4.010 | 0.200 | 0.300 | 0.771 | 0.765 | 0.049 | 0.312 | forced_monotone:300 |
| 5 | 1201-1500 | 30.820 | 9.077 | 0.518 | 21.224 | 2.410 | 2.541 | 2.820 | 0.030 | 1.003 | 4.017 | 0.200 | 0.300 | 0.732 | 0.766 | 0.056 | 0.325 | forced_monotone:300 |
| 6 | 1501-1800 | 29.808 | 8.645 | 0.347 | 20.816 | 2.313 | 2.443 | 2.627 | 0.032 | 1.004 | 4.026 | 0.200 | 0.300 | 0.800 | 0.768 | 0.049 | 0.306 | forced_monotone:300 |
| 7 | 1801-2100 | 28.925 | 9.418 | 0.291 | 19.216 | 2.313 | 2.475 | 2.627 | 0.030 | 1.006 | 4.037 | 0.200 | 0.301 | 0.763 | 0.775 | 0.044 | 0.317 | forced_monotone:300 |
| 8 | 2101-2400 | 30.104 | 9.489 | 0.291 | 20.323 | 2.290 | 2.425 | 2.580 | 0.031 | 1.008 | 4.050 | 0.201 | 0.301 | 0.743 | 0.778 | 0.056 | 0.308 | forced_monotone:300 |
| 9 | 2401-2700 | 30.590 | 8.871 | 0.215 | 21.504 | 2.317 | 2.438 | 2.633 | 0.031 | 1.010 | 4.065 | 0.201 | 0.301 | 0.775 | 0.769 | 0.056 | 0.319 | forced_monotone:300 |
| 10 | 2701-3000 | 30.994 | 8.415 | 0.376 | 22.203 | 2.313 | 2.467 | 2.627 | 0.035 | 1.012 | 4.082 | 0.201 | 0.301 | 0.728 | 0.773 | 0.039 | 0.318 | forced_monotone:300 |

Combination `k9_s0v92b_comb` (3 000 steps, 06:11 → 06:35 UTC):

| decile | steps | loss | l_seq | l_static | l_inv | K | K_soft | n_edges | sigma0 | sigma_s | sigma_c | p_pt | p_tp | qP_static | geo_acc | geo_overshoot | step_seconds | match_mode |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1-300 | 24.530 | 12.479 | 0.333 | 11.718 | 2.047 | 2.132 | 2.093 | 0.043 | 1.000 | 4.001 | 0.200 | 0.300 | 0.790 | 0.844 | 0.018 | 0.230 | forced_monotone:300 |
| 2 | 301-600 | 24.993 | 12.748 | 0.294 | 11.950 | 2.067 | 2.155 | 2.133 | 0.041 | 1.001 | 4.005 | 0.200 | 0.300 | 0.826 | 0.858 | 0.020 | 0.216 | forced_monotone:300 |
| 3 | 601-900 | 23.691 | 11.810 | 0.205 | 11.676 | 2.030 | 2.124 | 2.060 | 0.049 | 1.002 | 4.013 | 0.200 | 0.300 | 0.859 | 0.859 | 0.016 | 0.223 | forced_monotone:300 |
| 4 | 901-1200 | 23.968 | 12.485 | 0.579 | 10.904 | 2.053 | 2.140 | 2.107 | 0.040 | 1.005 | 4.025 | 0.200 | 0.301 | 0.722 | 0.835 | 0.033 | 0.241 | forced_monotone:300 |
| 5 | 1201-1500 | 24.133 | 12.820 | 0.527 | 10.786 | 2.077 | 2.159 | 2.153 | 0.039 | 1.008 | 4.041 | 0.201 | 0.301 | 0.731 | 0.853 | 0.029 | 0.253 | forced_monotone:300 |
| 6 | 1501-1800 | 26.791 | 13.512 | 0.384 | 12.895 | 2.033 | 2.132 | 2.067 | 0.038 | 1.012 | 4.063 | 0.201 | 0.301 | 0.781 | 0.845 | 0.011 | 0.248 | forced_monotone:300 |
| 7 | 1801-2100 | 25.095 | 13.687 | 0.391 | 11.018 | 2.017 | 2.108 | 2.033 | 0.042 | 1.017 | 4.090 | 0.201 | 0.302 | 0.749 | 0.870 | 0.004 | 0.257 | forced_monotone:300 |
| 8 | 2101-2400 | 23.608 | 11.788 | 0.219 | 11.600 | 2.043 | 2.138 | 2.087 | 0.041 | 1.023 | 4.119 | 0.202 | 0.303 | 0.787 | 0.845 | 0.022 | 0.263 | forced_monotone:300 |
| 9 | 2401-2700 | 23.100 | 11.622 | 0.441 | 11.037 | 2.030 | 2.124 | 2.060 | 0.044 | 1.029 | 4.151 | 0.203 | 0.303 | 0.735 | 0.860 | 0.018 | 0.254 | forced_monotone:300 |
| 10 | 2701-3000 | 24.632 | 12.114 | 0.408 | 12.110 | 2.053 | 2.139 | 2.107 | 0.042 | 1.037 | 4.191 | 0.203 | 0.304 | 0.726 | 0.854 | 0.024 | 0.259 | forced_monotone:300 |

match_mode: forced_monotone in all 3 000 steps of both runs (the switch at 30 % progress never happened; progress at
step 3 000 = 0.009 Chain / 0.027 Combination). σ_s, σ_c, p_pt, p_tp move < 5 % from their initial values; K, l_seq,
l_inv and geo_acc are flat over the run — consistent with the LR still in warm-up.

## Robot-invisible render (`render256.py --robot-invisible`, R1 selection + 20 held-out tasks)

495 / 495 jobs, 2 814 489 frames, failures 0, job errors 0, **leak_demos 0** (leak_px_max 0 in every demo), 70–71
robot geoms hidden per scene. `obs/agentview_world_256` appended to the canonical_256 files (append mode).
00:10 → 03:27 UTC on 0414 (24 → 40 EGL workers on g6 / g7; NAS-bound ≈ 10 k frames / min).

| suite / split | files | demos | frames | first_frames_maxdiff median (p90) | still_pair_frac median | outside_mask_absdiff median (p90) |
|---|---|---|---|---|---|---|
| Chain train | 311 | 7 775 | 1 812 066 | 33 (43) | 0.199 | 1.75 (2.07) |
| Chain held-out | 10 | 500 | 159 125 | 1 (2) | 0.199 | 1.74 (2.14) |
| Combination train | 164 | 4 100 | 744 583 | 41 (150) | 0.275 | 2.14 (2.57) |
| Combination held-out | 10 | 500 | 98 715 | 42.5 (150) | 0.269 | 2.00 (2.22) |

first_frames_maxdiff = max |frame_j − frame_0| over the first 10 frames (uint8): in most demos (except Chain held-out)
the world is NOT still during the first 10 frames (objects settling after the reset; up to 150 in Combination). This
matters for σ₀ from the first chunks only (8a035d7): σ₀ is measured on a moving world in those demos. Reported, not
acted on. outside_mask_absdiff ≈ 2 grey levels (shadows / occlusion only). still_pair_frac = fraction of consecutive
frame pairs that are bit-identical.

Side-by-side strips `K9_P1d/sbs_{chain,combination}_{0,1}.png`: 6 frames per demo; **top row = robot-invisible
render, bottom row = stored RGB** (upright). Held objects are rendered (e.g. the bowl in the air), the arm is gone.

## P1b / P1c with the prompt normaliser (`--normalize prompt`)

The prompt normaliser is the identity on RGB ([0, 1]); CLIP normalisation happens once inside the ViT (input range
−1.79 … 2.15); the "ViT input must be CLIP-normalised" assertion never fired. Reruns `audit/k9_diag_norm`,
`audit/k9_plateau_norm`:
* P1b: every number identical to the raw run (e.g. Chain masked d_pool recall 0.485, ratio 1.08; reconstruction
  pooled K = 2 / teacher / uniform / random 0.502 / 0.210 / 0.192 / 0.220).
* P1c: 674 numeric summary values compared, 638 identical; the 36 that differ are all change/static ratios of the
  invisible image (static |Δw| ≈ 1e-4, i.e. a ratio of float noise; demos with an exactly-zero static floor are
  dropped, which changes n) plus a few uniform / random reconstruction means beyond the 4th decimal (random draws). Edge recall /
  precision, K, σ₀, teacher reconstruction: identical.

## Engineering fixes (each its own commit on `cvpr27-dev`)

1. `e5a5008` imagesrc: canonical_256 path map idempotent. The Chain M0_tempo baseline (ws6, 7 epochs) died at the
   start of epoch 2 (ValueError …canonical_256… not in the subpath of …canonical): BPP rebuilds the batched dataset
   every epoch and the swap re-ran on already-swapped paths. Single-epoch Stage 0 was not affected. Test
   `test_imagesrc_idempotent.py` (fails on the crashed run's sources). Baselines restarted from scratch (no resume:
   that would have required editing the frozen-source receipts); 2-epoch smoke passed first.
2. `e9a0b5d` policy: `log_every = 1` logged only step 1 (`step % k == 1` is never true for k = 1). Test
   `test_log_every.py`.
3. `1038c8b` workspace: `max_train_steps` sizes the LR schedule and the curriculum (above). Test
   `test_capped_schedule.py`. Uncapped runs (baselines, full-epoch Stage 1) unchanged.
4. `f6dc0ec` diagnostics: run normaliser loaded after the ViT (BPP's load resets it); `--normalize` for P1c.
5. (earlier, before this phase) `b77846c` plateau_states dtype, `5cbe269` test width. `ksp9/tests`: 98 passed.

## Deviations / notes
* World size 1 per suite (g6 / g7) instead of 6: GPUs 0–5 run the baselines; same per-step batch as the config (bs 8).
* G-a used the original v92 checkpoints; the per-decile logs are from the log-only reruns (same config and code apart
  from logging) — they describe the same training dynamics, not the same random draw.
* Pending: v92c (schedule-fixed) Stage 0 + G-a, addendum to this report.


## Addendum (2026-10-16 09:20 UTC): v92c — schedule-fixed Stage 0, gate script e640789

Runs `k9_s0v92c_{chain,comb}` (code 1038c8b: `max_train_steps` sizes the LR schedule + curriculum; otherwise the v92
config), 3 000 steps each, ws1 on g6 / g7, 06:25 → 07:02 UTC. Progress reached 0.9997, match_mode switched to
hungarian_adaptive at step 901 (30 %). G-a with the method owner's gate script `e640789` (K_teacher = ⌈n_b / 2⌉ + 1,
per-split K medians, per-demo exact match), one process per suite (g6 Chain, g7 Combination), 07:11 → 08:48 UTC.
Outputs `audit/k9_ga_v92c_{chain,comb}/`, `audit/k9_loc_v92c/`; copies in `results/K9_P1d/v92c/`.

### Headline

**Combination passes every check. Chain fails only the geometric k* accuracy (0.768 / 0.694), slightly LOWER than
the untrained v92 (0.783 / 0.721).** K now agrees in all four columns. The k* errors are a **one-chunk lag at the
partner's plateau edges**: 79 % (train) / 72 % (held-out) of the wrong Chain rows lie within ±1 chunk of an edge, the
sign is −1 in 85 % / 88 % of them, and at the edge chunk itself about half of all rows are wrong in BOTH suites
(Chain 52 % / 54 %, Combination 50 % / 50 %). σ_s did not tighten during training (1.00 → 1.08). Report only, no tuning.

### G-a v92c (training tasks / held-out tasks)

| metric | Chain train | Chain held-out | Comb. train | Comb. held-out | threshold | pass |
|---|---|---|---|---|---|---|
| K detected median (hist) | 2 ({2: 923, 3: 631, 4: 1}) | 3 ({2: 6, 3: 44}) | 2 (all 820) | 2 (all 50) | = K_teacher | yes |
| K_teacher ⌈n_b/2⌉+1 median (hist) | 2 ({1: 38, 2: 881, 3: 634, 4: 2}) | 3 ({2: 5, 3: 44, 4: 1}) | 2 ({1: 5, 2: 815}) | 2 (all 50) | | |
| per-demo exact K match | 0.889 | 0.880 | 0.994 | 1.000 | reported | |
| edge recall | 0.936 | 0.915 | 0.933 | 0.970 | ≥ 0.8 | yes |
| edge precision (all / starts) | 0.886 / 0.932 | 0.862 / 0.957 | 0.914 / 0.985 | 0.970 / 1.000 | | |
| Jaccard pause (inserted excluded) | 0.918 | 0.953 | 0.891 | 0.847 | ≥ 0.8 | yes |
| Jaccard speed | 0.890 | 0.898 | 0.935 | 0.933 | ≥ 0.8 | yes |
| Jaccard speed_0.5 (separate) | 0.930 | 0.919 | 0.954 | 0.947 | | |
| **geometric k* accuracy** | **0.768** | **0.694** | 0.889 | 0.898 | ≥ 0.8 | **Chain no** |
| overshoot | 0.030 | 0.028 | 0.000 | 0.000 | < 15 % | yes |
| localiser rows | 18 297 | 798 | 7 746 | 512 | | |

(Each suite ran in its own G-a process, so each `gate_a.json` shows the other suite's K check as False / n/a; the
combined verdict above is from the two per-suite files.) v92 → v92c: recall, Jaccard, K essentially unchanged;
Chain k* 0.783 → 0.768 (train), 0.721 → 0.694 (held-out); Combination k* 0.890 → 0.889, 0.898 → 0.898.

### Where the k* errors fall (`tools/ksp9/checks/k9_loc_errors.py`, ab22444)

Same checkpoints, demos, partner pairing and matching as G-a, localiser only (row counts identical to G-a: 18 297 /
798 / 7 746 / 512). Classes by the distance of the partner row to the nearest partner plateau edge: edge band ≤ 1
chunk, else mid transition (phase T) or plateau interior (phase P).

| | Chain train | Chain held-out | Comb. train | Comb. held-out |
|---|---|---|---|---|
| wrong rows | 4 244 | 244 | 858 | 52 |
| … in edge band (≤ 1) | 3 369 (79 %) | 176 (72 %) | 849 (99 %) | 51 (98 %) |
| … mid transition | 316 (7 %) | 16 (7 %) | 0 | 0 |
| … plateau interior | 559 (13 %) | 52 (21 %) | 9 | 1 |
| accuracy edge / mid / plateau | 0.69 / 0.89 / 0.88 | 0.64 / 0.89 / 0.70 | 0.78 / 1.00 / 1.00 | 0.79 / 1.00 / 0.99 |
| error sign −2 / −1 / +1 | 78 / 3 610 / 556 | 8 / 214 / 22 | 0 / 858 / 0 | 0 / 52 / 0 |
| wrong / rows at edge distance 0 | 2 217 / 4 256 (52 %) | 98 / 181 (54 %) | 820 / 1 640 (50 %) | 50 / 100 (50 %) |
| wrong / rows at edge distance 1 | 1 152 / 6 616 (17 %) | 78 / 306 (25 %) | 29 / 2 284 (1 %) | 1 / 147 (1 %) |
| wrong by K pair (prompt → partner) | 3→3 2 711, 2→2 989, 3→2 467 | 3→3 201, 3→2 36 | 2→2 858 | 2→2 52 |

Observations (for the method owners):
* The dominant error is k* = target − 1 at the partner's edge chunk (the first chunk of a new segment): the
  localiser still assigns the previous event. At that chunk the accuracy is ≈ 50 % in both suites — Combination's
  errors are almost exclusively this case. These distance-0 rows are what keep Chain below 0.8: scored as
  correct, Chain would be 0.889 / 0.817 (arithmetic only, not a gate number).
* Chain additionally has errors beyond the edge chunk: distance 1 (17 % / 25 % wrong), and plateau-interior errors in
  held-out 3 → 3 pairs (accuracy 0.70) — the two-skill demos.
* Mid-transition rows are 89 % (Chain) / 100 % (Combination) correct, so the polyline-nearest-point part is not the
  main problem.
* σ_s widened during training (1.004 → 1.076 Chain, 1.004 → 1.075 Combination), σ_c 4.0 → 4.5 / 4.4; p_pt, p_tp
  ≈ +3 %. The rest band c · σ_s did not tighten as the v9.2 note expected.

### Stage 0 v92c logs (mean per decile; full tables `K9_P1d/v92c/stage0_deciles_*.md`)

| run | decile 1 → 10 | loss | l_seq | l_inv | K | σ_s | σ_c | geo_acc | match_mode |
|---|---|---|---|---|---|---|---|---|---|
| Chain | 1 | 31.0 | 9.22 | 21.35 | 2.36 | 1.004 | 4.03 | 0.752 | forced_monotone |
| Chain | 4 | 20.7 | 8.39 | 11.94 | 2.36 | 1.046 | 4.30 | 0.758 | hungarian_adaptive |
| Chain | 10 | 20.1 | 7.46 | 12.34 | 2.40 | 1.076 | 4.50 | 0.754 | hungarian_adaptive |
| Comb. | 1 | 24.4 | 12.35 | 11.72 | 2.05 | 1.004 | 4.02 | 0.844 | forced_monotone |
| Comb. | 4 | 21.2 | 11.52 | 9.05 | 2.06 | 1.045 | 4.23 | 0.828 | hungarian_adaptive |
| Comb. | 10 | 20.9 | 11.29 | 9.22 | 2.06 | 1.075 | 4.39 | 0.846 | hungarian_adaptive |

The loss drop at decile 4 is the matching switch (l_inv under hungarian_adaptive), not learning; l_seq falls ~19 % /
~9 %, K and geo_acc are flat.

### Other
* Baselines: Chain M0_tempo complete (7 epochs, 07:15 UTC); Chain BPP R1@256 running on g0–5 since 07:15 UTC.
* Commits since the report: bcc2367 (server-only tests skip without torch / omegaconf / BPP), ab22444 (k9_loc_errors).
