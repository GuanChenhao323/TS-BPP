# G-a(eta) - v10.1 ego layer pre-check (spec §15.4)

checkpoint: `/data/guanchenhao/ts_bpp/runs/k9_s0v92c_chain/checkpoints/latest.ckpt`; config: `ksp10_E_full`; ego_metric: `task_weighted`; demos: 1555

- **a_spearman_eta_time: PASS** - median Spearman(eta, chunk index) = 1.000 (>= 0.9); frac >= 0.9 = 1.000; plateaus = 1094
- **b_pause_eta_shift: FAIL** - median per-demo max |d eta| = 0.119 (<= 0.05); frac_le_0.05 = 0.293; demos = 1191
- **c_speed_eta_shift: FAIL** - speed_0.5: median per-demo max |d eta| = 0.263 (<= 0.1), frac_le_0.1 = 0.233, median over pairs = 0.021; speed_2: median per-demo max |d eta| = 0.178 (<= 0.1), frac_le_0.1 = 0.335, median over pairs = 0.000
- **d_cross_demo: PASS** - [task_weighted] frac(|eta_hat - eta_B| <= 0.25) = 0.806 (>= 0.8), median |d| = 0.137; [pooled] frac = 0.877 (PASS), median |d| = 0.084; pairs = 1427, skipped (K_A != K_B) = 128

**G-a(eta): FAIL** - spec §15.4: (d) fails -> ego_metric pooled (ksp10_E_pooled), then the wrist-encoder fallback; do not start training

## 1b.4 item 3 — 5-step 1-GPU smoke of `ksp10_E_full` (0414 g4, 2026-10-18 04:13–05:01 UTC): PASS
Run `runs/k10_smoke_E_full` (config at c4174e9, i.e. E_full rebased on L2). Last train-log row (step 31):
loss 0.964 (finite), M 14, K 2, `p_t_mean` 1.02 (in [0, 2K − 1] = [0, 3]), `eta_t_mean` 0.465 (present),
t_fwd 0.61 s / step (L3 smoke 0.44 s: + the frozen wrist-ViT pass), t_bwd 0.32 s; `step_seconds` 67 s is the data-loader
cold start of the smoke (as in Phase 0), not a step-time measurement. warm_start.json: same kind as L3
(new ksp10 keys, the 12 U-Net cond tensors re-initialised, unexpected 0).
Decision (Fable, 2026-10-17 ≈ 22:25 PDT): `ksp10_E_pooled` 2 ep on 1010 g0–5 now (gate (d): pooled 0.877 vs task_weighted
0.806); E_pooled smoke in parallel as insurance; the updated-tool reruns for both metrics follow below.

## Rerun with the updated tool (1f92fc8: interior / edge split, p90, gate = (d)), 0414 g2, 04:28–07:23 UTC
Both metrics, 311 training tasks, 1555 demos (the same sample as the first run). Full sections:
`audit/k10_P1b/eta_check_v2_ksp10_E_full/eta_check.md`, `…_v2_ksp10_E_pooled/eta_check.md` (copied below in short).

| criterion | `ksp10_E_full` (task_weighted) | `ksp10_E_pooled` (pooled) | threshold |
|---|---|---|---|
| (a) median Spearman(η, chunk index) | 1.000 PASS | 1.000 PASS | ≥ 0.9 |
| (b) pause: interior p90 \|Δη\| (median) | **0.161** (0.031) FAIL | **0.136** (0.021) FAIL | ≤ 0.05 |
| (b) pause: edge p90 (median) | 0.000 (0.000) | 0.000 (0.000) | reported |
| (c) speed_0.5: interior p90 (median) / edge p90 | **0.188** (0.047) / 0.493 FAIL | **0.211** (0.046) / 0.462 FAIL | ≤ 0.1 |
| (c) speed_2: interior p90 (median) / edge p90 | **0.480** (0.148) / 0.332 FAIL | **0.365** (0.086) / 0.364 FAIL | ≤ 0.1 |
| (d) cross-demo frac(\|Δ\| ≤ 0.25), median \|Δ\| | 0.806, 0.137 PASS | **0.877, 0.084** PASS | ≥ 0.8 (gate) |
| verdict line | PASS WITH NOTES | PASS WITH NOTES | |

n: (b) 3080 interior / 4167 edge chunks over 1191 demos (K-mismatch skipped 364); (c) K-mismatch skipped 155 (speed_0.5)
/ 567 (speed_2); (d) 1427 pairs, 128 skipped (K_A ≠ K_B).

Executor's reading (for Fable):
1. **The (b) pause shift is in the plateau interior, not at the edges**: edge chunks have p90 = 0.000 for both metrics,
   interior p90 = 0.16 / 0.14. The edge-jitter explanation does not account for (b) on these numbers. For (c) both
   interior and edge chunks move (edge p90 0.33–0.49, interior p90 0.19–0.48).
2. Metric choice per the rule ("E_full 2 ep only if pooled's interior-(c) p90 is above threshold and > 2× task_weighted's"):
   pooled / task_weighted interior (c) = 0.211 / 0.188 (speed_0.5, 1.1×) and 0.365 / 0.480 (speed_2, pooled lower) → no
   E_full run; `ksp10_E_pooled` (training on 1010 since 05:48 UTC) stays the E run.
