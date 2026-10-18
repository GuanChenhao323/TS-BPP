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
