# G-a(eta) - v10.1 ego layer pre-check (spec §15.4)

checkpoint: `/data/guanchenhao/ts_bpp/runs/k9_s0v92c_chain/checkpoints/latest.ckpt`; config: `ksp10_E_full`; ego_metric: `task_weighted`; demos: 1555

- **a_spearman_eta_time: PASS** - median Spearman(eta, chunk index) = 1.000 (>= 0.9); frac >= 0.9 = 1.000; plateaus = 1094
- **b_pause_eta_shift: FAIL** - median per-demo max |d eta| = 0.119 (<= 0.05); frac_le_0.05 = 0.293; demos = 1191
- **c_speed_eta_shift: FAIL** - speed_0.5: median per-demo max |d eta| = 0.263 (<= 0.1), frac_le_0.1 = 0.233, median over pairs = 0.021; speed_2: median per-demo max |d eta| = 0.178 (<= 0.1), frac_le_0.1 = 0.335, median over pairs = 0.000
- **d_cross_demo: PASS** - [task_weighted] frac(|eta_hat - eta_B| <= 0.25) = 0.806 (>= 0.8), median |d| = 0.137; [pooled] frac = 0.877 (PASS), median |d| = 0.084; pairs = 1427, skipped (K_A != K_B) = 128

**G-a(eta): FAIL** - spec §15.4: (d) fails -> ego_metric pooled (ksp10_E_pooled), then the wrist-encoder fallback; do not start training
