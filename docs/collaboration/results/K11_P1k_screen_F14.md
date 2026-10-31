# K11 Screen F14 — v14 / v14z (metric servo, `servo_z_at event`) vs the L2 twin (executor, 2026-10-31)

Runbook Phase 1l (2c5eed0 → 325ae4b). Milestones, storage and the oracle comparison are in `K14_servo_geom.md` §8–10. The relocation failure geometry is in `K14_reloc_failure_geometry.md`.

## Setup

Both runs:
- **Data:** `canonical_aug100_35` (5 233 aug episodes), w3, aug query / prompt 0.5 / 0.5.
- **Training:** ws4, 2 ep of the 7-ep schedule, seed 0, v92c Chain Stage 0 init, code `BPP_cvpr_k14` (83f3255 + the eval_run servo / corr knockout choices).

| run | config | servo dims | GPUs | trained (UTC) | rc |
|---|---|---|---|---|---|
| `k14F_v14` | `ksp11_chain_aux_v14` | xy | 1–4 | 09:40–14:31 | 0 |
| `k14F_v14z` | `ksp11_chain_aux_v14z` | xyz | 0, 5, 6, 7 | 10:19–15:14 | 0 |

The twin is `k13F_l2` (Screen F13, reused).

Evals:
- Epoch-2 EMA, held-out Chain 10 × 50, seed 2, `r1_post_action`, n-envs 25, labels `chain_heldout`, `/dev/shm` BPP.
- 500 trials per cell. Brackets = task-stratified bootstrap 95 % CI. No hung cells.
- M11 check: `n_ee_events == n_packed` in 500 / 500 `kf_summary` records (v14 clean).

## 1. Cells

| cell | **v14** | **v14z** | **L2 twin** | v14 − L2 | v14z − L2 |
|---|---|---|---|---|---|
| clean | 36.8 [32.8, 40.8] | 39.2 [35.2, 43.2] | 61.6 [57.6, 65.6] | **−24.8** | **−22.4** |
| reloc 5 cm ind | 21.6 [18.4, 24.8] | 20.0 [16.8, 23.0] | 35.0 [31.0, 39.0] | −13.4 | −15.0 |
| reloc 8 cm ind | 9.8 [7.8, 12.0] | 10.6 [8.2, 13.0] | 12.0 [9.4, 14.6] | −2.2 | −1.4 |
| reloc 10 cm ind | 5.2 [3.4, 7.0] | 4.6 [3.0, 6.2] | 5.2 [3.4, 7.0] | 0.0 | −0.6 |
| reloc 5 cm rel | 24.8 [21.4, 28.4] | 25.0 [21.6, 28.6] | 41.4 [37.4, 45.4] | −16.6 | −16.4 |
| reloc 8 cm rel | 16.0 [13.2, 19.0] | 15.0 [12.2, 17.8] | 20.8 [17.6, 24.0] | −4.8 | −5.8 |
| reloc 10 cm rel | 9.0 [6.6, 11.4] | 9.2 [6.8, 11.6] | 13.6 [10.8, 16.4] | −4.6 | −4.4 |
| P2 8 cm | 13.2 [10.4, 16.0] | 12.6 [9.8, 15.4] | 21.2 [18.0, 24.4] | −8.0 | −8.6 |
| pause_long | 40.4 [36.4, 44.4] | 37.4 [33.4, 41.2] | 60.2 [56.4, 64.0] | −19.8 | −22.8 |
| knockout corr (clean) | 19.6 [16.4, 23.0] | 20.6 [17.2, 24.0] | — | −17.2 vs clean | −18.6 vs clean |
| knockout corr (8 cm ind) | 3.6 [2.2, 5.2] | 2.8 [1.6, 4.2] | — | −6.2 vs 8 cm | −7.8 vs 8 cm |
| knockout R (clean) | 28.6 [25.0, 32.2] | 23.2 [19.8, 26.8] | — | −8.2 vs clean | −16.0 vs clean |
| knockout servo (clean) | **2.4** [1.2, 3.6] | **0.0** [0, 0] | — | −34.4 vs clean | −39.2 vs clean |

**Decision rule (Phase 1l step 6): not met for either run.**
- No 8 / 10 cm cell (either mode) is ≥ L2 + 5. The best is v14's 10 cm ind at 0.0.
- Clean is −24.8 / −22.4 vs the required ≥ L2 − 2.
- The knockout-corr clause (run − knockout corr ≥ 5 at 8 cm ind) is met (+6.2 / +7.8), but the rule fails on the first two clauses.

v14 and v14z are within CI of each other on every cell. The extra z servo dim changes nothing measurable.

## 2. Direction split (first relocated object vs the base → object ray; k11_finals_split rule)

| cell | v14 toward / sideways / away | v14z toward / sideways / away | L2 toward / sideways / away | n (t / s / a) |
|---|---|---|---|---|
| 5 cm ind | 25.0 / 22.5 / 15.5 | 22.2 / 20.8 / 15.5 | 43.5 / 34.9 / 26.2 | 108 / 289 / 103 |
| 8 cm ind | 12.0 / 10.7 / 5.6 | 8.7 / 13.0 / 5.6 | 22.8 / 11.7 / 3.7 | 92 / 300 / 108 |
| 10 cm ind | 7.7 / 5.1 / 3.7 | 6.6 / 5.5 / 1.5 | 12.1 / 5.1 / 0.7 | 91 / 274 / 135 |
| 5 cm rel | 31.2 / 23.4 / 21.6 | 24.1 / 23.7 / 29.9 | 48.2 / 38.1 / 43.3 | 112 / 291 / 97 |
| 8 cm rel | 12.5 / 20.1 / 6.9 | 11.5 / 18.5 / 7.9 | 30.2 / 20.1 / 13.9 | 96 / 303 / 101 |
| 10 cm rel | 9.0 / 11.9 / 3.5 | 10.1 / 10.7 / 5.7 | 18.0 / 14.4 / 9.2 | 89 / 270 / 141 |

- The L2 twin is much better when the object moves *toward* the base: 22.8 vs 12.0 / 8.7 at 8 cm ind.
- The servo runs are slightly better on *away* (5.6 vs 3.7 at 8 cm ind, 3.7 vs 0.7 at 10 cm). That is within CI given n ≈ 100–135.

## 3. Per task (clean / reloc 5 cm / reloc 8 cm ind; v14 · v14z · L2)

| task | clean | 5 cm | 8 cm |
|---|---|---|---|
| open middle drawer → cream cheese on stove | 32 · 38 · 74 | 16 · 10 · 30 | 2 · 2 · 8 |
| open top drawer → wine bottle on cabinet | 36 · 34 · 66 | 18 · 24 · 56 | 10 · 18 · 32 |
| push plate to stove → bowl on plate | 10 · 14 · 16 | 4 · 8 · 4 | 2 · 2 · 0 |
| bowl on plate → cream cheese in bowl | 12 · 18 · 48 | 6 · 4 · 18 | 0 · 2 · 6 |
| bowl on cabinet → cream cheese on plate | 48 · 52 · 72 | 14 · 22 · 38 | 4 · 6 · 10 |
| cream cheese on plate → bowl on cream cheese | 48 · 48 · 54 | 28 · 20 · 34 | 2 · 8 · 4 |
| cream cheese on cabinet → wine bottle in bowl | 18 · 44 · 66 | 14 · 12 · 22 | 0 · 2 · 0 |
| wine bottle in front of stove → bowl on stove | 58 · 50 · 68 | 38 · 26 · 46 | 20 · 10 · 10 |
| wine bottle on rack → bowl on cabinet | 36 · 20 · 58 | 6 · 4 · 32 | 0 · 4 · 4 |
| turn on stove → bowl on stove | 70 · 74 · 94 | 72 · 70 · 70 | 58 · 52 · 46 |

The clean deficit is broad: 9 / 10 tasks are lower than L2. The largest gaps are on the drawer and "in the bowl" tasks.

## 4. Training log (rank-0 means; `servo_ratio_far` mean has a heavy tail, so see the medians in K14 §8c–8e)

| window (steps) | v14 `l_diff` | v14z `l_diff` | L2 `l_diff` | v14 cos_far / g_far / θ° / κ / frac_far | v14 `l_servo` / `_zero` / `_const` | v14 shift_rms | v14z `l_servo` / `_zero` |
|---|---|---|---|---|---|---|---|
| 0–1000 | 0.2255 | 0.2252 | 0.2249 | 0.451 / 0.049 / −0.15 / 0.054 / 0.56 | 0.095 / 0.102 / 0.093 | 0.037 | 0.186 / 0.200 |
| 1000–3000 | 0.0403 | 0.0403 | 0.0372 | 0.442 / 0.122 / −0.27 / 0.054 / 0.62 | 0.080 / 0.097 / 0.088 | 0.088 | 0.148 / 0.193 |
| 3000–6531 | 0.0267 | 0.0273 | 0.0242 | 0.453 / 0.141 / 2.04 / 0.059 / 0.63 | 0.074 / 0.095 / 0.086 | 0.099 | 0.133 / 0.189 |
| 6531–9800 | 0.0233 | 0.0236 | 0.0217 | 0.491 / 0.146 / 2.47 / 0.060 / 0.61 | 0.075 / 0.098 / 0.090 | 0.103 | 0.131 / 0.192 |
| 9800–13062 | 0.0217 | 0.0222 | 0.0200 | 0.471 / 0.148 / 2.43 / 0.058 / 0.61 | 0.073 / 0.096 / 0.087 | 0.102 | 0.128 / 0.188 |

Ep-1 / ep-2 rank-0 summary (mean / median):

| | v14 ep 1 | v14 ep 2 | v14z ep 1 | v14z ep 2 |
|---|---|---|---|---|
| `servo_cos_far` | 0.450 / 0.452 | 0.481 / 0.469 | 0.449 / 0.453 | 0.480 / 0.468 |
| `servo_ratio_far` median | 1.57 | 1.20 | 1.56 | 1.22 |
| `servo_g_far` | 0.121 | 0.147 | 0.119 | 0.147 |
| θ (deg) | 1.00 | 2.45 | 0.95 | 2.44 |
| `l_servo` / `l_servo_zero` / `l_servo_const` | 0.079 / 0.097 / 0.088 | 0.074 / 0.097 / 0.089 | 0.146 / 0.192 / 0.177 | 0.130 / 0.191 / 0.177 |
| `servo_shift_rms` | 0.086 | 0.102 | 0.112 | 0.135 |
| `servo_kappa_mean` | 0.056 | 0.059 | 0.056 | 0.058 |
| `servo_frac_far` | 0.613 | 0.607 | 0.613 | 0.607 |
| `servo_valid_frac` | 1.00 | 1.00 | 1.00 | 1.00 |
| `servo_zc_event_frac` | 0.81 | 0.78 | 0.81 | 0.78 |
| `servo14_W_norm` | 0.32 | 0.52 | 0.57 | 0.87 |

(`servo_eps_rms` is not logged under v14.)

The servo runs' `l_diff` stays ≈ 0.002 above the twin's from step 1000 on (0.0217 vs 0.0200 in the last window).

## 5. Reading (executor)

**The input-shift servo costs clean and buys nothing at 8 / 10 cm.**
- Knockout servo gives clean ≈ 0 (2.4 / 0.0). The policy now depends on the shift entirely: the U-Net learned to undo / use it.
- Knockout corr (the target := the prompt's own key-state point) drops clean by 17–19 points and 8 cm by 6–8. Some of the success does come from the current-scene target.

**This matches the K14 analyses:**
- the direction is ≈ 0.48 cosine with the chunk mean, and the oracle on the same rows is 0.50 (K15 probe);
- the eval-time target lands ≈ 4.5 cm from the nearest object (reloc §2c);
- at 8 cm, when the arm goes for the relocated object it closes ≈ 2 cm short, toward the prompt's position (c_p −0.2). The missed grasps are the ≈ 3.5 cm undershoots (§2d).

Main model stays L2-aug; v14 / v14z are analysis-section rows.

## Files

- Cells: `$AUD/k14F/k14F_v14{,z}/<cell>/{summary,run}.json` + `trials/` (json + full-rate npz).
- Analysis: `k7/k11/k14/f14_analysis.py` → `f14_analysis.json`.
- Runs: only the epoch-2 EMAs remain in `runs/k14F_v14{,z}/checkpoints/`. The intermediates were deleted at 11:50 PDT for F15's headroom; see `K11_P1n_screen_F15.md` §0.
