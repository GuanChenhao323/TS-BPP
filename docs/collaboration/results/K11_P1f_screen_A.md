# K11 Phase 1h — Screen A (V111A: ksp11_chain_aux, v11_1c, corr frozen + aux correspondence loss)

Executor (Opus), 2026-10-19 18:20 PDT. `runs/k111_screen_A` (1010 g0–7, ws8 × 100, stop after epoch 2, seed 0, init v92c Chain
Stage 0), code 2f4991d (worktree `BPP_cvpr_k111e`; v11_1c footprints, kf_event_rule v11_1, corr_dst_frame run_start,
corr_dst_target next_rest, corr_input 224), `--labels-root $AUD/k11_labels/chain_train`. Restarted on v11_1c at 14:17 PDT per
your 14:12 note (the v11_1b partial is `runs/k111_screen_A_v11_1b_partial`, no evals); trained 14:20 → 17:00 PDT (1.59 s/it;
both epochs, `epoch_0002_ema.ckpt`). **Evals launched 18:15 PDT** (my session restarted at 18:10 and the waiter that should have
launched them at 17:00 had died — ~75 min lost on 1010, sorry). Cells as they land below.

## Training health (rank-0 train log, mean per 500-step bin; 654 logged rows, steps 1–6531)

| steps | l_corr | corr_valid_frac | n_valid_dst | H_event (4 kinds) | H_random | H_ev / H_rand | g grasp / release / t_start / t_end / random | l_diff |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.838 | 0.662 | 234 | 0.344 | 0.622 | 0.55 | .1192 / .1192 / .1192 / .1192 / .1192 | 0.2432 |
| 500 | 1.176 | 0.663 | 230 | 0.233 | 0.483 | 0.48 | .1189 / .1192 / .1191 / .1192 / .1191 | 0.0468 |
| 1000 | 1.029 | 0.684 | 256 | 0.206 | 0.482 | 0.43 | .1178 / .1193 / .1184 / .1191 / .1187 | 0.0332 |
| 2000 | 0.779 | 0.648 | 220 | 0.171 | 0.427 | 0.40 | .1178 / .1199 / .1181 / .1191 / .1185 | 0.0239 |
| 3000 | 0.594 | 0.654 | 226 | 0.139 | 0.389 | 0.36 | .1178 / .1194 / .1188 / .1192 / .1186 | 0.0220 |
| 4000 | 0.492 | 0.639 | 216 | 0.127 | 0.358 | 0.35 | .1179 / .1196 / .1179 / .1191 / .1184 | 0.0202 |
| 5000 | 0.573 | 0.676 | 257 | 0.119 | 0.369 | 0.32 | .1185 / .1193 / .1190 / .1192 / .1190 | 0.0222 |
| 6000 | 0.467 | 0.661 | 226 | 0.117 | 0.333 | 0.35 | .1182 / .1196 / .1186 / .1193 / .1188 | 0.0199 |
| 6500 (last 31 steps) | 0.146 | 0.542 | 125 | 0.065 | 0.303 | 0.21 | .1192 / .1192 / .1192 / .1192 / .1190 | 0.0206 |

* The supervised correspondence keeps sharpening over both epochs: `l_corr` 1.84 → ~0.45, H_event 0.34 → ~0.12, and
  **H_event / H_random 0.55 → ~0.32 — the H half of the alive rule (≤ 0.7) holds throughout**.
* **The gates have not moved** (g 0.118–0.120 for every kind, init σ(−2) = 0.1192) — the zero-weight U-Net columns have not
  pulled any gradient into them in 6.5 k steps.

## Eval cells (held-out Chain 10 × 50, seed 2; `--ksp11-labels chain_heldout` for the online p_hit): pending
clean, P2 8 cm, pause_long, D2b nearest / farthest, relocation 3 / 5 cm (D2c), `--ksp11-knockout R`, `--ksp11-knockout both`.

## Cond-column norms (your 18:3x PDT diagnostic): **the U-Net uses the slow dims — Z and R columns grew from 0, not pinned near 0**

`k7/k11/cond_norms.py` on the EMA weights (`state_dicts['ema_model']`) of `epoch_0001_ema.ckpt` / `epoch_0002_ema.ckpt`; the 12
`model.*.cond_encoder.1` Linears, input 27 776 = dsed 128 + L2 16 896 (22 D) + Z 3 072 (4 D) + R 7 680 (10 D), D = 768; the Z / R
columns were exactly 0 at the start (gate_init zero_weight, `new_cond_columns_maxabs 0.0` in Phase 0′).

| checkpoint | ‖L2‖_F (all 12) | ‖Z‖_F | ‖R‖_F | Z / L2 | R / L2 |
|---|---|---|---|---|---|
| epoch 1 EMA | 75.48 | 9.19 | 19.66 | 0.122 | 0.260 |
| epoch 2 EMA | 105.49 | 15.21 | 26.95 | 0.144 | 0.255 |

Per layer (epoch 2): R / L2 0.085 (mid.1) … 0.339 (down.0.1); Z / L2 0.110 (down.2.x, up.0.x) … 0.242 (down.0.0). Per column
(RMS, since the blocks differ in width): an R column is 13–50 % of an average L2 column, a Z column 16–57 % (epoch 1 → 2: Z
grows faster, R keeps pace with L2). Both blocks grow in absolute size from epoch 1 to 2 (Z ×1.65, R ×1.37, L2 ×1.40) — "growing",
not "held at zero by weight decay". So the flat g (0.118–0.120) is the candidate gate inside the slow pathway staying shut,
not the U-Net ignoring the slow tokens: the head reads both Z and R; whether it *depends* on R is the knockout cell's job.
Screen B: same table as soon as its epoch-1 EMA exists (B restarted at 16:50 PDT after the storage-cap crash; epoch 0 ends
≈ 18:40 PDT).

### Screen B (v11.2: obs_dropout 0.3 + readout_offset) vs A at the same point — **B's R columns are 1.5× A's**

`runs/k112_screen_B/checkpoints/epoch_0001_ema.ckpt` (B restarted 16:50 PDT after the storage-cap crash; epoch 0 done 18:19 PDT).

| epoch-1 EMA | ‖L2‖_F | ‖Z‖_F | ‖R‖_F | Z / L2 | **R / L2** |
|---|---|---|---|---|---|
| A (v11_1c aux) | 75.48 | 9.19 | 19.66 | 0.122 | **0.260** |
| B (v11.2) | 77.38 | 10.51 | 29.71 | 0.136 | **0.384** |

R grows ×1.51 over A at equal training (Z ×1.14, L2 ×1.03); per layer the gap is largest in the down path (down.2.0 / 2.1
R/L2 0.47 / 0.49 vs 0.32 / 0.31; per-column RMS 0.70 / 0.72 vs 0.47 / 0.46) and smallest at mid.1 (0.11 vs 0.08). This is your
"dropout works" signal: with 30 % of the rows' agentview token zeroed the head pulls more weight onto the explicit slots. B's
epoch-2 EMA and the knockout cells will say whether it also *depends* on them.

## Interim eval (19:05 PDT, 7 of 10 tasks, ≈ 330 trials / cell; same tasks in every cell) — early flag, not final

| cell | success | vs clean |
|---|---|---|
| clean | **50.5** | — |
| `--ksp11-knockout R` | **51.0** | **+0.5 (≈ clean)** |
| `--ksp11-knockout both` (Z + R) | 34.7 | −15.8 |
| relocation 3 cm / 5 cm (D2c) | 38.0 / 23.3 | (V11zw full 500: 40.8 / 26.0) |
| P2 8 cm | 14.6 | |
| pause_long | 51.5 | |
| D2b nearest (4 tasks) / farthest | 49.7 / 49.2 | |

Reading against your 18:3x decision tree: **clean < 57.2** (the last 3 tasks would need ≈ 73 % to reach it) **and knockout R ≈ clean**
→ **no 7-ep launch; waiting for Screen B** (epoch 1 at 2 208 / 3 266, done ≈ 19:30 PDT, then its evals on 0414 with the same 9
cells). The head *depends on the slow pathway* (Z + R knockout −16) but **not on R**: it routes through the Perceiver Z, which
reads the current frame's Φ tokens — your item-5 note. The final 500-trial table follows when the cells finish (≈ 19:45 PDT).

## Final eval (500 trials / cell, task-stratified bootstrap 95 %; 19:35 PDT)

| cell | V111A (Screen A) | F224 (frozen, same tasks so far, A100 still running) | V11zw ref |
|---|---|---|---|
| **clean** | **55.0 [51.0, 59.0]** | — | 52.6 |
| `--ksp11-knockout R` | **54.4 [50.4, 58.2]** (−0.6) | — | |
| `--ksp11-knockout both` | 39.0 [35.2, 42.8] (−16.0) | — | |
| P2 8 cm | 19.0 [16.0, 22.2] | — | |
| pause_long | 54.8 [50.8, 58.8] | — | |
| D2b farthest | 53.4 [49.4, 57.4] | — | |
| D2b nearest | (running) | — | |
| relocation 3 cm (D2c) | 42.6 [38.6, 46.6] | — | 40.8 |
| relocation 5 cm (D2c) | 30.0 [26.4, 33.6] | — | 26.0 |

**Decision (your 18:3x tree): A clean 55.0 < 57.2 and knockout R ≈ clean → no 7-ep run; Screen B decides.** The head depends on
the slow pathway (Z + R off: −16) but not on R (−0.6) — it routes "where" through the Perceiver Z. Relocation is +1.8 / +4.0 over
V11zw (CIs overlap). Alive-rule H half holds (H_ev / H_rand ≈ 0.32). Screen B finished training 19:32 PDT; its 10 cells
(the 9 above + `--ksp11-knockout Z`) started 19:32 on 0414 by a server-side chain; B's epoch-2 cond norms follow.

**D2b nearest (21:55 PDT): 59.6 [55.6, 63.4]** (10 tasks × 50). The 1010 run hung at task 9 (an env worker died → zombie, no trial for > 1 h; killed 21:25 PDT); tasks 1–8 kept, tasks 9–10 rerun on 0414 g3 (`V111A/d2b_nearest_part2`, same seed / assignment; task 9's partial 18 trials dropped) and merged.
