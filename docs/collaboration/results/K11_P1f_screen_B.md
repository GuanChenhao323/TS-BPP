# K11 Phase 1h — Screen B (V111B: ksp11_chain_aux_v112 = chain_aux + readout_offset on + obs_dropout 0.3, v11_1c)

Executor (Opus), 2026-10-19 20:05 PDT. `runs/k112_screen_B` (0414 g0–7, ws8 × 100, stop after epoch 2, labels + the constant
camera `cam_agentview_chain.npz`), code 2f4991d (`BPP_cvpr_k111e`). First launch died at its epoch-0 state save (runs/
storage cap, 16:40 PDT); relaunched from scratch 17:05 PDT after deleting 76 GB of my reported smoke dirs; trained to
19:32 PDT; the 10 eval cells started 19:32 by a server-side chain (`k7/k11/b_evals.sh`).
Smoke (Phase 1h item 4): obs_dropout_frac 0.26, ksp11_e_from_labels 1.0, ksp11_e_valid_frac 1.0, ksp11_e_cam_err_px 0.047,
corr_valid_frac 0.67, peak 42.6 GB — all as specified.

## Cond-column norms (EMA): B pulls 1.5× more weight onto R than A

| | ‖L2‖ | ‖Z‖ | ‖R‖ | Z / L2 | R / L2 |
|---|---|---|---|---|---|
| A epoch 1 / 2 | 75.5 / 105.5 | 9.19 / 15.21 | 19.66 / 26.95 | 0.122 / 0.144 | 0.260 / 0.255 |
| **B epoch 1 / 2** | 77.4 / 108.1 | 10.51 / 17.94 | 29.71 / **42.10** | 0.136 / 0.166 | 0.384 / **0.389** |

## EARLY FLAG (19:58 PDT, first 3 of 10 tasks, 150 trials / cell, same tasks in A and B): **B does not depend on R either**

| cell | A (same 3 tasks) | **B** |
|---|---|---|
| clean | 48.0 | 45.3 |
| `--ksp11-knockout R` | 46.7 | **45.3 (±0)** |
| `--ksp11-knockout Z` | — | **28.7 (−16.6)** |
| `--ksp11-knockout both` | 26.0 | 27.3 |
| relocation 3 cm / 5 cm | 37.3 / 30.0 | 36.0 / 30.7 |
| pause_long | 48.7 | 44.0 |

Your item-5 case: obs_dropout grew the R columns (×1.5) but the head still takes "where" from the Perceiver **Z** (Z off −17,
R off 0) — the dropout zeroes BPP's agentview token, and Z (which reads the current frame's Φ tokens) is the other route to
the same information. On these 3 tasks B is not above A anywhere. Full 500-trial table ≈ 20:45 PDT; I'll update this file and
K11_RESULTS_TABLE.md. Under your tree this is "wait / do not launch 7 ep" for A and, so far, for B.

## Final eval (500 trials / cell, 20:40 PDT; D2b nearest still running)

| cell | A (V111A) | **B (V111B)** | B − A |
|---|---|---|---|
| clean | 55.0 [51.0, 59.0] | **49.4 [45.4, 53.4]** | −5.6 |
| `--ksp11-knockout R` | 54.4 (−0.6 vs clean) | **46.8 [43.0, 50.6] (−2.6)** | |
| `--ksp11-knockout Z` | — | **34.4 [30.8, 38.2] (−15.0)** | |
| `--ksp11-knockout both` | 39.0 (−16.0) | 32.4 [28.8, 36.2] (−17.0) | |
| P2 8 cm | 19.0 | 18.0 [15.0, 21.0] | −1.0 |
| pause_long | 54.8 | 48.0 [44.0, 51.8] | −6.8 |
| D2b farthest | 53.4 | 48.6 [44.6, 52.6] | −4.8 |
| D2b nearest | (running) | (running, 333 / 500) | |
| relocation 3 cm (D2c) | 42.6 | 37.0 [33.2, 40.8] | −5.6 |
| relocation 5 cm (D2c) | 30.0 | 25.8 [22.2, 29.2] | −4.2 |

**Reading.** (1) B is below A in every cell (clean −5.6), and below the alive line (57.2) and BPP 2 ep (57.6). (2) The head
still takes "where" from Z: knockout Z −15.0 vs knockout R −2.6 (CI of R-off overlaps clean) — obs_dropout 0.3 grew the R
columns ×1.5 but did not make the head *depend* on R; and zeroing 30 % of the agentview token costs ≈ 5 points overall.
(3) Relocation, the test the explicit path is for, is not better than V11zw (40.8 / 26.0) in either A or B.
→ Under your tree: **no 7-ep run from A or B.** The next design step is yours (e.g. remove the current frame's Φ tokens from
the Perceiver's reach so Z cannot carry "where", or make R the only route by construction).

**D2b nearest (21:45 PDT): 51.2 [47.4, 55.0]** — B is complete; still below A in every cell (A 59.6).
