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
