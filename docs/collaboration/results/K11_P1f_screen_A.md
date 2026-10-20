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
