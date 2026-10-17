# K9 P2c: v9.5 smoke checkpoint — held-out Chain clean (the `prompt_proprio: none` record)

SSH executor, 2026-10-17 04:18 → 05:23 UTC (21:18 → 22:23 PDT), g6. Run `k9_s1v95_chain_smoke` (e7bc722: HSMM fixed
in Stage 1, Stage 1 = L_diff only, online `full` patch space, `prompt_proprio: none`), `epoch_0002_ema.ckpt`
(sha db35e7…). `--seed 2 --n-inits 50`, 500 episodes, `--ksp9-mask-flip vertical --image-root canonical=canonical_256`.

## Headline

**v9.5 = 36.8 % [33.0, 40.8] (184/500), first sub-task 87.2 % — vs P2 (v9.4) 12.0 % / 66.4 % and BPP@2ep 66.0 % /
95.0 %.** Neither case of runbook v9.6 item 2: freezing the HSMM recovers about half of the gap (12 → 37), the rest
remains. Per the method owner's reading (runbook v9.6 §4): both causes are real — the HSMM drift damaged the policy at
training time, and the missing absolute proprio (WHERE) is still open; v9.6 is the test. Early read on three tasks
(150 episodes, posted 22:00 PDT): 36.0 % / 79 % vs P2 12.0 % / 51 % vs BPP 52.7 % / 87 % — the full set agrees.

| | v9.5 (P2c) | P2 (v9.4) | BPP@2ep |
|---|---|---|---|
| success | **36.8 %** [33.0, 40.8] | 12.0 % [9.4, 14.6] | 66.0 % [62.2, 69.6] |
| first sub-task reached | 87.2 % | 66.4 % | 95.0 % |
| β (eval, mean) | 3.81 | 2.37 | — |
| rows called static (eval) | 0.54 | 0.79 | — |
| ρ_t (eval, mean) | 0.24 | 0.10 | — |

Per task, success (first sub-task): v9.5 / P2 / BPP

| task | v9.5 | P2 | BPP |
|---|---|---|---|
| open_the_middle_drawer… | 0.40 (0.72) | 0.08 (0.24) | 0.82 (0.94) |
| open_the_top_drawer… | 0.62 (0.64) | 0.26 (0.34) | 0.60 (0.68) |
| push_the_plate… | 0.06 (1.00) | 0.02 (0.96) | 0.16 (1.00) |
| put_the_bowl_on_the_plate… | 0.08 (0.86) | 0.02 (0.70) | 0.52 (1.00) |
| put_the_bowl_on_top_of_the_cabinet… | 0.38 (0.90) | 0.02 (0.76) | 0.80 (0.94) |
| put_the_cream_cheese_on_the_plate… | 0.32 (0.94) | 0.14 (0.70) | 0.72 (1.00) |
| put_the_cream_cheese_on_top_of_the_cabinet… | 0.46 (0.88) | 0.16 (0.60) | 0.70 (1.00) |
| put_the_wine_bottle_in_front_of_the_stove… | 0.38 (0.90) | 0.00 (0.76) | 0.70 (0.96) |
| put_the_wine_bottle_on_the_rack… | 0.26 (0.88) | 0.08 (0.72) | 0.58 (0.98) |
| turn_on_the_stove… | 0.72 (1.00) | 0.42 (0.86) | 1.00 (1.00) |

Observations: the first sub-task is now close to BPP on most tasks (87 % vs 95 % overall; the drawer tasks lag); the
remaining gap is mostly in the second sub-task (success given stage 1: v9.5 0.42, BPP 0.69). The segmentation at eval
is healthy (static 0.54, ρ_t 0.24, same range as P2b with the Stage 0 HSMM), and β grew to 3.8.

## Training (v9.5 smoke, e7bc722)
2 epochs, 8 708 steps, G-a′ 0.831 (23 partner-diagnostic steps in the first 500); l_seq / l_static / l_inv / l_loc = 0,
w_diff = 1, HSMM parameters constant (σ_s 1.0757, σ_c 4.4931, p_pt 0.2063, p_tp 0.3073 = v92c); step 0.88 s; profile
(median s): t_data 0.38, t_fwd 0.42, t_bwd_prev 0.31, t_cpu_sync 0.058.

## Files
`results/K9_P2c/summary.json`, `p2c_table.json`. Server: `runs/k9_eval_v95_chain_clean50`.
