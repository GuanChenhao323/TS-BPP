# K11 Screen E — v12 (B: soft selection + gated slots + p_t gate target; D: servo residual) vs the L2 twin (executor, 2026-10-25)

Runbook 83aa169 Phase 1j step 4 / decision rule e886628.

## Setup

Both runs:
- **Data:** `canonical_aug100_35` = aug-100 ∩ Δ ∈ {3, 5} cm ∩ placement ≤ 1 cm, 5 233 aug episodes; w3; aug query / prompt 0.5 / 0.5.
- **Training:** ws4, 2 epochs of the 7-ep schedule, v92c Chain Stage 0 init, code `BPP_cvpr_k12` (83aa169 + the servo knockout choice).

Runs:
- `k12E_v12` = `ksp11_chain_aux_v12`, GPUs 0–3, 1.29 s/it.
- `k12E_l2` = `ksp11_L2_regression`, GPUs 4–7, 0.85 s/it.

Evals: epoch-2 EMA, held-out Chain 10 × 50, seed 2, `r1_post_action`, n-envs 25, `/dev/shm` BPP. Brackets are task-stratified bootstrap 95 % CIs. No hung cells.

## Results (500 trials per cell)

| cell | **v12** | **L2 twin** | v12 − L2 |
|---|---|---|---|
| clean | 50.0 [46.0, 54.0] | 60.6 [56.6, 64.6] | **−10.6** |
| reloc 5 cm ind | 30.8 [27.0, 34.6] | 35.2 [31.4, 39.0] | −4.4 |
| reloc 8 cm ind (untrained distance) | 11.2 [8.6, 13.8] | 15.2 [12.4, 18.0] | −4.0 |
| reloc 10 cm ind (untrained) | 4.2 [2.6, 6.0] | 6.6 [4.8, 8.6] | −2.4 |
| reloc 5 cm rel | 33.6 [29.8, 37.4] | 40.4 [36.4, 44.4] | −6.8 |
| reloc 8 cm rel (untrained) | 19.6 [16.4, 23.0] | 23.8 [20.4, 27.4] | −4.2 |
| reloc 10 cm rel (untrained) | 11.8 [9.2, 14.6] | 15.4 [12.6, 18.4] | −3.6 |
| pause_long | 50.8 [46.8, 54.8] | 61.0 [57.2, 65.0] | **−10.2** |
| knockout R (v12, clean) | 48.6 [44.6, 52.6] | — | −1.4 vs v12 clean |
| knockout servo (v12, clean) | 49.2 [45.4, 53.2] | — | −0.8 vs v12 clean |

**Decision rule** (v12 ≥ L2 + 5 on reloc 8 cm OR 10 cm AND clean ≥ L2 − 2): **not met.**
- At 8 / 10 cm, v12 is 2.4–4.2 *below* L2.
- Clean is −10.6.

Per e886628: no 7-ep v12. v12 is reported as the analysis-section row, and the main line stays L2-aug.

## Training-curve facts (v12, `runs/k12E_v12/ksp11_train_log.rank0.jsonl`)

Values are means over step windows.

| steps | g_active − g_inactive | g_active | servo_W_norm (end of window) |
|---|---|---|---|
| 0–1 000 | 0.003 | 0.33 | 0.013 |
| 2 000–3 000 | 0.012 | 0.45 | 0.021 |
| 5 000–6 531 | 0.027 | 0.47 | 0.018 |
| 6 531–8 000 | 0.024 | 0.46 | 0.018 |
| 8 000–13 061 | 0.030 | 0.46 | 0.015 |

- **Gate g:** it now moves (0.12 → ~0.46, versus a frozen 0.119 in v11). The active / inactive separation is small (≈ 0.02–0.03) and grows little after epoch 1.
- **Servo residual:** W grows to ~0.02 in epoch 1 and then slowly shrinks. servo_shift_rms (window means) 0.002 → 0.0045 → 0.0027 (action units).

## Readings (facts only; analysis is yours)

1. **The clean / pause_long deficit (−10) is not carried by R or the servo:** knocking either out at eval costs only 1.4 / 0.8. Whatever costs v12 its 10 points on clean is in the parts that stay active under both knockouts. Those are Z, the soft-selected slots' effect on training, and the gate loss's effect on shared parameters. These are candidates, not tested; a Z-knockout or a `_zoff` run would separate them.
2. **The servo residual stays small** (shift rms ≤ 0.005) and removing it changes clean by −0.8. It did not become a load-bearing path in 2 ep.
3. **The L2 twin on the 3 / 5 cm data** reaches 15.2 at 8 cm and 6.6 at 10 cm (ind), and 23.8 / 15.4 (rel). For reference, L2-aug w3 at 7 ep on aug-100 (3 / 5 / 8 cm) has 28.6 at 8 cm.

## Status

- 0414 is idle since 09:10 PDT. The Combination 13-ep pair (L2-aug + M0-aug on `canonical_aug_comb_f`, 12 090 episodes) is prepared and waits for your go / ordering. It is the next item of runbook 235e6d1.
- D2 (oracle-m) and D3 (readout noise) are not run yet.
