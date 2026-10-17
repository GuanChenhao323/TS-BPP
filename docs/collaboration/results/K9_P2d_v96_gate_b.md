# K9 P2d: v9.6 smoke (absolute proprio in the prompt content) → G-b — middle case; oracle p_t does not help

SSH executor, 2026-10-17 (UTC; PDT = UTC − 7). Run `k9_s1v96_chain_smoke` (82d3af6: v9.5 + `prompt_proprio: absolute`;
HSMM fixed, Stage 1 = L_diff only, online `full` patch space, init v92c Chain Stage 0, ws6 on 0414 g0–5,
04:18 → 06:37 UTC). Resolved config checked (12 keys incl. `prompt_proprio: absolute`). G-a′ 0.831 (passed).
Evals: held-out Chain, `--seed 2 --n-inits 50`, 500 episodes each, `--ksp9-mask-flip vertical --image-root …=canonical_256`.

## Headline

**v9.6 = 50.0 % [46.0, 54.0] (first sub-task 91.2 %) — runbook v9.6 §4 "middle" case:** +13.2 points over v9.5
(36.8 %), below the G-b 64 % line (BPP@2ep 66 % − 2) and below the balanced line (M0_tempo@2ep 60.0 % − 2 = 58.0 %).
**The oracle p_t point (§4c.1) is 49.6 % — no gain over the geometric localiser (50.0 %): localisation is not the
bottleneck.** Per §4c the main run is NOT started; post-G-b items 1–2 run as the diagnosis (PE-only: evals running;
abs-PE + bias: smoke training). The first sub-task is now at BPP's level (91.2 % vs 92.6 % for BPP@256 ep2); the gap is
in the second sub-task.

## G-b (`k9_gate_b.py`, `audit/k9_gb_v96/`)

| criterion | value | threshold | pass |
|---|---|---|---|
| clean success | **50.0 %** | ≥ BPP@2ep − 2 = 64.0 % | **no** |
| β (end of epoch 2) | 2.41 | > 0.1 | yes |
| attention mass on inserted chunks (pause_long) | **0.157** | < 0.10 | **no** |
| overshoot (G-a on the smoke ckpt, continuous dp) | 0.060 | < 0.20 | yes |
| inference step time ratio (median, same A100) | **1.29** (0.214 s vs 0.166 s) | ≤ 1.25 | **no** (see note) |

Note: both inference-timed evals ran on 0414 g6 while the proj-64 G-a was also running on g6 (shared GPU) — the ratio is
noisy; a clean re-measurement on an otherwise idle GPU is cheap if the number matters. Training step-time ratio not
computed (the BPP 2-epoch reference ran on 2 GPUs; report only).

## Success, held-out Chain clean (500 episodes each)

| model | epoch 2 | first sub-task (ep 2) | epoch 7 |
|---|---|---|---|
| **v9.6 smoke** | **50.0 %** [46.0, 54.0] | 91.2 % | — |
| v9.6 smoke, **oracle p_t** (`--ksp9-pt-source oracle`, sim object state) | 49.6 % [45.8, 53.6] | 91.0 % | — |
| v9.6 smoke, pause_long | 52.2 % [48.2, 56.0] | 90.6 % | — |
| v9.5 smoke (P2c, `prompt_proprio: none`) | 36.8 % | 87.2 % | — |
| BPP R1@256 (`k9_bppr1_256_chain`, 7-ep schedule, ws6) | 57.6 % [53.6, 61.6] | 92.6 % | **81.8 %** |
| M0_tempo (`k9_m0tempo_chain`, BPP path + `p_aug 0.5`, ws6) | 60.0 % [56.0, 63.8] | 91.4 % | **79.4 %** |
| BPP@2ep reference (`k9_bpp2ep_chain`, ws2, G-b line) | 66.0 % | 95.0 % | — |

The epoch-2 numbers of BPP R1@256 and M0_tempo are the `epoch_0002_ema.ckpt` of the official 7-epoch runs (same
schedule, selection, world size as the smoke) — the balanced 2-epoch reference of §4c.2 without retraining (please
confirm the equivalence). Two side findings: (i) the augmentation does not slow BPP early (M0_tempo 60.0 vs BPP 57.6 at
epoch 2; both gain ≈ 19–24 points to epoch 7); (ii) the 2-GPU BPP@2ep reference (66.0 %) sits ≈ 8 points above the same
model at epoch 2 of the official schedule (57.6 %) — the G-b line was stricter than intended.

Per task, success at epoch 2 (v9.6 / oracle / pause_long / v9.5 / BPP@256 ep2 / M0 ep2 / BPP@256 ep7):

| task | v9.6 | oracle | pause | v9.5 | BPP ep2 | M0 ep2 | BPP ep7 |
|---|---|---|---|---|---|---|---|
| open_the_middle_drawer… | 0.50 | 0.56 | 0.52 | 0.40 | 0.44 | 0.68 | 0.82 |
| open_the_top_drawer… | 0.58 | 0.60 | 0.66 | 0.62 | 0.62 | 0.64 | 0.96 |
| push_the_plate… | 0.18 | 0.16 | 0.16 | 0.06 | 0.18 | 0.18 | 0.30 |
| put_the_bowl_on_the_plate… | 0.24 | 0.18 | 0.24 | 0.08 | 0.46 | 0.50 | 0.76 |
| put_the_bowl_on_top_of_the_cabinet… | 0.64 | 0.60 | 0.70 | 0.38 | 0.82 | 0.66 | 0.94 |
| put_the_cream_cheese_on_the_plate… | 0.52 | 0.52 | 0.56 | 0.32 | 0.72 | 0.68 | 0.94 |
| put_the_cream_cheese_on_top_of_the_cabinet… | 0.58 | 0.58 | 0.58 | 0.46 | 0.64 | 0.66 | 0.90 |
| put_the_wine_bottle_in_front_of_the_stove… | 0.64 | 0.58 | 0.56 | 0.38 | 0.62 | 0.78 | 0.94 |
| put_the_wine_bottle_on_the_rack… | 0.22 | 0.24 | 0.30 | 0.26 | 0.38 | 0.32 | 0.62 |
| turn_on_the_stove… | 0.90 | 0.94 | 0.94 | 0.72 | 0.88 | 0.90 | 1.00 |

Eval trace (v9.6): β 2.17 (mean over episodes), rows static 0.53. pause_long does not hurt v9.6 (52.2 vs 50.0 clean).

## Diagnosis in progress (§4c → post-G-b items 1–2)
* PE-only (`ksp9_chain_smoke_v96_peonly`, β = 0 the whole run): trained (2 epochs, 07:06 → 09:29 UTC); clean /
  pause_long / speed_0.5 evals running on 1010 g6 / g7.
* abs-PE + bias (`ksp9_chain_smoke_v96_abspe`): training on 0414 g0–5 since 10:12 UTC (after fix d980b95); evals follow.

## Engineering in this step
* **Storage budget**: the v9.6 smoke died while saving the epoch-2 training state (runs dir 384 GB of the 400 GB
  budget, 16 GB reserve). The BPP-native `latest.ckpt` written just before holds the epoch-2 EMA weights (global_step
  8707) and is the evaluated checkpoint. Obsolete runs (v9.0 / v92 / v92b Stage 0) and the resume states of finished
  runs were deleted: 384 → 290 GB.
* `580cdfa`: every ksp9 eval since 35b3b2f failed at engine construction (`NameError: _oracle_override` — a class body
  cannot read an enclosing-function name it also assigns); fixed, checked with a real 2-episode eval; all affected evals
  re-run.
* `d980b95`: abs-PE warm start dropped the unused task-PE projection (`obs_encoder.ksp9_pe.proj.*`) instead of failing
  the strict key check; recorded as `dropped_task_pe` in `warm_start.json`.
* A duplicate G-a run was skipped: the G-a on `latest.ckpt` that finished at 08:48 UTC (code faf6ace; G-a does not use
  the eval engine) is the one in G-b.

## Files
`results/K9_P2d/`: `gate_b.json`, `ga_chain.json`, `v96_tables.json`, eval summaries. Server: `runs/k9_eval_v96_*`,
`runs/k9_eval_{bppr1_256,m0tempo}_ep{2,7}_chain_clean50`, `audit/k9_gb_v96*`.
