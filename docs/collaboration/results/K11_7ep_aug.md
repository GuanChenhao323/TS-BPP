# K11 — Chain 7 ep, relocation-augmented training: final results (executor, 2026-10-22 04:10 PDT)

Runbook items: 8efa942, bc810d4, e6f0f07, f74b49a, d7fe631, 235e6d1, 00191a6. This is the finals report of the 7-ep aug batch.

## Setup

- **Training data.** The originals plus the 100-task relocation-aug set: 11 375 episodes made by `gen_aug_demos.py`, segmented
  at key states, with the object (or object + landmark) shifted 3 / 5 / 8 cm and a closed-loop replay.
- **Sampling.** Aug task weight ×3 (w3: about 59 % of batches come from aug tasks) or ×1 (w1). Aug query / prompt frac 0.5 / 0.5.
- **Schedule.** 7 ep, ws4 × 100.
- **Models.**

  | model | run | launcher / config | init |
  |---|---|---|---|
  | L2-aug | `k11G_l2_aug7` | `train_ksp11` `ksp11_L2_regression` | v92c Chain Stage 0 |
  | BPP-aug | `k11G_bpp_aug7` | `train_ksp9` `bpp_r1_256` | scratch |
  | M0-aug | `k11G_m0_aug7` | `train_ksp9` `m0_tempo` | scratch |
  | L2-aug w1 | `k11G_l2_aug7_w1` | as L2-aug, weight 1 | v92c Chain Stage 0 |

  All runs use code `BPP_cvpr_k111E` (8efa942 + aug plumbing v3) and are evaluated at the epoch-7 EMA.
- **Evals.**
  - Held-out Chain: 10 tasks × 50 inits, seed 2, `r1_post_action`.
  - `--n-envs 25`, `/dev/shm` BPP, privileged world view, unless the row says plate view.
  - Brackets are task-stratified bootstrap 95 % CIs over 500 trials.
  - Evals are not deterministic run to run, so compare at the cell level.
- **Hung cells.** Six cells (L2-aug reloc 8 cm and D2b farthest; M0-aug clean, reloc 8 cm and D2b farthest) hung: an env worker
  sat in NFS D state in `openat`. They were killed by PID and their missing tasks rerun with the same args (`rerun_tasks.sh`).
  The result is a per-task union; finished tasks were kept and never re-drawn.

## 1. Main table (privileged view, 500 trials per cell)

No-aug 7-ep references are from `K11_RESULTS_TABLE` §1 (K10_P1d). "—" = not run.

| cell | **L2-aug w3** | BPP-aug w3 | M0-aug w3 | L2-aug w1 | L2 (no aug) | BPP (no aug) | M0 (no aug) |
|---|---|---|---|---|---|---|---|
| clean | **85.4** [83.0, 87.6] | 78.4 [75.4, 81.4] | 76.4 [73.4, 79.4] | 80.4 [77.2, 83.6] | 81.6 | 81.8 | 79.4 |
| reloc 3 cm ind | **73.2** [69.8, 76.6] | 65.6 | 65.6 | 68.2 | 63.6 | 69.0 | 63.4 |
| reloc 3 cm rel | **79.4** [76.6, 82.2] | 67.4 | 66.0 | 72.8 | — | — | — |
| reloc 5 cm ind | **53.4** [49.6, 57.2] | **53.4** [49.8, 57.0] | 50.4 | 49.4 | 36.4 | 44.0 | 41.6 |
| reloc 5 cm rel | **62.0** [58.6, 65.4] | 58.2 | 61.4 | 58.8 | — | — | — |
| reloc 8 cm ind | **28.6** [24.8, 32.4] | 22.8 | 20.4 | 20.6 | 9.0 | 11.2 | 11.2 |
| P2 8 cm | **39.6** [35.8, 43.2] | 31.8 | 30.6 | 33.4 | 22.2 | — | — |
| pause_long | **84.2** | 67.0 | 79.8 | 81.8 | — | — | — |
| speed_0.5 | **84.8** [82.2, 87.4] | 77.4 | 77.8 | — | — | — | — |
| mixed | **83.6** [81.0, 86.2] | 74.0 | (running) | — | — | — | — |
| retry | **87.6** [85.0, 90.2] | 78.2 | 76.6 | — | — | — | — |
| D2b farthest | **84.8** | 78.2 | 78.6 | 80.8 | 81.6 | 82.2 | 77.2 |
| D2b nearest | **83.8** | 78.6 | 76.6 | 80.8 | 79.8 | 83.2 | 79.8 |

**Plate view (non-privileged, the PI's main protocol — the paper's primary rows for the main model, Fable 00191a6):**

| cell | L2-aug w3 plate | L2-aug w3 privileged | L2 (no aug) plate |
|---|---|---|---|
| clean | 84.6 [81.8, 87.4] | 85.4 | 79.0 |
| P2 8 cm | 35.6 [32.0, 39.2] | 39.6 | 21.8 |
| reloc 5 cm | 53.0 [49.2, 56.8] | 53.4 | — |

## 2. Reading

1. **Architecture × data.** Same mix, same steps:
   - The world-coordinate prompt encoding gains from the aug set on every cell: clean +3.8, 3 cm +9.6, 5 cm +17.0, 8 cm +19.6,
     P2 +17.4.
   - BPP's absolute slots lose on clean (−3.4), 3 cm and D2b (−4.0 / −4.6), and gain only at 5 / 8 cm.
2. **M0-aug (the decisive row) behaves like BPP-aug, not like L2-aug.**
   - Against M0 without aug: clean −3.0, 5 cm +8.8, 8 cm +9.2.
   - Tempo augmentation does not let BPP use the relocation data. L2-aug leads M0-aug on every cell: clean +9.0, 3 cm rel +13.4,
     8 cm +8.2, P2 +9.0, retry +11.0.
3. **Tempo robustness on the aug mix.** L2-aug keeps clean-level success under pause_long / speed_0.5 / mixed / retry
   (83.6–87.6). BPP-aug drops to 67.0–78.2, with pause_long −11.4 vs its clean. M0-aug (tempo-augmented) holds pause_long
   (79.8) but not the clean level.
4. **Aug weight.** L2-aug w1 is 3–8 below w3 on every cell, and its clean (80.4) is not above L2 without aug (81.6). The
   relocation data must be a large share of the batches (w3) to pay off.
5. **Plate view.** It costs L2-aug ≤ 1 on clean / reloc 5 cm and 4 on P2. Non-privileged L2-aug is +5.6 clean and +13.8 P2 over
   non-privileged L2 without aug.
6. **Relational vs independent.** For the world encoding, the relational cells (target + landmark move together) are 6–9
   above the independent ones at 3 / 5 cm (79.4 vs 73.2; 62.0 vs 53.4). BPP-aug gains only +1.8 / +4.8 there and M0-aug
   +0.4 / +11.0.

## 3. Relocation by displacement direction

The direction is taken w.r.t. the robot base (−0.66, 0), with the generator rule: cos(displacement, base → object ray) > 0.71
= away, < −0.71 = toward, else sideways. It uses the first relocated object. Cells show success % / n.

| model | cell | sideways | toward | away | all |
|---|---|---|---|---|---|
| L2-aug w3 | reloc_0.03 | 71.5 / 263 | 78.6 / 117 | 71.7 / 120 | 73.2 / 500 |
| L2-aug w3 | reloc_0.05 | 53.3 / 289 | 57.4 / 108 | 49.5 / 103 | 53.4 / 500 |
| L2-aug w3 | reloc_0.08 | 27.7 / 300 | 38.0 / 92 | 23.1 / 108 | 28.6 / 500 |
| L2-aug w3 | reloc_0.03_rel | 75.3 / 263 | 86.8 / 121 | 81.0 / 116 | 79.4 / 500 |
| L2-aug w3 | reloc_0.05_rel | 61.9 / 291 | 64.3 / 112 | 59.8 / 97 | 62.0 / 500 |
| BPP-aug w3 | reloc_0.03 | 63.9 / 263 | 65.0 / 117 | 70.0 / 120 | 65.6 / 500 |
| BPP-aug w3 | reloc_0.05 | 52.2 / 289 | 59.3 / 108 | 50.5 / 103 | 53.4 / 500 |
| BPP-aug w3 | reloc_0.08 | 21.7 / 300 | 27.2 / 92 | 22.2 / 108 | 22.8 / 500 |
| BPP-aug w3 | reloc_0.03_rel | 63.1 / 263 | 70.2 / 121 | 74.1 / 116 | 67.4 / 500 |
| BPP-aug w3 | reloc_0.05_rel | 57.4 / 291 | 63.4 / 112 | 54.6 / 97 | 58.2 / 500 |
| M0-aug w3 | reloc_0.03 | 62.0 / 263 | 70.9 / 117 | 68.3 / 120 | 65.6 / 500 |
| M0-aug w3 | reloc_0.05 | 48.1 / 289 | 62.0 / 108 | 44.7 / 103 | 50.4 / 500 |
| M0-aug w3 | reloc_0.08 | 19.7 / 300 | 27.2 / 92 | 16.7 / 108 | 20.4 / 500 |
| M0-aug w3 | reloc_0.03_rel | 61.6 / 263 | 71.9 / 121 | 69.8 / 116 | 66.0 / 500 |
| M0-aug w3 | reloc_0.05_rel | 57.0 / 291 | 68.8 / 112 | 66.0 / 97 | 61.4 / 500 |
| L2-aug w1 | reloc_0.03 | 65.0 / 263 | 70.9 / 117 | 72.5 / 120 | 68.2 / 500 |
| L2-aug w1 | reloc_0.05 | 48.1 / 289 | 56.5 / 108 | 45.6 / 103 | 49.4 / 500 |
| L2-aug w1 | reloc_0.08 | 22.0 / 300 | 25.0 / 92 | 13.0 / 108 | 20.6 / 500 |
| L2-aug w1 | reloc_0.03_rel | 68.4 / 263 | 76.9 / 121 | 78.4 / 116 | 72.8 / 500 |
| L2-aug w1 | reloc_0.05_rel | 55.0 / 291 | 62.5 / 112 | 66.0 / 97 | 58.8 / 500 |

**Reading:**
- Toward-the-robot displacements are the easiest for every model.
- Away-from-the-robot and sideways displacements carry the loss. At 8 cm away: L2-aug 23.1, BPP-aug 22.2, M0-aug 16.7,
  L2-aug w1 13.0. At 8 cm sideways: L2-aug 27.7, BPP-aug 21.7, M0-aug 19.7.
- L2-aug's lead over BPP-aug at 8 cm comes from sideways (+6.0) and toward (+10.8); away is level.
- The aug generator's reach check (`--reach-tol 0.01`) rejects directions that push the end-effector beyond the source's own
  reach. Away-from-the-robot displacements are therefore under-represented in the aug data (aug directions: sideways 7 738 /
  toward 2 408 / away 1 229 of 11 375), which is the likely reason that slice stays low.

## 4. Per task

**clean**

| task | L2-aug w3 | BPP-aug w3 | M0-aug w3 | L2-aug w1 |
|---|---|---|---|---|
| open_the_middle_drawer_of_the_cabinet_and_then_put_the_cream_cheese_on | 96 | 74 | 86 | 82 |
| open_the_top_drawer_and_then_put_the_wine_bottle_on_top_of_the_cabinet | 82 | 86 | 88 | 96 |
| push_the_plate_to_the_front_of_the_stove_and_then_put_the_bowl_on_the_ | 48 | 34 | 16 | 40 |
| put_the_bowl_on_the_plate_and_then_put_the_cream_cheese_in_the_bowl | 86 | 64 | 68 | 62 |
| put_the_bowl_on_top_of_the_cabinet_and_then_put_the_cream_cheese_on_th | 100 | 92 | 86 | 94 |
| put_the_cream_cheese_on_the_plate_and_then_put_the_bowl_on_the_cream_c | 94 | 74 | 76 | 86 |
| put_the_cream_cheese_on_top_of_the_cabinet_and_then_put_the_wine_bottl | 84 | 88 | 88 | 86 |
| put_the_wine_bottle_in_front_of_the_stove_and_then_put_the_bowl_on_the | 98 | 96 | 90 | 84 |
| put_the_wine_bottle_on_the_rack_and_then_put_the_bowl_on_top_of_the_ca | 66 | 76 | 66 | 74 |
| turn_on_the_stove_and_then_put_the_bowl_on_the_stove | 100 | 100 | 100 | 100 |

**reloc_0.05**

| task | L2-aug w3 | BPP-aug w3 | M0-aug w3 | L2-aug w1 |
|---|---|---|---|---|
| open_the_middle_drawer_of_the_cabinet_and_then_put_the_cream_cheese_on | 46 | 36 | 46 | 50 |
| open_the_top_drawer_and_then_put_the_wine_bottle_on_top_of_the_cabinet | 64 | 54 | 64 | 66 |
| push_the_plate_to_the_front_of_the_stove_and_then_put_the_bowl_on_the_ | 26 | 20 | 10 | 16 |
| put_the_bowl_on_the_plate_and_then_put_the_cream_cheese_in_the_bowl | 32 | 30 | 38 | 36 |
| put_the_bowl_on_top_of_the_cabinet_and_then_put_the_cream_cheese_on_th | 54 | 62 | 40 | 58 |
| put_the_cream_cheese_on_the_plate_and_then_put_the_bowl_on_the_cream_c | 46 | 46 | 38 | 38 |
| put_the_cream_cheese_on_top_of_the_cabinet_and_then_put_the_wine_bottl | 56 | 66 | 52 | 46 |
| put_the_wine_bottle_in_front_of_the_stove_and_then_put_the_bowl_on_the | 72 | 86 | 76 | 62 |
| put_the_wine_bottle_on_the_rack_and_then_put_the_bowl_on_top_of_the_ca | 42 | 38 | 48 | 32 |
| turn_on_the_stove_and_then_put_the_bowl_on_the_stove | 96 | 96 | 92 | 90 |

**reloc_0.08**

| task | L2-aug w3 | BPP-aug w3 | M0-aug w3 | L2-aug w1 |
|---|---|---|---|---|
| open_the_middle_drawer_of_the_cabinet_and_then_put_the_cream_cheese_on | 22 | 16 | 16 | 20 |
| open_the_top_drawer_and_then_put_the_wine_bottle_on_top_of_the_cabinet | 56 | 34 | 30 | 48 |
| push_the_plate_to_the_front_of_the_stove_and_then_put_the_bowl_on_the_ | 10 | 2 | 2 | 2 |
| put_the_bowl_on_the_plate_and_then_put_the_cream_cheese_in_the_bowl | 6 | 2 | 8 | 12 |
| put_the_bowl_on_top_of_the_cabinet_and_then_put_the_cream_cheese_on_th | 24 | 18 | 20 | 20 |
| put_the_cream_cheese_on_the_plate_and_then_put_the_bowl_on_the_cream_c | 22 | 16 | 18 | 10 |
| put_the_cream_cheese_on_top_of_the_cabinet_and_then_put_the_wine_bottl | 12 | 20 | 14 | 14 |
| put_the_wine_bottle_in_front_of_the_stove_and_then_put_the_bowl_on_the | 42 | 34 | 28 | 18 |
| put_the_wine_bottle_on_the_rack_and_then_put_the_bowl_on_top_of_the_ca | 20 | 18 | 10 | 8 |
| turn_on_the_stove_and_then_put_the_bowl_on_the_stove | 72 | 68 | 58 | 54 |

L2-aug w3 is at or above BPP-aug w3 on 7 of 10 tasks clean. The large gains are on the middle-drawer (+22), push (+14) and
stacking tasks (bowl → cream cheese in bowl +22; cream cheese → bowl on cream cheese +20). It is lower on the top-drawer (−4),
cream-cheese-on-cabinet (−4) and wine-rack (−10) tasks.

## 5. Not done / open

- **M0-aug `mixed`** is still running (350 / 500 at 03:00 PDT). It will be added to `K11_RESULTS_TABLE` when it lands.
- **The three paired-render pairs** (L2-aug vs BPP-aug vs M0-aug at 5 / 8 cm) for the failure-analysis figure are not made yet.
  `k7/k11/tools/render_trial.py` renders any trial exactly from its json / npz.
- The P2 recovery curve (RSR / time to recovery) is not computed. The P2 trials (with per-step logs) are in
  `audit/k11G/<run>/P2`; `tools/ksp/eval_analyze.py recovery` computes it.

## 6. Where everything is (0414, `/data/guanchenhao/ts_bpp`)

- **Checkpoints.** `runs/k11G_{l2_aug7, bpp_aug7, m0_aug7, l2_aug7_w1}/checkpoints/epoch_000{1..7}_ema.ckpt`. Keep every
  epoch-7 EMA (Fable d7fe631).
- **Trials.** `audit/k11G/<run>/<cell>/trials/<task>/init_NNN.{json,npz}`; plate view in `audit/k11G/k11G_l2_aug7_plate/`.
- **Per-cell numbers.** `results/data/K11_7ep_aug_cells.json` (this repo) and `results/data/K11_7ep_aug_split.json`
  (direction / per task).
- **Scripts** (`k7/k11/`):
  - `d_evals7.sh` — eval chain;
  - `eval_suite_shm.sh` (in `k7/`) — one cell;
  - `matrix_tempo.sh` — tempo cells;
  - `rerun_tasks.sh` — hung-cell rerun;
  - `k11_finals_split.py` — this report's §3 / §4;
  - `/tmp/d_summary.py` — bootstrap CIs; a copy is in `k7/k11/` when the handover is written.
