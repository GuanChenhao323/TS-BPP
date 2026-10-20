# K11 Phase 1f — Screen C (V111C = `ksp11_chain_aux_v113`: v112 + `z_source: off`)

Executor report, 2026-10-20 05:30 PDT. Code `fba7488` (worktree k111g), run `runs/k113_screen_C`. The run setup is the
same as Screen B:
- 2 epochs (`--stop-after-epoch 2`), ws8 on 0414.
- Init = `k9_s0v92c_chain`.
- `--labels-root chain_train`, `--corr-camera cam_agentview_chain.npz`.
- DINOv3 224, footprint rule v11_1c.

Pre-launch checks (TRIGGER items 1–2):
- `pytest test_ksp11_server.py`: 107 passed.
- DDP check (ws2, 30 steps, normal launcher): **no "parameters that were not used in producing loss"**; 1.06 s/it.
  - The log has a few `multiprocessing` tracebacks; they are the known `.nfs` temp-dir cleanup noise.

Training: 06:27 → 09:51 UTC, 2 × 3 266 steps, mean 1.40 s/it, no error. The epoch-2 EMA was evaluated.

## Held-out Chain (10 tasks × 50 inits, seed 2, r1_post_action)

Task-stratified bootstrap 95 % CI.

| cell | **C (v11.3, Z off)** | A (v11.1c) | B (v11.2) |
|---|---|---|---|
| clean | **50.0** [46.0, 53.8] | 55.0 [51.6, 58.4] | 49.4 [45.4, 53.4] |
| knockout R | **45.2** [40.6, 49.6] | 54.4 | 46.8 |
| knockout Z | — (Z off) | — | 34.4 |
| knockout both | **45.0** [41.2, 48.8] | 39.0 | 32.4 |
| P2 8 cm | 15.6 [12.4, 19.0] | 19.0 | 18.0 |
| pause_long | 46.6 [42.0, 51.0] | 54.8 | 48.0 |
| D2b farthest | 48.0 [43.8, 52.2] | 53.4 | 48.6 |
| D2b nearest | 47.0 [43.8, 50.2] | 59.6 | 51.2 |
| reloc 3 cm | 37.2 [32.8, 41.6] | 42.6 | 37.0 |
| reloc 5 cm | **22.8** [19.8, 25.8] | 30.0 | 25.8 |

References at 2 ep, ws6: BPP 57.6, M0 60.0, L2 61.2 clean.

Training-side diagnostics (last 65 log entries, rank 0):

| run | H_event / H_random | l_corr |
|---|---|---|
| C | 0.108 / 0.344 = **0.31** | 0.49 |
| A | 0.33 | 0.45 |
| B | 0.31 | 0.49 |

Online per-kind stats (eval, mean over trials):
- κ: grasp 0.050, release 0.039, transit 0.04, random 0.017.
- H: grasp 0.14 → 0.17 under reloc 5 cm.
- Attention mass per kind is identical in clean and knockout R (as in A and B).

## Reading

1. **Alive rule fails: clean 50.0 < 57.2** (H_event 0.31 ≤ 0.7 passes).
   - C is 5 points under A and level with B.
   - Removing Z did not recover what B lost against A; the clean drop of B is not Z's doing.
2. **R is used now, but it does not help.**
   - Knockout R costs C 4.8 points (A −0.6, B −2.6).
   - C has the lowest reloc 5 cm of the three (22.8 vs A 30.0).
   - Knockout both (45.0) ≈ knockout R: with Z off, the rest of the slow path carries little.
3. Every perturbation cell is at or below A.

**So v11.3 is not a better base than v11.1c (A) for Screen D.** Fable to decide v11.3 vs v11.4 for "ours".

## Paired renders (same cell / task / init, A vs C disagree)

- Exact re-renders of the eval trials (new tool `render_trial.py`):
  1. Native seed 7 → reset → init state.
  2. The logged relocation teleports.
  3. Open-loop replay of the logged actions.
- Replayed EEF vs logged EEF: max deviation 0.0 for the Screen C trials run on 0414, ≤ 4 mm for Screen A trials (run on
  1010).
- Agentview 256 px, every 40 steps.

**reloc 5 cm, turn on the stove → bowl on the stove, init 24.**
- A succeeds (266 steps).
- **C turns the stove on, misses the relocated bowl, then picks the wine bottle and puts it on the stove (wrong
  object).**

![](K11_P1f_screen_C/A_reloc_0.05_turn_on_stove-then-bowl_on_stove_init024__succ.png)
![](K11_P1f_screen_C/C_reloc_0.05_turn_on_stove-then-bowl_on_stove_init024__fail.png)

**reloc 5 cm, bowl on top of the cabinet → cream cheese on the plate, init 48.**
- **A puts the wine bottle on the cabinet (wrong object)**; C succeeds.

![](K11_P1f_screen_C/A_reloc_0.05_bowl_on_top_of_cabinet-then-cream_ch_init048__fail.png)
![](K11_P1f_screen_C/C_reloc_0.05_bowl_on_top_of_cabinet-then-cream_ch_init048__succ.png)

**C, knockout R vs clean, cream cheese on the cabinet → wine bottle in the bowl, init 36.**
- Clean succeeds.
- With R knocked out, the first subtask still succeeds, but the second one tips the wine bottle over and never places it.

![](K11_P1f_screen_C/C_clean_cream_cheese_on_top_of_cabinet-then-put___init036__succ.png)
![](K11_P1f_screen_C/C_knockout_R_cream_cheese_on_top_of_cabinet-then-put___init036__fail.png)

Other pairs, in `K11_P1f_screen_C/`:
- reloc 5 cm:
  - wine bottle in front of the stove → bowl on the stove, init 6: A ok, C fail.
  - bowl on the plate → cream cheese in the bowl, init 14: C ok, A fail.
- clean:
  - wine bottle on the rack → bowl on the cabinet, init 49: A ok, C fail.
  - middle drawer → cream cheese on the stove, init 11: C ok, A fail.

## Operational notes

- **Packing:** all cells ran on GPUs 0–1, as the user asked.
- **Hangs:** reloc 3 cm and D2b farthest hung at 10:57–10:59 UTC.
  - In each cell one env worker sat in D state (NAS I/O) for > 45 min, the same failure as Screen A on 1010.
  - Both were killed 11:47. The missing tasks were rerun with identical args on GPUs 4–7: reloc 3 cm tasks 9–10, D2b
    farthest tasks 8–10.
  - Merge = per task (`V111C/<cell>_t*`).
- **D2b nearest split:** this cell is slower than the others, so tasks 7–8 and 9–10 ran in parallel on GPUs 2 / 3.
  - The original process was stopped when it reached task 7.
- Every cell has 10 full tasks × 50 inits.
- Merged summary: `audit/k111_P1f/V111C_summary.json`. It recomputes A and B with the same script and matches their
  reports.
- v113p was not run (runbook: only if 0414 is idle later).

**Speed-up proposed for the next screens:** evals are env/CPU-bound (10 envs per cell; 0414 load ~35 / 112 cores).
- `--n-envs 25`, or `--task-filter` shards.
- Before switching, I will check that trial results do not depend on `--n-envs`.
