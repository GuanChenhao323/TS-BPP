# 7-ep aug baselines — mid-eval note (BPP-aug), 2026-10-21 09:05 PDT

Executor, early-trend report (eval about half way). Final numbers in K11_7ep_aug (later today).

**Status:**
- **k11G_bpp_aug7**: trained 06:27 → 15:30 UTC (7 ep, ws4, 100-task aug mix, aug_task_weight 3); evals of the epoch-7 EMA
  running (`/dev/shm` BPP, n-envs 25).
- **k11G_l2_aug7**: epoch 6 of 7, ≈ 12:00 PDT.
- **k11G_m0_aug7**: queued to launch automatically after L2-aug (≈ 12:00 PDT) with the same aug settings.

**BPP-aug 7 ep vs BPP R1@256 7 ep without aug, same held-out tasks** (first 4–5 of 10, 50 inits each):

| cell | BPP-aug | BPP (no aug) | Δ |
|---|---|---|---|
| clean | 70.0 | 80.0 | **−10.0** |
| reloc 3 cm | 56.8 | 64.8 | −8.0 |
| reloc 5 cm | 40.4 | 38.0 | +2.4 |
| reloc 8 cm (4 tasks) | 13.5 | 8.0 | +5.5 |

- Clean and 3 cm drop by 8–10 points; 5 / 8 cm gain 2–5.
- This differs from Screen D at 2 ep, where L2-aug clean was +2.8 over L2.
- A possible cause (not tested): with weight 3 over 100 / 311 tasks, about 59 % of batches come from aug tasks (Screen D:
  41 %). The originals are diluted further, over 3.5× more steps.
- **Decision needed before ≈ 12:00 PDT:** M0_tempo-aug will launch with the same weight. If the PI / Fable want a milder
  weight (e.g. 1) or a different mix for M0, say so before then; the launch is a single queued script and can be held.

## Update 09:50 PDT — the full 10-task wave-1 cells reverse the midpoint reading

BPP-aug (w3) 7 ep, epoch-7 EMA, all 10 held-out tasks × 50 (task-stratified bootstrap 95 % CI), vs BPP R1@256 7 ep without aug
(K10_P1d / d2c):

| cell | BPP-aug w3 | BPP (no aug) | Δ |
|---|---|---|---|
| clean | 78.4 [75.2, 81.6] | 81.8 | −3.4 |
| reloc 3 cm | 65.6 [61.8, 69.4] | 69.0 | −3.4 |
| **reloc 5 cm** | **53.4** [49.6, 57.2] | 44.0 | **+9.4** |
| reloc 5 cm relational | 58.2 [54.6, 61.8] | — | |
| **reloc 8 cm** | **22.8** [19.4, 26.2] | 11.2 | **+11.6** |

- The first 5 tasks were the worst ones for aug. Over all 10, w3 costs about 3 on clean and 3 cm and **gains 9–12 at 5 / 8 cm**.
- M0-aug is still queued at **w1** per e6f0f07; it launches automatically when L2-aug w3 finishes (≈ 12:00 PDT). If w3 is
  wanted for M0 instead, say so before then; otherwise the L2 w1 vs w3 pair answers the weight question.
- L2-aug w1 launches on GPUs 4–7 after BPP-aug's wave 2.

## Update 12:05 PDT — BPP-aug w3 diagnostics (e6f0f07 (a), (b)) and the wave-2 cells

Epoch-7 EMA of k11G_bpp_aug7, 10 held-out tasks × 50.

**Wave-2 cells:**
- reloc 3 cm relational 67.4 [63.8, 71.0]
- pause_long 67.0 [63.2, 70.6]
- P2 31.8 [28.2, 35.4]
- d2b farthest 78.2 [75.2, 81.0]
- d2b nearest 78.6 [75.4, 81.8]

Bootstrap CIs are re-drawn here, so the clean CI is [75.6, 81.2].

### (a) Held-out clean, split by primitive coverage in the 100 aug tasks

A primitive is one half of "X_and_then_Y". None of the 10 held-out tasks is itself an aug task.

| task | prim. 1 in aug | prim. 2 in aug | BPP-aug w3 | BPP no-aug | Δ |
|---|---|---|---|---|---|
| open middle drawer → cream cheese on stove | n | y | 74 | 82 | −8 |
| open top drawer → wine bottle on cabinet | n | y | 86 | 96 | −10 |
| push plate to stove front → bowl on plate | n | y | 34 | 30 | +4 |
| bowl on plate → cream cheese in bowl | y | y | 64 | 76 | −12 |
| bowl on cabinet → cream cheese on plate | y | y | 92 | 94 | −2 |
| cream cheese on plate → bowl on cream cheese | y | y | 74 | 94 | **−20** |
| cream cheese on cabinet → wine bottle in bowl | y | y | 88 | 90 | −2 |
| wine bottle in front of stove → bowl on stove | y | y | 96 | 94 | +2 |
| wine bottle on rack → bowl on cabinet | y | y | 76 | 62 | **+14** |
| turn on stove → bowl on stove | y | y | 100 | 100 | 0 |

| coverage | tasks | BPP-aug w3 | BPP no-aug | Δ |
|---|---|---|---|---|
| both primitives in aug | 7 | 84.3 | 87.1 | −2.9 |
| one primitive in aug | 3 | 64.7 | 69.3 | −4.7 |
| neither | 0 | — | — | — |

- Coverage does not separate the tasks. Both groups lose about 3–5.
- The "one" group is confounded:
  - its uncovered primitive is always an articulation or push primitive (open drawer, push plate);
  - the generator produces pick-and-place primitives only;
  - so this split is really "starts with a non-pick-place primitive", with 3 tasks.
- The largest single losses are in fully covered tasks (−20, −12).

### (b) Failure taxonomy of clean failures

Uses `eval_analyze` `failure_taxonomy`, primary class.

| class | BPP-aug w3 | BPP no-aug | Δ |
|---|---|---|---|
| failures (of 500) | 108 | 91 | +17 |
| step_transition | 48 | 36 | +12 |
| place_inaccuracy | 42 | 34 | +8 |
| grasp_failure | 12 | 13 | −1 |
| wrong_object | 1 | 0 | +1 |
| wrong_place | 0 | 2 | −2 |
| stall_timeout | 3 | 4 | −1 |
| other | 2 | 2 | 0 |

Per task, BPP-aug / no-aug (only classes that move):

| task | step_transition | place_inaccuracy | grasp_failure |
|---|---|---|---|
| open middle drawer → cream cheese on stove | 11 / 6 | 0 / 0 | 1 / 0 |
| open top drawer → wine bottle on cabinet | 7 / 2 | 0 / 0 | 0 / 0 |
| push plate → bowl on plate | 19 / 10 | 7 / 16 | 5 / 7 |
| bowl on plate → cream cheese in bowl | 2 / 2 | 16 / 10 | 0 / 0 |
| cream cheese on plate → bowl on cream cheese | 0 / 0 | 11 / 3 | 2 / 0 |
| cream cheese on cabinet → wine bottle in bowl | 0 / 2 | 6 / 3 | 0 / 0 |
| wine bottle on rack → bowl on cabinet | 6 / 12 | 0 / 0 | 3 / 4 |

**Reading.** The clean cost of aug (+17 failures) has two separate parts:

1. **step_transition +12.** It comes almost entirely from the three tasks that start with a non-pick-place primitive: drawer +5, +5 and push +9. The rack task moves the other way (−6). After an articulation or push sub-goal, the aug-trained policy more often fails to move on to sub-goal 2. Aug has no such primitives and no such transitions, and at w3 about 59 % of batches are aug.
2. **place_inaccuracy +8.** It comes from placing onto a small or object-shaped target: in the bowl (+6, +3) and on the cream cheese (+8). Push plate goes the other way (−9).

Grasping and wrong-object failures do not change. The aug cost is therefore not "wrong object". It is sub-goal transitions after non-pick-place primitives, plus the precision of stacking placements. This is a hypothesis from counts, not tested. The L2-aug w1 vs w3 comparison will show whether a lower aug share removes the step_transition part.

Script: `k7/k11/bpp_aug_diag.py`. JSON: `k7/k11/bpp_aug_tax.json`. The no-aug reference is `runs_evals_archive/k9_eval_bppr1_256_ep7_chain_clean50`, 500 trials, 81.8.
