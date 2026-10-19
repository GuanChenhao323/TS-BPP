# K10 Phase 1d — D1 redundant prompts (baselines, eval only): gate on M0_tempo **FAIL**; BPP R1@256 is hurt by pause (−13) and mixed (−20)

SSH executor, 2026-10-18 (UTC). Models: BPP R1@256 Chain epoch-7 EMA (`k9_bppr1_256_chain`, clean 81.8) and M0_tempo
Chain epoch-7 EMA (`k9_m0tempo_chain`, clean 79.4). Held-out Chain, `--seed 2 --n-inits 50` (the same 500 inits as the
clean references). Only the prompt changes: each cell replaces the clean prompt by a LIBERO-Gen redundant re-generation of
the same task (`tools/liberogen`, `cvpr27-v10` 98b7ed4; pilot `results/K10_P1d_redundancy_pilot.md`). 12 cells = 6 types ×
2 models; `regrasp` (2 cells) skipped (`results/K10_P1d_issue_regrasp.md`). Runner: evq1010 (1010 g2–g7), last cell done
2026-10-18 15:33 UTC. Read-out: `k7/k9/d2/d1_read.py` → `$AUD/k10_P1d/d1_read.json`.

## Prompts
- Generation root `/data/guanchenhao/ts_bpp/data/canonical_redundant` (rendered at 256 → `canonical_256_redundant`); one
  manifest per type, prompt role `test`, Chain first sub-task = replayed teleop prefix (`actions_from`), second sub-task
  scripted with the redundancy hooks. `--prefix-redundancy` on: pause / speed / mixed also warp the prefix.
- Prompt → init mapping: the eval's default assignment, prompt `demo_(init mod pool)` of the task's pool. Pool = the
  type's completed demos per task: 10 for most tasks; `put_the_cream_cheese_on_the_plate…` has 2 (pause, detour, mixed) /
  3 (speed, none) / 7 (hesitate); `put_the_bowl_on_the_plate…` and `put_the_wine_bottle_on_the_rack…` have 2 in mixed,
  `put_the_wine_bottle_on_the_rack…` 7 in speed, `open_the_middle_drawer…` 9 in hesitate. Small pools mean the same
  prompt is reused across many inits of that task.
- Mixed: 5 of 500 trials are `not_applicable` (`put_the_cream_cheese_on_top_of_the_cabinet…`, prompt demo_6 of that task,
  "overlength 55 > 50" chunks); excluded from every mixed number (495 pairs).

Audit (`$GEN/audit.md`; per-task tables there): episode length red / clean and static fraction, median over tasks:

| type | steps ratio (red / clean) | static frac red | prompt chunks (median) | injections |
|---|---|---|---|---|
| none | 1.01 | 0.00 | 16 | – |
| detour | 1.11 | 0.00 | 18 | detour 20–30 per task |
| hesitate | 1.31 | 0.00 | 22 | hesitate + slow_approach |
| speed | 1.50 | 0.00 | 24 | prefix_speed; f 0.55–1.1 by tag |
| pause | 1.59 | 0.25 | 25 | pause + prefix_pause |
| mixed | 2.03 | 0.10 | 32 | all of the above |

(clean prompts: 16 chunks median.)

## Result (paired on (task, init), task-stratified bootstrap 10 000; percentage points)
| type | BPP success | BPP Δ vs clean | BPP Δ vs none | M0 success | M0 Δ vs clean | M0 Δ vs none |
|---|---|---|---|---|---|---|
| clean | 81.8 | – | – | 79.4 | – | – |
| none | 82.6 | +0.8 [−2.6, +4.2] | – | 78.2 | −1.2 [−4.6, +2.2] | – |
| detour | 82.8 | +1.0 [−2.4, +4.4] | +0.2 [−3.2, +3.6] | 78.4 | −1.0 [−4.6, +2.6] | +0.2 [−3.4, +3.6] |
| hesitate | 80.0 | −1.8 [−5.4, +1.8] | −2.6 [−6.4, +1.2] | 81.4 | +2.0 [−1.4, +5.4] | +3.2 [−0.4, +7.0] |
| speed | 80.2 | −1.6 [−5.8, +2.4] | −2.4 [−6.0, +1.4] | 76.2 | −3.2 [−7.2, +0.8] | −2.0 [−6.2, +2.0] |
| pause | 68.8 | **−13.0** [−17.4, −8.6] | **−13.8** [−18.0, −9.6] | 74.6 | −4.8 [−8.6, −1.0] | −3.6 [−7.4, +0.2] |
| mixed (n 495) | 61.6 | **−20.0** [−24.8, −15.4] | **−21.0** [−25.5, −16.4] | 79.2 | +0.0 [−4.0, +4.0] | +1.2 [−3.0, +5.5] |
| regrasp | skipped | | | skipped | | |

First sub-task / success | first:
| type | BPP first | BPP s\|f | M0 first | M0 s\|f |
|---|---|---|---|---|
| clean | 97.0 | 0.83 | 97.2 | 0.81 |
| none | 97.8 | 0.83 | 97.0 | 0.80 |
| detour | 96.6 | 0.83 | 97.4 | 0.80 |
| hesitate | 96.4 | 0.81 | 96.6 | 0.83 |
| speed | 97.4 | 0.81 | 97.0 | 0.77 |
| pause | 91.8 | 0.73 | 97.4 | 0.76 |
| mixed | 90.1 | 0.66 | 95.8 | 0.80 |

Primary failures (`eval_analyze taxonomy`, counts of 500 / 495):
| model, type | failures | step_transition | place_inaccuracy | grasp_failure | wrong_place | wrong_object | stall_timeout | other |
|---|---|---|---|---|---|---|---|---|
| BPP clean | 91 | 36 | 34 | 13 | 2 | 0 | 4 | 2 |
| BPP none | 87 | 35 | 29 | 13 | 2 | 0 | 4 | 4 |
| BPP pause | 156 | 54 | 32 | 11 | **35** | **17** | 3 | 4 |
| BPP mixed | 190 | 70 | 43 | 18 | **28** | **22** | 3 | 6 |
| BPP hesitate | 100 | 32 | 40 | 9 | 15 | 1 | 0 | 3 |
| BPP speed | 99 | 39 | 31 | 10 | 14 | 1 | 2 | 2 |
| M0 clean | 103 | 49 | 40 | 3 | 0 | 3 | 6 | 2 |
| M0 pause | 127 | 51 | 59 | 7 | 1 | 2 | 5 | 2 |
| M0 mixed | 103 | 42 | 41 | 10 | 1 | 1 | 6 | 2 |

Per task (success %, clean = the reference on the same inits):
| BPP R1@256 task | clean | none | pause | hesitate | detour | speed | mixed |
|---|---|---|---|---|---|---|---|
| open_the_middle_drawer_of_the_cabinet_and_then_p… | 82 | 78 | 82 | 96 | 80 | 92 | 66 |
| open_the_top_drawer_and_then_put_the_wine_bottle… | 96 | 96 | 92 | 94 | 98 | 90 | 80 |
| push_the_plate_to_the_front_of_the_stove_and_the… | 30 | 46 | 40 | 30 | 40 | 38 | 18 |
| put_the_bowl_on_the_plate_and_then_put_the_cream… | 76 | 82 | 66 | 74 | 82 | 80 | 78 |
| put_the_bowl_on_top_of_the_cabinet_and_then_put_… | 94 | 98 | 94 | 94 | 96 | 94 | 84 |
| put_the_cream_cheese_on_the_plate_and_then_put_t… | 94 | 80 | 90 | 88 | 86 | 96 | 86 |
| put_the_cream_cheese_on_top_of_the_cabinet_and_t… | 90 | 80 | 80 | 82 | 92 | 68 | 40 |
| put_the_wine_bottle_in_front_of_the_stove_and_th… | 94 | 90 | 28 | 68 | 88 | 68 | 24 |
| put_the_wine_bottle_on_the_rack_and_then_put_the… | 62 | 78 | 50 | 74 | 66 | 76 | 68 |
| turn_on_the_stove_and_then_put_the_bowl_on_the_s… | 100 | 98 | 66 | 100 | 100 | 100 | 70 |

| M0_tempo task | clean | none | pause | hesitate | detour | speed | mixed |
|---|---|---|---|---|---|---|---|
| open_the_middle_drawer_of_the_cabinet_and_then_p… | 86 | 88 | 84 | 90 | 84 | 80 | 80 |
| open_the_top_drawer_and_then_put_the_wine_bottle… | 84 | 82 | 82 | 84 | 86 | 86 | 80 |
| push_the_plate_to_the_front_of_the_stove_and_the… | 36 | 42 | 30 | 56 | 28 | 34 | 46 |
| put_the_bowl_on_the_plate_and_then_put_the_cream… | 62 | 58 | 52 | 64 | 66 | 62 | 74 |
| put_the_bowl_on_top_of_the_cabinet_and_then_put_… | 88 | 80 | 92 | 84 | 90 | 80 | 84 |
| put_the_cream_cheese_on_the_plate_and_then_put_t… | 92 | 88 | 78 | 76 | 84 | 72 | 82 |
| put_the_cream_cheese_on_top_of_the_cabinet_and_t… | 86 | 80 | 80 | 86 | 84 | 84 | 84 |
| put_the_wine_bottle_in_front_of_the_stove_and_th… | 96 | 92 | 92 | 96 | 94 | 96 | 92 |
| put_the_wine_bottle_on_the_rack_and_then_put_the… | 64 | 72 | 56 | 78 | 68 | 70 | 70 |
| turn_on_the_stove_and_then_put_the_bowl_on_the_s… | 100 | 100 | 100 | 100 | 100 | 98 | 100 |

(mixed `put_the_cream_cheese_on_top_of_the_cabinet…`: 45 inits; the clean column there is over all 50.)

## Gate D1 (runbook Phase 1d, judged on M0_tempo)
- PASS needs any of hesitate / detour / regrasp / mixed to cost ≥ 10 with the CI excluding 0, AND `none` within 3 of
  clean. `none` −1.2 ✓; costs: hesitate +2.0, detour −1.0, mixed +0.0, regrasp not run → **not met**.
- FAIL if all of them cost < 5: hesitate / detour / mixed costs are all < 5 → **met**. (Outside the gated list, pause −4.8
  [−8.6, −1.0] and speed −3.2 are also < 5.)
→ **D1 FAIL on M0_tempo**: the frame-wise-tempo baseline is not hurt by redundant prompts of these types.

## Executor's notes (descriptive, no diagnosis)
1. **BPP R1@256 is hurt where M0_tempo is not**: pause −13.0 and mixed −20.0 (CIs exclude 0, vs clean and vs `none`);
   detour / hesitate / speed / none are within ±3. The drop is concentrated in a few tasks (mixed: wine_bottle_in_front
   94 → 24, cream_cheese_on_top_of_the_cabinet 90 → 40, turn_on_the_stove 100 → 70; pause: wine_bottle_in_front 94 → 28,
   turn_on_the_stove 100 → 66), and comes with failure types that are ~0 on clean: wrong_place 2 → 35 / 28 and
   wrong_object 0 → 17 / 22. First sub-task success also drops (97 → 92 / 90), although the prompt's first sub-task is the
   replayed teleop prefix (warped by prefix_pause / prefix_speed).
2. The two BPP-hurting types are the ones with static frames (pause 0.25, mixed 0.10 static fraction; all others 0.00) and
   the longest prompts; within mixed, BPP success does not decrease monotonically with prompt length (chunks < 30: 71 %,
   30–40: 56 %, 40–46: 65 %, n 160 / 290 / 40), so length alone does not explain it.
3. The D1 gate is defined on M0_tempo; whether BPP's sensitivity to static (pause-type) prompt segments matters for the
   paper is a FABLE-REVIEW question.

## Files
- Cells: `$AUD/k10_P1d/d1/{bppr1_256,m0tempo}/{none,pause,hesitate,detour,speed,mixed}` (eval_run outputs, trials).
- Read-out: `$AUD/k10_P1d/d1_read.json` (per cell: success, paired Δs, first, s|f, taxonomy, per-task); generation audit
  `$GEN/audit.md`, `$AUD/k10_P1d/d1_audit_all.log`.

## Addendum (2026-10-19, runbook Phase 1e Phase 3 eval-only cell (ii)): L2 Chain 7 ep under pause / mixed
Model `k10_chain` epoch-7 EMA (clean 81.6, `$AUD/k10_P2/chain_ep7/clean`); same D1 prompts, flags and inits as above, plus
the ksp10 eval flags (`--ksp9-world-key agentview_world_256 --log-attention`). Run on the A100 server (GPUs 0 / 1,
2026-10-19 06:12–06:51 UTC) with a verified copy of the D1 pause / mixed data (manifest paths re-rooted to the A100's
`/data/guanchenhao/...`) and of the checkpoint (sha256 `31f5cd1f…` = NAS); code = `BPP_cvpr_k10` 071eaf8 (ksp10 unchanged).
Results copied to `$AUD/k10_P1d/d1/L2/{pause,mixed}`; read-out `$AUD/k10_P1d/d1_read_L2.json`.

| type | L2 success | **L2 Δ vs clean** (paired, 500) | first / s\|f | BPP@256 Δ | M0_tempo Δ |
|---|---|---|---|---|---|
| clean | 81.6 | – | 98.0 / 0.82 | – | – |
| pause | 84.4 | **+2.8** [−0.4, +6.0] | 98.2 / 0.85 | −13.0 | −4.8 |
| mixed | 81.8 | **+0.2** [−3.4, +3.8] | 97.0 / 0.83 | −20.0 | +0.0 |

- L2 is not hurt by either type. On the two tasks where BPP@256 collapses, L2 keeps its level: `put_the_wine_bottle_in_front_of_the_stove…`
  90 (pause) / 88 (mixed) vs BPP 28 / 24; `turn_on_the_stove…` 100 / 100 vs BPP 66 / 70.
- Failure taxonomy shows none of BPP's new failure types: wrong_place 1 / 3, wrong_object 0 / 1 (BPP pause / mixed: 35 / 28 and 17 / 22).
- mixed: 0 `not_applicable` for L2 (500 pairs) — the 50-chunk overlength limit applies to the BPP / ksp9 path only; BPP / M0 mixed
  cells are over 495 trials.
