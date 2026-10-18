# K10 Phase 1d — D2 spatial mismatch (baselines, eval only): D2b flat, D2a weak trend, D2c steep → gate "in between", Fable decides

SSH executor, 2026-10-18 (UTC). Models: BPP R1@256 Chain epoch-7 EMA (`k9_bppr1_256_chain`, 81.8), M0_tempo Chain
epoch-7 EMA (`k9_m0tempo_chain`, 79.4), and (Fable's addendum) **L2 Chain 7-ep** (`k10_chain` epoch-7 EMA, ksp10 path).
Held-out Chain, `--seed 2 --n-inits 50` (the same 500 inits as the clean references), paired per (task, init).
Checkpoint note: the epoch-7 EMA is used for all three (as the BPP / M0 references); no checkpoint selection on the
held-out tasks was done (the runs had no in-training rollout eval, so "unseen_test_mean_score" selection would select on
the test set).

## L2 Chain 7 ep (Phase 1c item 1 / addendum: "post clean the moment it exists")
| model (Chain, ep7 EMA) | clean | first sub-task | success \| first | P2 (8 cm) |
|---|---|---|---|---|
| **L2** (`ksp10_chain`) | **81.6** [78.6, 84.4] | 98.0 | 0.82 | 22.2 [19.0, 25.4] (paired −59.4) |
| BPP R1@256 | 81.8 | 97.0 | 0.83 | — |
| M0_tempo | 79.4 | 97.2 | 0.81 | — |
L2 at 7 epochs is level with BPP@256 (81.6 vs 81.8): removing the slot index does not cost clean success at the full
schedule.

## D2a — natural prompt-vs-rollout layout distance (CPU; prompt sidecar + trial npz frame 0)
Prompt layout: `tools/ksp7/gen_k8_world_sidecar.py` on the 10 held-out manifests (500 episodes, all role `test`; no
train-role episodes exist in the held-out manifests); rollout layout: trial npz `obj_pos[0]` / `eef_pos[0]`; objects = the
env's movable objects (bowl, cream cheese, wine bottle, plate). d = planar displacement per object.

| task | d_max median (cm) | d_max p90 (cm) | d_ee median (cm) |
|---|---|---|---|
| open_the_middle_drawer… | 2.4 | 3.2 | 1.3 |
| open_the_top_drawer… | 2.4 | 3.1 | 1.8 |
| push_the_plate… | 2.6 | 3.3 | 1.0 |
| put_the_bowl_on_the_plate… | 2.6 | 3.6 | 1.2 |
| put_the_bowl_on_top_of_the_cabinet… | 2.4 | 3.2 | 1.4 |
| put_the_cream_cheese_on_the_plate… | 2.4 | 3.4 | 1.4 |
| put_the_cream_cheese_on_top_of_the_cabinet… | 2.7 | 3.7 | 1.5 |
| put_the_wine_bottle_in_front_of_the_stove… | 2.6 | 3.6 | 1.6 |
| put_the_wine_bottle_on_the_rack… | 2.6 | 3.3 | 1.7 |
| turn_on_the_stove… | 2.4 | 3.1 | 0.9 |
p90(d_max) is 3.1–3.7 cm for every task (not < 2 cm): D2a has some, but a narrow, range.

Success by within-task tertile of d_max (task-stratified bootstrap):
| model | near | mid | far | far − near |
|---|---|---|---|---|
| BPP R1@256 ep7 | 82.5 [77.5, 86.9] | 85.3 | 77.6 [71.8, 82.9] | **−4.9** [−12.1, +2.4] |
| M0_tempo ep7 | 84.4 [79.4, 89.4] | 77.1 | 77.1 [71.2, 82.9] | **−7.3** [−14.6, +0.4] |

## D2b — prompt selection (same rollouts, only the prompt changes)
Plumbing: `eval_run.py --prompt-assignment` (03b7cfe; default path unchanged, tests). Assignments from D2a: per (task, init)
the pool prompt with the smallest / largest d_max; pool = the task's 50 test-role episodes (no train-role episodes exist;
pool size 50 per task). Per-init spread max − min of d_max: median 2.3–2.6 cm per task (min 1.4–1.7 cm); nearest median
1.3–1.5 cm, farthest median 3.7–4.0 cm. Verified on the trials: every trial's `prompt_episode_uid` = the assigned one.
Runner: the ksp10 worktree's `eval_run.py` (the flag only exists there) with the K9 P2d flags.

Paired on (task, init), 500 pairs, task-stratified bootstrap:
| model | nearest | farthest | **farthest − nearest** | nearest − clean | farthest − clean |
|---|---|---|---|---|---|
| BPP R1@256 ep7 | 83.2 | 82.2 | **−1.0** [−5.0, +2.8] | +1.4 [−2.6, +5.2] | +0.4 [−3.4, +4.2] |
| M0_tempo ep7 | 79.8 | 77.2 | **−2.6** [−7.2, +2.0] | +0.4 [−4.0, +4.8] | −2.2 [−6.6, +2.2] |
| L2 ep7 | 79.8 | 81.6 | **+1.8** [−2.2, +5.6] | −1.8 [−6.0, +2.4] | +0.0 [−4.2, +4.2] |

## D2c — relocation stress curve (descriptive; confounded with coverage)
`--relocation --relocation-param distance_m=<d>`; `relocation.applied` true for 500 / 500 trials of every cell (objects
moved per trial: bowl / cream cheese / wine bottle / plate, e.g. BPP 3 cm: 350 / 250 / 200 / 50).
| d | BPP: success (paired Δ) | BPP first / s\|f | M0: success (paired Δ) | M0 first / s\|f | L2: success (paired Δ) | L2 first / s\|f |
|---|---|---|---|---|---|---|
| 0 | 81.8 | 97.0 / 0.83 | 79.4 | 97.2 / 0.81 | 81.6 | 98.0 / 0.82 |
| 3 cm | 69.0 (−12.8 [−17.6, −8.0]) | 92.6 / 0.73 | 63.4 (−16.0 [−20.4, −11.6]) | 90.6 / 0.69 | 63.6 (−18.0 [−22.4, −13.6]) | 91.0 / 0.69 |
| 5 cm | 44.0 (−37.8 [−42.6, −33.0]) | 74.2 / 0.59 | 41.6 (−37.8 [−42.6, −33.0]) | 74.2 / 0.56 | 36.4 (−45.2 [−49.8, −40.4]) | 67.6 / 0.54 |
| 8 cm | 11.2 (−70.6 [−74.4, −66.6]) | 36.4 / 0.30 | 11.2 (−68.2 [−72.0, −64.2]) | 35.2 / 0.32 | 9.0 (−72.6 [−76.4, −69.0]) | 31.4 / 0.29 |

Primary failures (taxonomy, of 500): step_transition 36 → 79 → 168 → 233 (BPP), 49 → 96 → 182 → 247 (M0), 108 / 210 / 259
(L2 at 3 / 5 / 8 cm); wrong_object 0–3 → 54 / 61 / 49 at 8 cm; stall_timeout 4–6 → 48 / 50 / 63 at 8 cm. Both sub-tasks
fail more with distance (first sub-task 97 → 35 %).

## Gate D2 (runbook Phase 1d)
- PASS needs D2b farthest − nearest ≤ −10 with the CI excluding 0 (either model), or D2a far − near ≤ −10: **not met**
  (D2b −1.0 / −2.6, D2a −4.9 / −7.3 with CIs including 0).
- FAIL needs |farthest − nearest| < 4 for both models (**met**: 1.0 / 2.6) AND D2a flat (**not cleanly**: point estimates
  −4.9 / −7.3, CIs touching 0).
→ **in between → report; Fable decides.** Executor's reading: within LIBERO-Gen's natural layout variation (prompt-vs-rollout
d_max ≈ 1–4 cm) the prompt's layout has no measurable effect on any of the three models; large drops appear only when
objects are moved 3–8 cm at reset (D2c), where the world-coordinate index (L2) does no better than BPP / M0.
