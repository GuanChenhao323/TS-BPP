# K11 Phase 1i item 3 — relocation-demo generator, pilot (2 tasks × 5 demos)

Executor report, 2026-10-20 00:30 PDT. Code: `tools/ksp11/gen_aug_demos.py`, `tools/ksp11/aug_stage0_check.py` (this
commit). CPU generation on 0414 (10 workers), EGL rendering on one card. **No held-out task touched**: the generator
refuses any path under `libero_goal_chain_selected_view/`.

## Setup

Pilot tasks: both are 2-subtask Chain **train** tasks from `selected_inverse_view`, with the first 5 train-role demos each.
1. `put_the_bowl_on_the_plate_and_then_put_the_cream_cheese_on_the_stove`
   - The landmark of subtask 1 is movable (plate), so it has both modes.
2. `put_the_bowl_in_front_of_the_stove_and_then_put_the_wine_bottle_in_the_bowl`
   - The landmark of subtask 1 is a fixture (stove), so relational = independent and relational is skipped.

How each episode is built:
- Δ ∈ {3, 5, 8} cm, 2 draws per demo × distance × mode, so 10 per cell.
- Direction: `perturbations.displacement_candidates`.
  - Table bounds with a 0.10 m margin.
  - Collision-free against non-group objects.
  - **(v3) reach check:** the shifted EE path must stay within the source demo's own max horizontal distance from
    `robot0_base` + 1 cm.
- Pipeline:
  1. Segmentation by the v11_1 gripper events.
  2. EE offset per segment, as in spec point 3 (approach → object Δ; carry → landmark Δ; after release, the object
     inherits the carry Δ), with a 10-step linear blend.
  3. Closed-loop OSC_POSE delta replay.
  4. Success = BDDL goal AND every subtask grasped.
     - Grasped = sim grasp flag ≥ 5 carry steps, OR median carry gripper width > 2 mm and object lift ≥ 1 cm.
  5. Only successes are kept.

## Replay success per task / distance / mode

10 episodes per cell (Δ = 0: 5 source demos). v1 = gain 1, no gate. v2 = gain 2 + gripper gate (1 cm). **v3 = v2 + reach
check (current).**

| task | mode | Δ = 0 (v1 → v2/v3) | 3 cm (v1 / v2 / **v3**) | 5 cm | 8 cm |
|---|---|---|---|---|---|
| bowl→plate, cheese→stove | independent | 4/4 → 5/5 | 75 / 100 / **100** | 88 / 70 / **80** | 88 / 60 / **70** |
| bowl→plate, cheese→stove | relational | — | 62 / 80 / **90** | 62 / 80 / **90** | **12** / **20** / **40** |
| bowl→front of stove, wine→bowl | independent | 2/4 → 4/5 | 88 / 100 / **100** | **25** / 70 / **100** | 62 / 50 / **70** |
| bowl→front of stove, wine→bowl | relational | skipped (fixture landmark) | | | |

v1 used 4 draws over 4 demos (8 per cell), so its percentages are coarser.
**v3: no cell is below 30 %.** It kept 74 episodes (47 + 27); v2 kept 63.

### Cells that were below 30 % in v1 / v2, and why

- **Relational 8 cm (v1 12 %, v2 20 %): out of reach, not a grasp or place error.**
  - Diagnosed on demo_14, relational 3 cm, the pilot's own seed.
  - Moving bowl + plate away from the robot (+x) made the carry go further than in the source (x 0.093 vs 0.059).
  - The elbow (joint 4) hit its upper limit (−0.07 rad), and from then on OSC could not bring the arm back.
    - Tracking error stayed at 13 cm and later grew to 26 cm.
    - The arm never reached the cream cheese, so the failure was logged as grasp_miss:1.
  - All 9 relational failures of v2 on this task had a mean tracking error of 12–16 cm (independent: 1.1 cm).
  - Fix:
    - The v3 reach check, plus a `reach_limit/…` reason (≥ 20 steps with a joint within 0.01 rad of its limit).
    - Effect: 20 → 40 %, and 3/5 cm went to 90 %.
- **Stove task, independent 5 cm (v1 25 %): place miss from arm lag.**
  - Fixed by gain 2 + gate in v2 (70 %) and v3 (100 %).

### Remaining v3 failures (15 of 89 augmented attempts; 1 more draw found no collision-free direction)

| reason | count | where | note |
|---|---|---|---|
| place_miss | 4 | independent 8 cm (3 stove task, 1 plate task) | tracking 1.0–1.1 cm, both objects held; the placed object misses the goal region (放偏) |
| grasp_miss of subtask 2, tracking normal | 6 | plate task: relational 8 cm ×4 (Δx ≈ −0.06 to −0.07: bowl + plate moved toward the robot, next to the cream cheese), independent 5 cm ×2 | tracking 1.1–1.2 cm; the cream cheese is not lifted (抓偏 / likely clearance with the relocated bowl — not verified frame by frame) |
| reach_limit (joint at limit) | 4 | plate task demo_17 (×3) and demo_46 | lateral Δ (−y); the horizontal reach check does not catch it (碰撞-free, out of joint range) |
| grasp_miss of subtask 1 | 1 | plate task independent 8 cm | |
| replay0 fail | 1 | stove task demo_42 | the Δ = 0 replay already drops the wine bottle; this demo is weak for every Δ |

Controller fidelity (Δ = 0 replay, 10 demos):

| controller | gain 1 | gain 2 | gate | **gain 2 + gate** |
|---|---|---|---|---|
| replay0 success | 7/10 | 8/10 | 7/10 | **9/10** |

Gain 2 + gate has a mean tracking error of 1.0–1.2 cm.

## Whole chain verified on the v3 output (74 episodes)

1. Generation, saved as canonical HDF5 with the same per-demo keys and attrs as the canonical files, plus `aug_meta`
   and `aug_name`.
   - Manifest episodes carry `aug_of`, `aug_mode`, `aug_distance`, `role: train`.
2. `render256.py --files` gives rgb256 + robot masks; then `--robot-invisible` gives `agentview_world_256`.
   - 74 demos, 23 313 frames, 0 failures.
3. `gen_k11_labels.py --manifest` → 74/74. `labels.py check --strict`:
   - missing 0, invalid 0, T-mismatch 0, unreferenced 0.
4. Frozen Chain Stage 0 (`k9_s0v92c_chain`, `enc.events` on the world view, as in `k9_gate_a.demo_world`), on every
   aug demo vs its source demo:
   - **same K_hard 78 %, source-edge recall within ±1 chunk 95 %** (v2: 81 % / 96 %; v1: 84 % / 100 %).

## Successful demos (every 20 steps)

Bowl→plate, cheese→stove, demo_6, independent 3 cm:
![](K11_P1i_aug_pilot/plate_demo6_ind003.png)

Bowl→front of stove, wine→bowl, demo_19, independent 5 cm:
![](K11_P1i_aug_pilot/stove_demo19_ind005.png)

Bowl→plate, cheese→stove, demo_6, independent 5 cm:
![](K11_P1i_aug_pilot/plate_demo6_ind005.png)

Failures:
- Relational 8 cm, grasp miss of the cream cheese after bowl + plate moved next to it:
  ![](K11_P1i_aug_pilot/fail_plate_demo29_rel008_graspmiss1.png)
- Stove task, independent 8 cm, place miss:
  ![](K11_P1i_aug_pilot/fail_stove_demo36_ind008_placemiss.png)

## Deviations from the spec — please confirm

1. **Demo keys are numeric:** `demo_<100000 + 100·src + n>`. The readable `<src>_augNN` is kept as `aug_name` (HDF5
   attr + manifest).
   - Reason: every loader parses `int(demo_key[5:])`.
2. **Grasp criterion:**
   - The sim grasp flag alone misses bowls (is_grasped is unreliable for them).
   - Added: width > 2 mm + lift ≥ 1 cm.
   - The subtask object falls back to the BDDL's k-th `Grasp X` when the sim flag never fires.
3. **Controller:**
   - Gain 2 on the EE position error.
   - Gripper gate: before each source gripper change, hold the source clock (≤ 20 steps) until the EE is within 1 cm.
   - This makes augmented demos up to ~5 % longer than their source (mean 14 waits on the plate task in v2, ≈ 0 on the
     stove task).
4. **Reach check (v3):** directions whose shifted path leaves the source's horizontal reach are redrawn.
   - This biases the Δ directions toward / sideways from the robot.
5. Relational mode with a fixture landmark is skipped (it would duplicate independent).

## Paths (0414 NAS)

- v3 (current):
  - raw: `ts_bpp/tmp/aug_smoke`
  - 256: `tmp/aug_smoke_256`
  - labels: `tmp/aug_smoke_labels`
  - stats: `tmp/aug_smoke/_gen/<task>/stats.json`, `…/_gen/stage0.json`
- v2: `data/canonical_aug`, `data/canonical_256_aug`, `audit/k11_labels/chain_aug_pilot`; archive in
  `audit/k111_aug_pilot/v2_*`.
- v1: archive in `audit/k111_aug_pilot/v1_*`.

For the 20-task run the generator writes to `data/canonical_aug` → `data/canonical_256_aug` →
`audit/k11_labels/chain_aug` (v2 there will be replaced).

**Proposed next step (waiting for Fable):** 20 train tasks × all train demos, v3 settings (gain 2, gate 1 cm, reach
check). One open question: should demos whose Δ = 0 replay fails (e.g. stove demo_42) be dropped from augmentation?

## Part 2 — 20 train tasks, all train demos (Fable c0e068e), 2026-10-20

### Generator settings

v3 (gain 2, gripper gate 1 cm, reach check 1 cm) plus three things from c0e068e and this run:

- **Fixture subtasks (addition a):** a knob or handle subtask counts as grasped by the gripper width alone, with no lift
  check.
- **Δ = 0 failures:** a source demo whose Δ = 0 replay fails is not augmented. The demo itself stays in the pool.
- **Direction class:** each episode records whether its Δ points toward / away from / sideways to the robot base. The
  axis is the base → object ray.
- **Grasped-object fallback:** when the sim grasp flag never fires, the object is now the movable object nearest the
  fingers 5 steps after the grasp (≤ 8 cm); with none that close, it is a fixture subtask.
  - The old BDDL k-th `Grasp` fallback misassigned objects as soon as a fixture subtask came first. In "turn on the
    stove → …" it labelled the knob turn "grasp the bowl".
- **Time layout = the source files' post-action layout (important for training):**
  - `states[t]` is the state before action t; `obs[t]` is the observation after it.
  - The observables are re-read after `env.step` (robosuite samples them before the last substep).
  - Result: `obs/joint_states[:-1] == states[1:, 1:8]` exactly, as in the canonical files.
  - The pilot files (v1–v3) were pre-action; they are superseded.
  - Found by the plumbing work; fixed before this run, and the run restarted.

Output:
- Raw: `data/canonical_aug`. 256 px: `data/canonical_256_aug`. Labels: `audit/k11_labels/chain_aug`.
- Run time 01:12 → 05:40 PDT: generation 44 min; rgb + world render 1 h 57 min; labels 1 h 5 min; Stage 0 42 min.

### Task choice (addition c)

- 20 two-subtask Chain train tasks of `selected_inverse_view`.
- Every task shares 1–2 subtasks verbatim with the held-out 10. Overlap = the number of held-out tasks sharing a subtask.
- Order of preference:
  1. A movable landmark (plate, bowl, cream cheese) in some subtask: 16 tasks.
  2. Then 4 "turn on the stove → …" tasks, so the fixture-subtask rule is exercised (held-out has 1 such task + 2 drawer
     tasks).
- Not chosen:
  - **Drawer tasks.** The Δ = 0 replay fails 3/3 on both drawers: the handle is pulled with an open gripper, and the
    closed-loop controller does not reproduce the hook. They would all be dropped.
  - **Push tasks.** There is no gripper event, so they cannot be segmented.

### Replay success per task (all train demos = 20 sources per task; 2 draws × 3 distances × modes)

| task (held-out overlap) | Δ=0 ok | ind 3 / 5 / 8 | rel 3 / 5 / 8 | kept |
|---|---|---|---|---|
| bowl → front of stove, wine → bowl (1) | 12/20 | 20/24, 21/24, 9/24 | skip (fixture landmark) | 50 |
| bowl → plate, cheese → stove (3) | 18 | 33/36, 32/36, 27/36 | 33/36, 32/36, **8/36** | 165 |
| bowl → plate, cheese → cabinet top (3) | 19 | 35/38, 31/38, 26/38 | 30/38, 29/38, **10/38** | 161 |
| bowl → plate, wine → bowl (3) | 16 | 30/32, 29/32, 29/32 | 25/32, 16/32, 12/32 | 141 |
| bowl → plate, wine → cabinet top (3) | 15 | 29/30, 26/30, 26/30 | 27/30, 26/30, 13/30 | 147 |
| bowl → stove, cheese → bowl (3) | 18 | 32/36, 23/36, 21/36 | skip | 76 |
| bowl → stove, cheese → plate (4) | 17 | 31/34, 31/34, 21/34 | skip | 83 |
| bowl → stove, wine → bowl (3) | 15 | 29/30, 23/30, 20/30 | skip | 72 |
| bowl → cabinet top, cheese → bowl (3) | 13 | 22/26, 24/26, 19/26 | skip | 65 |
| cheese → front of stove, bowl → plate (2) | 19 | 33/38, 26/38, 25/38 | skip | 84 |
| cheese → plate, bowl → front of stove (2) | 19 | 29/38, 23/38, 24/38 | 30/38, 18/38, 24/38 | 148 |
| cheese → plate, bowl → stove (4) | 17 | 28/34, 19/34, 16/34 | 23/34, 16/34, 22/34 | 124 |
| cheese → plate, bowl → cabinet top (3) | 19 | 29/38, 23/38, 22/38 | 29/38, 17/38, 25/38 | 145 |
| cheese → plate, wine → bowl (3) | 19 | 32/38, 23/38, 19/38 | 30/38, 24/38, 28/38 | 156 |
| cheese → stove, bowl → plate (3) | 16 | 28/32, 29/32, 27/32 | skip | 84 |
| wine → front of stove, bowl → plate (3) | 17 | 27/34, 24/34, 20/34 | skip | 71 |
| turn on stove, bowl → plate (3) | 20 | 36/40, 29/40, 19/40 | 38/40, 34/40, 19/40 | 175 |
| turn on stove, cheese → bowl (2) | 20 | 36/40, 29/40, 23/40 | 38/40, 36/40, 31/40 | 193 |
| turn on stove, cheese → plate (3) | 20 | 36/40, 36/40, 25/40 | 36/40, 28/40, 25/40 | 186 |
| turn on stove, wine → bowl (2) | 17 | 31/34, 19/34, 13/34 | 32/34, 31/34, 23/34 | 149 |
| **total** | **346/400** | **88 % / 75 % / 62 %** | **85 % / 70 % / 55 %** | **2475** |

Notes:
- The "Δ=0 ok" sources are the ones augmented; the other 54 were dropped and stay in the pool as originals.
- "skip" = the relocated subtask's landmark is a fixture, so relational would equal independent.

**Cells below 30 %: two, both relational 8 cm with bowl + plate moved together.**

| task | rate | failures | direction of the failed draws |
|---|---|---|---|
| bowl → plate, cheese → stove | 8/36 | 16 grasp_miss of subtask 2 (cream cheese) + 2 at a joint limit; 6 grasp_miss of the bowl; 3 with no collision-free direction | 21 / 28 toward the robot |
| bowl → plate, cheese → cabinet top | 10/38 | 11 grasp_miss of subtask 2 + 9 at a joint limit; 4 grasp_miss of the bowl | 16 / 28 toward |

- This is the same mechanism as in the pilot: bowl + plate pulled 8 cm toward the robot end up next to the cream cheese,
  and the fingers miss it (抓偏 / clearance). Tracking stays normal outside the reach-limited cases.

**All failures (1 003):**

| reason | count |
|---|---|
| place_miss | 432 |
| grasp_miss | 370 |
| reach_limit (joint at its limit) | 79 |
| knocked another object | 18 |
| no collision-free direction | 16 |

### Direction histogram (kept episodes; the axis is the base → relocated-object ray, ±45°)

| Δ | sideways | toward | away |
|---|---|---|---|
| 3 cm | 635 (65 %) | 224 (23 %) | 118 (12 %) |
| 5 cm | 612 (74 %) | 143 (17 %) | 72 (9 %) |
| 8 cm | 516 (77 %) | 108 (16 %) | 47 (7 %) |

- "Away" is under-represented and gets rarer with distance. This comes from the reach check plus the reach limit.
- The eval draws directions uniformly, so this is a known limitation (written down as asked).

### Chain checks

- **Rendering:** 2 475 demos, 792 009 frames, rgb + robot masks + `agentview_world_256`. 0 failures, 0 job errors, 0 leaks.
- **Labels:** `gen_k11_labels` 2 475 / 2 475. `labels.py check --strict`: missing 0, invalid 0, T-mismatch 0, obj-order
  conflicts 0, unreferenced 0.
- **Stage 0 (frozen v92c Chain, world view):** same K_hard as the source in **85 %**; source-edge recall ±1 chunk **93 %**.

| | 3 cm | 5 cm | 8 cm |
|---|---|---|---|
| independent | 0.89 | 0.87 | 0.85 |
| relational | 0.81 | 0.81 | 0.84 |

- Lowest task: turn on stove → bowl on plate, 0.50 same K. Likely the fixture subtask (knob turn) is segmented
  less consistently (not checked per demo).

## Screen D pre-flight (runbook 8efa942)

### Plumbing (EXEC-FIX, additive; this commit)

- Flags: `--aug-root`, `--aug-query-frac`, `--aug-prompt-frac`, `--aug-labels-root`, plus optional `--aug-256-root`.
- **Off by default.** Without `--aug-root` the resolved config is byte-identical (test).
- **Query sampling:** per task with both pools, each query row is augmented with probability `aug_query_frac`,
  uniform within its pool (`tsbpp/aug_pool.py`).
- **Prompt sampling:** `aug_prompt_frac` weights the existing `_choose_prompt` multinomial.
- **Epoch length:** steps per epoch follow the natural rows, so the step count and schedule are unchanged.
- **Normalizer:** fit on the originals.
- **Images and labels:** RGB / world maps and labels are routed per file (`aug_image_root_map`, `MultiRootLabelStore`).
- **Validation:** every aug episode must be train-role, have `aug_of` equal to a selected train demo, and resolve in
  exactly one labels root. Held-out tasks are refused.
- **Recorded:** all knobs, manifest sha256s and per-task counts go to `preparation.json` /
  `training_state.protocol.aug`.
- **Sampling log:** `$TSBPP_AUG_SAMPLING_LOG` writes one line per batch, giving `aug_query_frac_seen` /
  `aug_prompt_frac_seen`.
- **L2 twin:** `tools/ksp10/train_ksp10.py` is not a pure pass-through, so the twin runs as `train_ksp11.py --config
  ksp11_L2_regression` (slow off = L2, as in the Phase 0 regression) with the same flags.
- Tests:
  - New `ksp11/tests/test_aug_plumbing.py` + ksp11 data / config + ksp9 eval plumbing: 74 passed.
  - `implementation/tests` (511): the same 4 failures + 3 errors with and without the patch (pre-existing).

Three choices for Fable to confirm or flip:
1. Epoch rows natural.
2. Normalizer on originals only.
3. An aug episode may be paired with its own source demo; only the same episode uid is excluded, as for originals.

### Prepare + 5-step smoke of v11D on the mix (ws2)

- **Prepare:** 311 tasks, 20 with aug; 6 220 orig + 2 475 aug train episodes.
  - v11D: `obs_dropout 0.0`, `z_source current`, `readout_offset on`.
  - L2 twin: prepares too, `readout_offset off`, slow off.
- **DDP:** no "parameters that were not used". Only the `.nfs` cleanup tracebacks.
- **Correspondence:** step 1 `corr_valid_frac` 0.75, `corr_n_valid` 600.
- **Sampling:** the smoke drew 44 batches, 3 of them from the 20 aug tasks.
  - **`aug_query_frac_seen` = 0.50** (150 / 300 rows).
  - `aug_prompt_frac_seen` = 0 / 3. All 3 prompts were drawn in weighted mode; 0 / 3 at p = 0.5 has probability 1/8.
  - The full-run log (every batch, every rank) will give the real estimate; I report it in the Screen D report.

### Eval env count (`--n-envs 25`) — the eval is not deterministic run to run

Setup: Screen C checkpoint, clean, 2 tasks × 25 inits, seed 2.

| pair | same success | identical EEF trajectory | success rates |
|---|---|---|---|
| n-envs 10 vs a second n-envs 10 run | 42 / 50 | **0 / 50** | 56 % / 64 % |
| n-envs 10 vs 25 | 42 / 50 | 0 / 50 | 56 % / 64 % |
| second 10 vs 25 | 44 / 50 | 0 / 50 | 64 % / 64 % |

- Per-trial outcomes are **not** reproducible even with identical settings, so "seed-paired" trials are not paired at
  the trajectory level.
- n-envs 25 differs from 10 no more than 10 differs from itself, so 25 is used for Screen D.
- Comparisons stay at the cell level (500 trials, bootstrap CI).
- The paired renders are unaffected: they replay the logged actions of one trial exactly.

### Step-time breakdown (item 2 a), s/it at ws8 from the training logs (rank 0, mean per epoch)

| run | total | data wait | forward | Φ (Perceiver, 224) | Φ (corr, world 224) | matcher + corr + readout | backward |
|---|---|---|---|---|---|---|---|
| A | 1.28 / 1.35 | 0.37 / 0.35 | 0.69 | 0.155 | 0.105 | 0.046 | 0.46 / 0.45 |
| B | 1.25 / 1.28 | 0.35 / 0.34 | 0.68 | 0.152 | 0.104 | 0.046 | 0.43 / 0.41 |
| C | 1.36 / **2.09** | 0.45 / **1.07** | 0.70 / 0.74 | 0.154 | 0.107 | 0.045 | 0.51 / 1.15 |

- C's epoch 2 overlapped the 20-task rendering (CPU contention). Lesson: no heavy CPU jobs on 0414 during training.
- The rest of the forward is ≈ 0.38 s: BPP obs encoder + U-Net + world branch, not split in the log.
- Largest number-preserving targets:
  1. **Data wait 0.35 s:** workers / prefetch.
  2. **The two frozen Φ passes 0.26 s:** the `/dev/shm` token cache.
- The caches come while D runs; `K11_P1i_speed.md` will follow with the bit-identity checks.


## Part 3 — 80 more tasks → the 100-task set; 7-ep aug baselines prepared (Fable bc810d4 items 2–3)

2026-10-20 / 21 night, executor.

### Generation (80 tasks, generated on 1010 in the user's window)

- Tasks: the next 80 Chain train tasks of `selected_inverse_view` ordered by held-out overlap.
  - Overlap histogram: 3 tasks shared ×16, 2 shared ×39, 1 shared ×25 (list: `aug_tasks_more.txt` on the NAS).
  - Drawer and push tasks are excluded (Δ = 0 replay fails / no gripper event).
- Settings: v3 + fixture rule + post-action layout, 20 train demos each.
- **1 600 sources, 1 410 replay-0 ok, 8 900 episodes kept.**

| | 3 cm | 5 cm | 8 cm |
|---|---|---|---|
| independent | 88 % | 80 % | 69 % |
| relational | 84 % | 71 % | 59 % |

**Cells < 30 %: 7.**
- 2 are relational 8 cm with bowl + plate moved together (5/32 each; grasp miss of subtask 2, as in parts 1–2).
- 2 are relational 5 cm and 8 cm of "cream cheese on the plate → wine bottle …" (2/38, 0/38; grasp miss of the wine
  bottle, knocks of the bowl).
- 2 are relational cells of "wine bottle on the rack" tasks with only 2 attempts each (almost always skipped: fixture landmark).
- 1 is independent 8 cm of "turn on the stove → wine bottle on the cream cheese" (8/34; place / grasp miss).

**Failures (2 662):**

| reason | count |
|---|---|
| place_miss | 1 346 |
| grasp_miss | 1 019 |
| knock | 121 |
| reach_limit | 127 |
| no collision-free direction | 49 |

**Directions of kept episodes (sideways / toward / away):**

| Δ | sideways | toward | away |
|---|---|---|---|
| 3 cm | 60 % | 25 % | 14 % |
| 5 cm | 70 % | 20 % | 10 % |
| 8 cm | 73 % | 19 % | 8 % |

### Render / labels / checks

- **Render:** 8 900 episodes, 3 018 615 frames, rgb + world. 0 failures, 0 robot-pixel leaks.
- **Labels** (`audit/k11_labels/chain_aug_more`): 8 900 / 8 900. `labels.py check --strict`: missing 0, invalid 0, T-mismatch 0.
- **Stage 0 consistency** (frozen v92c, run in 8 parallel parts, 23 min): **same K_hard 86.7 %, source-edge recall ±1 chunk
  93.6 %** (20-task set: 85 % / 93 %).

| | 3 cm | 5 cm | 8 cm |
|---|---|---|---|
| independent | 0.89 | 0.86 | 0.84 |
| relational | 0.88 | 0.87 | 0.87 |

**Engineering finding — NAS small-file latency.**
- With 32 workers the labels step ran at ≈ 15 episodes / min, with most workers in D state and CPU 98 % idle.
- Cause: every episode builds a LIBERO env, which reads ≈ 600 small asset files from the NAS.
- With **BPP copied to `/dev/shm` (0.5 GB)** and the same code, it ran at 436 → 216 episodes / min (×14–29).
- Remaining D-state time is the reads of the per-demo states from the 281 GB aug HDF5s on the NAS.
- The same pattern is the likely cause of the eval workers that hung in D state (Screen A on 1010; Screen C reloc 3 cm /
  D2b farthest).
- **Proposal:** point eval and data jobs at a `/dev/shm` BPP copy. A small eval cell would first check that the numbers
  stay the same.

### The 100-task aug root

`data/canonical_aug100`, `data/canonical_256_aug100`, `audit/k11_labels/chain_aug100`:
- Built by **hard links** to the 20-task and 80-task sets; no file moved or changed.
- Manifests are copied with `canonical_path` rewritten; the labels `index.json` is merged.
- 100 HDF5 files, **11 375 augmented episodes**. The strict labels check on the merged root passes: missing 0, invalid 0,
  unreferenced 0.

### 7-ep aug baselines — prepared, NOT launched (waiting for the PI)

Common settings:
- `--aug-root canonical_aug100 --aug-256-root canonical_256_aug100 --aug-task-weight 3`, query / prompt frac 0.5 / 0.5.
- ws4 × 100, 7 epochs (official), lr 5e-5 × 4 (native scaling).

| run dir (runs/) | launcher / config | init |
|---|---|---|
| `k11G_l2_aug7` | `train_ksp11.py` / `ksp11_L2_regression` (L2 twin) | v92c Chain Stage 0 |
| `k11G_bpp_aug7` | `train_ksp9.py` / `bpp_r1_256` | from scratch (the yaml refuses `--init-checkpoint`) |
| `k11G_m0_aug7` | `train_ksp9.py` / `m0_tempo` | from scratch |

**Plumbing:** `train_ksp9.py` now takes the same aug flags, using the shared `tools/ksp/aug_data.py`; it is a no-op
without `--aug-root`. Tests: 77 passed on the server.

**5-step ws2 smoke of each** (dirs deleted afterwards): no unused parameters, no errors, EMA saved.

| run | `aug_task_frac_seen` | query frac | prompt frac |
|---|---|---|---|
| L2-aug | 0.48 | 0.51 | 0.29 |
| BPP-aug | 0.70 | 0.50 | 0.52 |
| M0_tempo-aug | 0.70 | 0.50 | 0.50 |

- 44 batches each; the expected task fraction is 300 / 511 = 0.59, with a standard error of ≈ 0.07.

**Launch command** (one line each, two runs in parallel on 4 + 4 GPUs):
`CUDA_VISIBLE_DEVICES=… TSBPP_AUG_SAMPLING_LOG=RUN/aug_sampling accelerate launch --num_processes 4 tools/<ksp11|ksp9>/train_<…>.py --worker --out RUN`.

**Storage (blocking for a launch):**
- runs/ ≈ 358 GB after the approved deletion of the Screen D resume states. A 7-ep run needs ≥ 60 GB free (guard: used +
  16 GB ≤ 400 GB).
- The PI approved only tier 1 of the deletion list. Tiers 2–3 (`latest.ckpt` of finished screens ≈ 26 GB; Stage-0
  `training_state` ≈ 8 GB) are pending.
