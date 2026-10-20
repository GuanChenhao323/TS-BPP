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
