# Next aug data round — prep for the two levers of e00bd05 (executor, 2026-10-21 15:05 PDT)

Prepared only. Nothing was regenerated, nothing was deleted, and the running 7-ep batch is untouched.

## (1) Placement-quality filter over the 11 375 kept episodes (`canonical_aug100`)

**How it was measured.** Script: `k7/k11/aug_place_filter.py`. Output: `k7/k11/aug_place_filter.json` (one row per episode).
- **Placement error.** Take the placed object's final position relative to its landmark object; a fixture or region target is
  measured in the world frame, since it does not move. Compare this with the same quantity in the source demo's last state.
  The episode's error is the maximum over its place subtasks.
- **Carry tracking.** Over each closed-gripper interval (≥ 5 steps), take the maximum over carries of the per-carry mean (and of
  the per-carry p95).

**A note on the tracking metric.** The generator's own `track_err` is |commanded target − EE before the step|. The target is the
*next* source EE pose, so this metric includes a one-step lead, roughly the per-step EE speed. During any carry it is about
10–12 mm, even when tracking is good. A lag-free variant, |target − EE after the step|, is reported next to it.

| criterion | episodes kept | % |
|---|---|---|
| placement ≤ 1 cm | 6 973 | 61.3 |
| + carry mean < 8 mm (generator metric, with lead) | 156 | 1.4 |
| + carry p95 < 8 mm (generator metric) | 0 | 0 |
| **+ carry mean < 8 mm (lag-free)** | **4 379** | **38.5** |
| + carry p95 < 8 mm (lag-free) | 1 377 | 12.1 |

**Distributions (mm), percentiles 25 / 50 / 75 / 90:**
- placement error: 4.2 / 7.8 / 13.6 / 20.9
- lag-free carry mean: 5.2 / 6.3 / 10.4 / 12.2

**Placement ≤ 1 cm, by slice:**
- by distance: 3 cm 67 %, 5 cm 61 %, 8 cm 54 %
- by mode: independent 59 %, relational 67 %
- by direction: sideways 65 %, toward 55 %, away 53 %
- by target (per place subtask):

| target | ≤ 1 cm | median error |
|---|---|---|
| cabinet top | 84 % | 2.6 mm |
| stove | 81 % | 3.2 mm |
| plate | 78 % | 4.5 mm |
| cream cheese | 78 % | 4.0 mm |
| **bowl** | **59 %** | **7.4 mm** |
| wine rack | 38 % | 12.7 mm |

This matches the clean taxonomy: the extra place_inaccuracy came from in-the-bowl / on-cream-cheese stacking.

**The carry criterion is not task-neutral.**
- With the lag-free mean < 8 mm, 35 of 100 tasks keep under 10 % of their episodes.
- These are exactly the tasks whose first carry is the **bowl**: every `put_the_bowl_on_{stove, plate, top_of_the_cabinet}_*`
  task (31) and 4 of 5 `cream_cheese_in_the_bowl_*`. Their median carry is 10–12 mm.
- The cream-cheese / wine-bottle / stove-first tasks keep 50–90 %.
- An absolute 8 mm threshold therefore removes the bowl-carry family almost entirely, which changes the task mix of the aug set
  rather than its quality.

**Options:**
- (a) Placement ≤ 1 cm alone: 6 973 kept.
- (b) Placement ≤ 1 cm + a *relative* carry criterion: e.g. ≤ 1.5 × the source's own Δ = 0 closed-loop replay, or a per-task
  percentile. This needs one more replay pass for the reference; not run.
- (c) As specified with the lag-free metric: 4 379 kept, minus about 31 tasks.

Executor's suggestion: (a), or (b) if the carry term is wanted.

## (2) Drawer / push first segment replayed open-loop

**Generator option.** `gen_aug_demos.py --open-loop-first` is opt-in and off by default, so the existing data path is unchanged.
The pre-patch copy is kept as `gen_aug_demos.py.pre_e00bd05.bak` in `BPP_cvpr_k111f/tools/ksp11/`.

**What it does.** It applies to tasks named `open_*` / `push_*`:
1. Find the first sub-goal's stable onset in the source demo: the earliest BDDL goal atom that holds from there to the end.
   That is `open <drawer region>`, or `on plate_1 main_table_stove_front_region`. Add 5 settle steps.
2. Replay the source actions open-loop up to that point. No transform; the fixture does not move.
3. From there run closed-loop, and transform only the later pick-place subtask. The offset ramp starts at the switch point.
4. Run the grasp / carry checks on those later subtasks only. The pushed plate counts as involved, not knocked.

**Pilot.** 4 tasks × 4 source demos (2 drawer, 2 push); Δ = 0 replay, plus one 3 cm independent draw per kept source. Scratch
output.

| | Δ = 0 replay ok, current closed-loop | Δ = 0 replay ok, `--open-loop-first` | 3 cm children kept |
|---|---|---|---|
| open middle drawer → wine bottle on stove | 1/4 | 3/4 | 2/3 |
| open top drawer → bowl on stove | 0/4 | 3/4 | 3/3 |
| push plate → bowl on stove | 0/4 | 1/4 | 0/1 |
| push plate → wine bottle on cabinet | 0/4 | 4/4 | 2/4 |
| **total** | **1/16** | **11/16** | **7/11** |

**Why the closed-loop replay fails today:**
- Drawer: the closed-loop drawer pull often does not open the drawer (place_miss). In 2 of 4 demos the drawer grasp was not
  even split out as a subtask.
- Push: the pushed plate is taken as a grasped object, and with no lift every episode becomes grasp_miss.

**Relational mode.** It does not apply to these pilot tasks, because their second landmark is a fixture.

**Scale.** The training set has 19 `open_*` and 8 `push_*` Chain tasks that are not in the aug-100 set. Generation with the
option is the usual one-command run, `aug_more_gen.sh` with `--open-loop-first` and a task list. Not run.

Waiting for the PI's framing and Fable's pick: filter (a / b / c), and whether to generate the open/push tasks.

## Update 2026-10-21 20:40 PDT — Fable 2220b9d done: open/push tasks generated, `canonical_aug127_f` built (strict check clean)

**Open / push generation** (`--open-loop-first`, all train demos, 3 / 5 / 8 cm × 2 draws, both modes):
- 27 tasks were run; **23 produced episodes, 1 824 in total**. Δ = 0 replay ok on 13–20 of 20 sources per task.
- **The 4 tasks with none are the `open_the_{top,middle}_drawer_and_put_the_X_inside` tasks** (no "then"). Every source failed
  with `no subtask with a movable object`: the first goal atom's stable onset comes after the object's grasp, so the open-loop
  segment swallows the pick-place as well and nothing is left to transform. Not fixed; it would need a per-atom onset choice
  (e.g. the `open` atom's onset only).
- Render: rgb and world, 590 046 frames, 0 failures. Labels: 1 824, strict check `missing 0 invalid 0`.
- Stage 0: same K 95.7 %, source-edge recall ±1 = 0.918.

**Placement filter (≤ 1 cm) on the new set:** 1 025 / 1 824 kept (56 %).

**`canonical_aug127_f`** = (aug-100 ∩ placement ≤ 1 cm) ∪ (open/push ∩ placement ≤ 1 cm). Built by hard links: raw + 256 files
whole; the manifests list only the kept episodes; labels only for the kept episodes. The labels strict check is clean:
`TOTAL episodes 7998 labelled 7998 missing 0 invalid 0`.

| family | tasks | episodes | kept | % |
|---|---|---|---|---|
| open (drawer first) | 15 | 1 344 | 779 | 58.0 |
| push (plate first) | 8 | 480 | 246 | 51.2 |
| turn_on (stove first) | 12 | 1 573 | 1 187 | 75.5 |
| pick_place | 88 | 9 802 | 5 786 | 59.0 |
| **total** | **123** | **13 199** | **7 998** | **60.6** |

The aug-100 sources (`canonical_aug100`, `canonical_256_aug100`, `chain_aug100`) are untouched. Ready for runbook Phase 2′ item 3,
the Chain upgrade attempt, when 4 GPUs are idle.

**Combination aug data** (Phase 2′ item 2 input; same generator, all 164 Combination train tasks):
- Generation is at 1 919 / 3 280 sources, 0 errors (20:28 PDT). Then render, labels, Combination Stage 0, the placement filter
  and `canonical_aug_comb_f` follow automatically.
- Expected ready around 02:00–03:00 PDT. **So the Combination 13-ep launch moves from ≈ 22:00 PDT to tomorrow early morning.**
- The 0414 GPUs free at about the same time: M0-aug w3 and L2-aug w1 are in epoch 6 of 7, then their evals take about 2 h.
