# K10 P1d — LIBERO-Gen redundancy pilot (tools/liberogen): 5 of 6 types generate; regrasp 0 / 8

SSH executor, 2026-10-18 08:39–09:02 UTC (01:39–02:02 PDT), 0414 g4 (EGL device 4), code `cvpr27-v10` 04707ab
(liberogen 434a4bc / 11a9ec4 / b840aee + prefix 2d3f8f2, `--prefix-redundancy` default on). Pilot only — the full
600-demo run is NOT started (waiting for Fable's OK).

## Setup / engineering notes
- **Base teleop data**: the servers have no internet; LIBERO-Goal (`yifengzhu-hf/LIBERO-datasets`, `libero_goal/`, 10 files,
  6.4 GB) was downloaded locally with the user's OK and uploaded to `/data/guanchenhao/bpp_datasets/libero/libero_goal`
  (md5 checked). Only the 2 files this task needs are there so far: the local uplink is ~0.08 MB/s per connection
  (~0.8 MB/s with 24 parallel streams), so the other 8 files take ≈ 2 h; they are needed only for the full run.
- **Undocumented dependency**: besides the `actions_from` prefix file (first sub-task), BPP's generator reads a second
  teleop file for the scripted stage's relative grasp pose (`get_rel_robot_pose_from_teleop_data`): for this task
  `put_the_cream_cheese_in_the_bowl_demo.hdf5`. The first pilot attempt died on it (FileNotFoundError, all 6 types).
  The README's preflight only checks the `actions_from` file. For the full run all teleop files referenced by the
  10 held-out tasks' stages must be present (I will upload all 10 base files).
- Step 0: `pytest tools/liberogen/tests` 32 passed (with BPP_ROOT). "ambiguous move_to_pose" lines: 0.

## Pilot task
`libero_goal_chain_selected_view/open_the_middle_drawer_of_the_cabinet_and_then_put_the_cream_cheese_on_the_stove`
(the first held-out Chain task), 2 demos per type, demo_idx from 1000, `max_attempts` 8 (= 4 × n_per_type).

## 1. Generation: success / attempts, failure stage
| type | ok / attempts | failed attempts (stage) | total steps of the successful demos | prefix steps (successful) |
|---|---|---|---|---|
| pause | 2 / 3 | 1 × Grasp cream_cheese_1 | 513, 523 | 177, 170 |
| hesitate | 2 / 4 | 2 × Grasp cream_cheese_1 | 469, 356 | 150, 131 |
| detour | 2 / 5 | 2 × Grasp cream_cheese_1, 1 × no stage named in the log | 360, 425 | 137, 140 |
| speed | 2 / 3 | 1 × Grasp cream_cheese_1 | 485, 443 | 235, 106 |
| **regrasp** | **0 / 8** | **8 × Grasp cream_cheese_1** | — | — |
| mixed | 2 / 3 | 1 × Grasp cream_cheese_1 | 675, 933 | 216, 264 |

Every failure is the scripted grasp of the cream cheese (second sub-task); the prefix replay never failed ("prefix fail" 0).
**regrasp fails on all 8 attempts** — the release-and-re-grasp hook appears to break the grasp stage for this object
(FABLE-REVIEW: regrasp parameters; not tuned). The clean BPP generator's own grasp failure rate on this task is not
measured here (the clean held-out demos are a filtered set).

## 2. Render 256 / masks / robot-invisible world view
5 jobs (5 types × 2 demos), 5132 frames: failures 0, job errors 0; robot-invisible pass: failures 0, **leak_demos 0**.

## 3. Manifests
One manifest per type with demos (pause / hesitate / detour / speed / mixed: 2 demos each); regrasp: 0 (no demos).

## 4. Audit (`$GEN/audit.md`, with the Stage 0 K agreement; clean = the held-out clean demo of the task, 322 steps)
| type | ok / att | steps red / clean (ratio; paired) | static-chunk frac red / clean | path ratio red / clean | injections (n, steps) | speed factor by tag | Stage 0 K agree |
|---|---|---|---|---|---|---|---|
| pause | 2 / 3 | 513 / 322 (1.59) | 0.28 / 0.00 | 4.71 / 4.34 | pause 5 / 280; prefix_pause 2 / 60 | — | **0.50** |
| hesitate | 2 / 4 | 408 / 322 (1.26; paired 1.42) | 0.02 / 0.00 | 4.86 / 4.34 | hesitate 5 / 196; slow_approach 1 / 19 | — | 1.00 |
| detour | 2 / 5 | 388 / 322 (1.20) | 0.02 / 0.00 | 4.88 / 4.34 | detour 4 / 66 | — | 1.00 |
| speed | 2 / 3 | 459 / 322 (1.42) | 0.02 / 0.00 | 4.58 / 4.34 | prefix_speed 2 / 331 | intermediate 0.78, pregrasp 1.00, setdown 0.70, target 0.65 | 1.00 |
| regrasp | 0 / 8 | — | — | — | — | — | — |
| mixed | 2 / 3 | 799 / 322 (2.48) | 0.12 / 0.00 | 5.11 / 4.34 | detour 2 / 61; hesitate 2 / 188; pause 2 / 140; prefix_pause 2 / 100; prefix_speed 1 / 259; slow_approach 1 / 59 | intermediate 0.60, pregrasp 0.50, setdown 0.40, target 0.65 | **0.00** |

Chunks = steps / 20 (e.g. pause 25.7 vs 16.1 chunks). Steps and chunks include the replayed prefix; with
`--prefix-redundancy on`, pause / speed / mixed also warp the prefix.
**Stage 0 K agreement drops on the pause (0.50) and mixed (0.00) demos**: the frozen Stage 0 HSMM segments heavily
paused prompts into a different number of plateaus than the clean demo. This matters for every model that localises
on the prompt (v9 / v10 world branch) when these demos are used as prompts.

## 5. Eval smoke (BPP R1@256 Chain epoch_0002_ema, `--policy-kind ksp9`, pause manifest, `--split train`, 2 inits, seed 2)
rc 0; success 2 / 2 (280 and 345 env steps). Prompt check: `prompt_episode_uid` =
`liberogen_redundant/pause::…/open_the_middle_drawer_of_the_cabinet_and_then_put_the_cream_cheese_on_the_stove_demo.hdf5::demo_0`
(init 0) and `…::demo_1` (init 1) → the redundant demos were the prompts. The redundant demos have 508 / 518 action steps
(clean 322); the BPP path does not log the compiled prompt length in the trial json, so the length was checked on the
hdf5, not on the trial.

## Items for Fable
1. regrasp 0 / 8 on this task (all at the cream-cheese grasp) — parameters or hook to review before the full run.
2. Grasp failures in every type (1–3 per type): `max_attempts` 4 × n bounds them; with n = 10 the full run would need
   ≈ 15–25 attempts per type for this task.
3. Stage 0 K disagreement on pause / mixed prompts (0.50 / 0.00).
4. The second teleop dependency (grasp-pose file) is not covered by the preflight.
Outputs: `$GEN = /data/guanchenhao/ts_bpp/data/canonical_redundant_pilot` (+ `_256`), `audit.md`, `audit.json`,
plans; eval smoke `audit/liberogen_pilot/eval_smoke_pause`.
