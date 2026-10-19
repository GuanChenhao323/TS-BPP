# K11 Phase 2 item 4 — relational relocation on held-out Combination, 13-ep baselines (BPP@256 / M0_tempo / L2)

Executor (Opus), 2026-10-19 (PDT). Condition `--relocation --relocation-param mode=relational --relocation-param distance_m=d`
(c18cc77, `ksp11/relocation.py`): at reset the stage-1 grasp target **and its landmark** (the object named in the pick-up
clause: on / next to / in the <landmark>) move by one shared, seeded, collision-free displacement; everything else stays.
6 / 10 tasks have a movable landmark (cookie box, plate); the other 4 (table center, drawer, stove, cabinet) move the target
alone. Held-out Combination, 10 tasks × 50 inits, seed 2, `r1_post_action`; checkpoints = the 13-ep EMAs of
`k9_bppr1_256_comb`, `k9_m0tempo_comb`, `k10_comb`. Relocation applied in **100 %** of trials in every cell.
CI = task-stratified bootstrap 95 % (2 000 resamples, per-task resampling of trials).

**Clean reference (K11_P0_comb_baseline.md): BPP 61.4, M0 73.0, L2 66.4.**

| model | d | success | first sub-task (grasp) | wrong object | wrong place | tasks with landmark | without |
|---|---|---|---|---|---|---|---|
| BPP@256 | 3 cm | **59.4** [56.0, 63.0] | 84.4 | 10.6 | 25.2 | 51.0 | 72.0 |
| BPP@256 | 5 cm | **51.6** [47.8, 55.6] | 77.6 | 10.4 | 27.0 | 44.7 | 62.0 |
| BPP@256 | 8 cm | **47.0** [43.0, 50.8] | 70.2 | 11.2 | 23.8 | 45.3 | 49.5 |
| M0_tempo | 3 cm | **67.4** [63.6, 70.8] | 82.2 | 11.8 | 15.2 | 59.3 | 79.5 |
| M0_tempo | 5 cm | **60.0** [56.0, 63.8] | 78.8 | 11.8 | 19.0 | 54.7 | 68.0 |
| M0_tempo | 8 cm | **49.6** [45.6, 54.0] | 70.8 | 12.4 | 21.6 | 49.3 | 50.0 |
| L2 (v10) | 3 cm | **62.4** [58.8, 66.0] | 78.6 | 13.0 | 16.2 | 54.3 | 74.5 |
| L2 (v10) | 5 cm | **54.8** [51.0, 58.6] | 74.2 | 15.6 | 19.8 | 49.7 | 62.5 |
| L2 (v10) | 8 cm | **46.0** [42.0, 50.0] | 66.0 | 17.2 | 20.4 | 50.0 | 40.0 |

Definitions (from the trial npz): first sub-task = `stage_values[:, 0]` ever true (the target grasped); wrong object = another
movable object grasped while the target never was; wrong place = sub-task 1 done but the episode failed.

**Reading.**
1. All three degrade roughly linearly with d; at 8 cm they are indistinguishable (46–50). M0 is best at 3 / 5 cm (+5 to +8
   over BPP), L2 sits between BPP and M0 and is the lowest at 8 cm.
2. **Moving the landmark with the target hurts far less than moving the target alone**: the landmark tasks drop
   51 → 45 (BPP), 59 → 49 (M0), 54 → 50 (L2) from 3 to 8 cm; the target-alone tasks drop 72 → 50, 80 → 50, 75 → 40. The
   models keep the target–landmark relation better than the target's absolute position — the condition does what it
   should (a relational shift is easier than an independent one).
3. The drop is mostly in the first sub-task (grasp 84 → 70 for BPP), not in placing.
4. One task is a systematic wrong-object failure for all models in every cell: `…on_the_cookie_box_and_place_it_on_the_wooden_cabinet`
   — success 0–28 %, wrong object 60–100 % (they pick the other bowl). Its clean success is ≈ 0 for every model too
   (K11_P0_comb_baseline; wrong-object was not measured there), so it is a grounding failure, not a relocation effect —
   curiously M0 gets 22–28 % on it at 5 / 8 cm (moving the bowl + cookie box away from the other bowl helps it). `…in_the_top_drawer…` is the other weak task (first sub-task 34–70 %).

Per-task table (success / first sub-task / wrong object, %) — `$AUD/k11_P2/relational/k11_rel_report.json` has every number.

| task (pick up the black bowl …) | lm | BPP 3/5/8 | M0 3/5/8 | L2 3/5/8 |
|---|---|---|---|---|
| from table center → cookie box | – | 80 / 80 / 62 | 88 / 88 / 72 | 74 / 64 / 54 |
| in the top drawer → plate | – | 38 / 28 / 28 | 60 / 42 / 42 | 50 / 32 / 26 |
| next to the cookie box → bowl next to ramekin | ✓ | 54 / 40 / 40 | 60 / 58 / 36 | 44 / 40 / 44 |
| next to the plate → stove | ✓ | 88 / 80 / 78 | 78 / 76 / 58 | 86 / 90 / 90 |
| on the cookie box → bowl on cabinet | ✓ | 78 / 68 / 60 | 84 / 74 / 68 | 94 / 76 / 78 |
| on the cookie box → wooden cabinet | ✓ | 2 / 4 / 4 | 8 / 22 / 28 | 0 / 0 / 0 |
| on the plate → bowl on table center | ✓ | 40 / 40 / 50 | 64 / 56 / 50 | 24 / 40 / 36 |
| on the plate → table center | ✓ | 44 / 36 / 40 | 62 / 42 / 56 | 78 / 52 / 52 |
| on the stove → ramekin | – | 78 / 58 / 42 | 90 / 82 / 52 | 86 / 78 / 32 |
| on the wooden cabinet → between plate and ramekin | – | 92 / 82 / 66 | 80 / 60 / 34 | 88 / 76 / 48 |

**Execution notes.** 0414's NFS client intermittently hung a freshly spawned env worker in `openat` on a robosuite / LIBERO
asset (D state > 30 min; the same file opens in 6 ms from another process). Cells BPP 5 cm and M0 8 cm were restarted
(`*_stuck1` kept for the record); M0 8 cm hung again at task 6 → tasks 1–5 kept, tasks 6–10 rerun separately
(`m0_rel_0.08_part2`, same seed / inits; prompts and relocations are keyed by (seed, task_uid, init), so the pairing is
unchanged — only the diffusion noise stream differs) and merged here.
