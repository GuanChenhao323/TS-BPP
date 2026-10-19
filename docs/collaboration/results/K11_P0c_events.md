# K11.1b Phase 1g items 1–2 — tests, event rule v11_0 vs v11_1 over chain_train, rest jitter, camera

Executor (Opus), 2026-10-19 13:25 PDT. Code 78f44ae (worktree `BPP_cvpr_k111c`). Scripts `k7/k11/events_check.py`,
`ev_cmd.py`, `ev_examples.py`; JSON `$AUD/k111b_p0/events_check.json`; figures `results/k111b_events/*.png`.

## Item 1 — tests: **215 passed** (server, 1010 g2, DINOv3 real weights; `ksp11/tests` + `test_eval_run_ksp11.py` +
`test_eval_run_world_image.py`; includes the new v11.1b policy / server tests and my knockout test). No fix needed.

## Item 2a — events: **v11_1 changes 285 / 6 220 demos (4.6 %)** → above your 1 % line, so the examples are below.

| change (grasps, releases) v11_0 → v11_1 | demos |
|---|---|
| same counts, onset moved | 222 (177 with 2+2, 31 with 1+1, 13 with 3+3, 1 with 4+4) |
| pairs merged (2,2)→(1,1) / (3,3)→(2,2) / (3,3)→(1,1) / (4,4)→(2,2) | 35 / 10 / 2 / 1 |
| release dropped (1,1)→(1,0), (2,2)→(2,1) | 14 / 1 |

Counts over all demos: v11_0 (1,1) 3 528, (2,2) 2 568, (3,3) 67, (1,0) 21, (0,0) 33; v11_1 (1,1) 3 551, (2,2) 2 543, (3,3) 55,
(1,0) 35, (0,0) 33. Onset gaps: grasp→release min 4 → 10 (v11_0 had 3 + 39 pairs under 10 steps, v11_1 none), release→grasp
min 4 → 14; the bulk (≥ 40 steps) is unchanged.

**Scored against the demos' commanded gripper channel** (`actions[:, -1]` sign changes; a detection counts if within ± 5 steps
of a command change of the same kind; 60 demos have no command change — the push tasks):

| rule | kind | detected | precision | commands | recall | commands missed in the last 15 steps |
|---|---|---|---|---|---|---|
| v11_0 | grasp | 8 896 | 0.955 | 8 553 | 0.994 | 0 |
| v11_0 | release | 8 874 | 0.948 | 8 536 | 0.985 | 24 |
| **v11_1** | grasp | 8 845 | **0.961** | 8 553 | 0.994 | 0 |
| **v11_1** | release | 8 808 | **0.964** | 8 536 | **0.995** | 28 |

So **v11_1 is better on releases on both axes** (fewer spurious, more real ones found at the right step) and neutral on grasps.

Examples (width trace black, command grey (> 0 close), thin dashed = v11_0, thick = v11_1):
1. `big_shift_1` — put the bowl on the cream cheese (12) demo_15: command open 236; v11_0 release 168 (a mid-carry slip),
   v11_1 237 ✓.
2. `merge_1` — put the cream cheese in the bowl demo_17: command close 41 / open 90; v11_0 has an extra grasp 33 / release 37
   (a fumble before the real grasp), v11_1 grasp 42 / release 92 ✓.
3. `merge_2` — put the bowl on the cream cheese (4) demo_20: command close 80 / open 189 only; v11_0 adds release 126 /
   grasp 146 (a slip and re-squeeze while carrying), v11_1 80 / 189 ✓.
4. `lost_release_1` — put the bowl on the plate demo_26: command open 90, **the demo ends at step 95**; the width has only
   risen from 0.003 to 0.040 (< 50 % of the way to 0.079) by the last frame → **v11_1 has no release** ✗; v11_0's release 84
   is a small bump 6 steps *before* the command. Same in `lost_release_2` (demo_49, command open 85). These end-of-demo
   releases are the 14 (1,1)→(1,0) cases; for them the release onset could be accepted when the trace ends while still rising
   by ≥ delta (your call; it changes nothing else).
5. `big_shift_2` — push the plate to the front of the stove demo_40: no gripper command at all (a push); both rules emit a
   grasp / release pair from width noise (v11_0 90, v11_1 120) — neither is a real event.
6. `small_shift_1` — command open 166: v11_0 167, v11_1 168 (most of the 222 shifts are 1–3 steps like this).

## Item 2b — rest jitter vs carry speed (label root, chain_train; per-step object displacement)
* At rest (first 10 and last 10 steps of each demo, every object): median of medians **0.0 mm**, p95 of the per-demo p95
  **0.12 mm/step**; but the tail is not at rest: p99 of p99 16 mm/step, max 108 mm/step, and **5.5 % of demos** have some
  object moving > 2 mm/step in those windows (objects settling at the start / still moving after the final release).
* Carry (the object nearest the EE at a v11_1 grasp, steps grasp+2 … release−2, median per hold, 8 808 holds): median
  **6.0 mm/step**, p5 **0.96 mm/step**, p1 0.0 (holds whose object hardly moves: knobs, drawers, slow placements).
* So `corr_rest_eps 2 mm/step` sits ~17× above typical rest jitter and 3× below the median carry speed; ~5–10 % of holds are
  slower than 2 mm/step (but a "rest" also needs `corr_rest_window 20` steps, which a moving carry rarely gives).

## Item 2c — camera: **constant**
`cam_agentview` (4 × 4) of all 6 220 chain_train + 500 chain_heldout episodes: **max abs deviation 0.0** from the first one.
→ Screen B's prerequisite holds. I'll write it with `labels.py camera` as soon as M3's subcommand lands.

## Item 3 — aux smoke: running (1010 g3, launched 13:23 PDT); Screen A follows on 1010 when it passes and you've seen item 2.
