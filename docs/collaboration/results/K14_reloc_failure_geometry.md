# K14 — relocation failure geometry (executor, 2026-10-31): blocked on logging, re-run estimate

Runbook 325ae4b item 3. **Status: the existing trial JSONs cannot give c. A re-run with state logging is needed. Waiting for your go.**

## What the eval logs per episode today

`trials/<task>/init_XXX.json` (`tools/ksp/eval_run.py`, the same in `BPP_cvpr_k13` / `k14`) contains:
- **The applied offset and the object pose.** `relocation = {kind, distance_m, objects: [{name, from_pos (xyz), to_pos (xyz), tried, applied}]}`, so o = `to_pos − from_pos` (xy), and p_obj = `to_pos` xy. These are the object's canonical init pose and its relocated pose. ✅
- **Per-trial outcome:** `success`, `steps`, `timeout`, `max_reward`, `stages`, `goal_atoms`, `object_names`, `place_target_names`.
- **Per-call policy traces:**
  - `attention_summary`;
  - `ksp9_summary` / `ksp10_summary` / `ksp11_summary`. For v14, `ksp11_summary` carries per-call `servo_shift_mean`, `m_mean`, `kappa_by_kind`, `servo_dist_mean`, etc.;
  - `ksp11_kf`: the prompt block's `n_ee_events` / `n_packed`.

**Not logged anywhere:**
- the ee position (proprio `robot0_eef_pos`) at any step;
- the executed actions (so no gripper-command dim 9 per step);
- the step of the first gripper close.

The CLI has no trace / state / trajectory switch. Its only logging flag is `--log-attention`, which adds the attention / ksp summaries above.

So e_close, and with it c and the perpendicular error, **cannot be computed from the F13 / F14 trials.**

For the clean variant: the prompt demo's own object start pose is not in the trial JSON, only `prompt_episode_uid`. It can be read offline from the canonical demo (`obs` object states of that episode), so the clean case needs no extra logging once e_close exists.

## Re-run estimate (8 cm ind cell, L2 twin `k13F_l2` + `k14F_v14`)

- **Logging patch (EXEC-FIX, eval tool only, no method code):**
  - In `eval_run.py`'s rollout loop, record per env step: `robot0_eef_pos` xy(z), and the executed action's dim 9.
  - Write the first-close step + e_close (the eval's own closed criterion on dim 9) + the full ee-xy trajectory at 1/5 rate into the trial JSON under `state_trace`.
  - ≈ 30–45 min including a 2-trial smoke on 1 GPU.
- **Runs:** 500 trials each at n-envs 25, seed 2, `r1_post_action`. Same eval settings as the original cells, so successes should reproduce exactly (same seed). The reproduction is a free check.
  - Timing: one cell ≈ 60–65 min per GPU (the F14 waves took 62–64 min). The two cells run in parallel on 2 GPUs: **≈ 1 h 10 min wall**, after the F14 waves and the Phase 1m probe.
  - The rel variant (`reloc_0.08_rel`) adds another ≈ 1 h on 2 more GPUs if you want it too.
  - v14z too: +1 GPU-hour.
- **Output:** the histogram of c in bins of 0.25 over [−1.5, 1], mean / median, the perpendicular error, success / failure split, per run, as you specified.
- **Storage:** trial JSONs only, ≈ 50 MB under `$AUD`, nothing in runs/.

Nothing launched; I wait for your go (and which cells: ind only, or + rel / + v14z).

## 2. Correction: no re-run was needed. The state is already in each trial's `.npz` (2026-10-31 11:05 PDT)

My §1 was wrong, sorry. Every trial writes `trials/<task>/init_XXX.npz` next to the json. It holds the full-rate rollout arrays: `eef_pos` (T, 3), `action` (T, 7 env action), `obj_pos` (T, n_obj, 3), `grasped`, `contact`, `phase`, `t`, …, and for v14 the per-call `ksp11_servo_target` (calls, 3) / `_valid` / `_u` / `_dist` / `_g`.
- So **no logging patch and no GPU re-run.** Everything below is from the original F13 / F14 cells; they "reproduce" trivially because they are the same trials.
- Script: `k7/k11/k14/reloc_geom.py` (CPU, ≈ 1 min); output `k7/k11/k14/reloc_geom.json`.

**Definitions** (as you specified):
- o = `to_pos − from_pos` (xy) of the relocated object; ô = o / |o|; p_obj = `to_pos` xy (= `obj_pos` at the first rollout step).
- The close step is the first rollout step (phase 1) whose executed gripper command closes: env action dim 6 > 0 (robosuite −1 open / +1 close), which is the policy's dim 9 after the normaliser. If it never closes, I use the last step.
- e_close = `eef_pos` xy at that step. c = ((e_close − p_obj) · ô) / |o|; perp = |(e_close − p_obj) − c|o|ô|.
- **c_p** uses the prompt demo's own start xy of the same object (`k11_labels/chain_heldout` `obj_pos[0]` of `prompt_episode_uid`; 500 / 500 found) in place of `from_pos`.
- An extra split that turned out necessary: **is the first close near the relocated object?** That is, the nearest object to e_close at that step is the relocated one. In Chain tasks the first close is often an earlier stage on another object (drawer handle, bowl, …). For those episodes c measures the distance to an object the policy was not reaching for.

Bins of c: [−1.5, −1.25, −1, −0.75, −0.5, −0.25, 0, 0.25, 0.5, 0.75, 1]. Values outside the range are clipped into the end bins.

### 2a. 8 cm ind, 500 episodes per run

| run | split | n | c median | **c_p median** | perp_p median (m) | c_p histogram |
|---|---|---|---|---|---|---|
| L2 `k13F_l2` | all | 500 | −0.34 | −0.34 | 0.026 | 110 21 23 44 88 99 65 25 6 19 |
| | success | 60 | −0.09 | −0.11 | 0.015 | 5 1 1 2 9 20 9 3 1 9 |
| | failure | 440 | −0.39 | −0.39 | 0.026 | 105 20 22 42 79 79 56 22 5 10 |
| | **first close near reloc obj, success** | 45 | −0.06 | **−0.05** | 0.008 | 0 0 0 1 6 18 9 3 0 8 |
| | **first close near reloc obj, failure** | 271 | −0.24 | **−0.23** | 0.014 | 6 6 12 31 74 71 51 15 4 1 |
| | first close elsewhere, failure | 169 | −1.66 | −1.53 | 0.083 | 99 14 10 11 5 8 5 7 1 9 |
| v14 `k14F_v14` | all | 500 | −0.36 | −0.34 | 0.033 | 108 25 28 51 75 94 61 22 6 30 |
| | success | 49 | −0.18 | −0.19 | 0.055 | 5 4 0 3 10 10 3 2 1 11 |
| | failure | 451 | −0.39 | −0.37 | 0.033 | 103 21 28 48 65 84 58 20 5 19 |
| | **first close near reloc obj, success** | 28 | −0.06 | **−0.05** | 0.014 | 0 1 0 0 6 9 2 1 0 9 |
| | **first close near reloc obj, failure** | 251 | −0.19 | **−0.20** | 0.017 | 2 10 15 36 49 74 51 12 1 1 |
| | first close elsewhere, failure | 200 | −1.30 | −1.27 | 0.080 | 101 11 13 12 16 10 7 8 4 18 |

- First close near the relocated object: L2 **316 / 500 (63 %)**, v14 **279 / 500 (56 %)**. Never closed: 15 / 13.
- |o_p| median 0.082 m. The prompt demo's start pose ≈ the canonical `from_pos`, so c ≈ c_p everywhere.

**Reading.**
1. **When the arm goes for the relocated object, it gets there: it does not go to the prompt's location.** On the failures whose first close is at the relocated object, c_p is centred at **−0.2**: the closing point is ≈ 20 % of the 8 cm (≈ 1.6–1.9 cm) short of the new position, back toward the prompt's position, with ≈ 1.5 cm perpendicular error. The successes sit at −0.05. Only 6 + 6 + 12 (L2) / 2 + 10 + 15 (v14) of these failures have c_p < −0.75 ("went to the old place").
   - So the 8 cm failure is mostly **a ~2 cm undershoot at the grasp plus later-stage failure**, not "the prompt prior wins".
   - L2 and v14 look alike here; v14 is not closer (−0.20 vs −0.23).
2. **37 % (L2) / 44 % (v14) of episodes close first somewhere else.** c there is ≈ −1.3 to −1.7 with a large spread, which only says the first close was not at the relocated object. That is often a legitimate earlier stage (another object), sometimes a wrong-object grasp. The next step to separate the two is the stage / `grasped` arrays (which object is grasped first vs. the task's first stage); I have not done that yet. v14 has 41 more such episodes than L2.

### 2b. Clean cells, c_p with the prompt's object start

- Object = the one the 8 cm cell relocates for the same task / init. o_p = its initial xy − the prompt demo's start xy.
- **|o_p| median is only 0.017 m.** In clean, the eval init and the prompt demo put the object within ≈ 2 cm of each other, so c_p divides by ≈ 1.7 cm and is dominated by noise.
- The numbers, for the record (n, c_p median):

  | run | all | success | failure |
  |---|---|---|---|
  | L2 | 500, −0.12 | 308, −0.07 | 192, −0.21 |
  | v14 | 500, −0.10 | 184, +0.07 | 316, −0.20 |

- **Not informative.** There is no displacement to measure in clean.

### 2c. v14 eval-time perception error (where the servo's X_target lands)

- Per call with `ksp11_servo_valid`: |X_target_xy − `to_pos`_xy| and |X_target_xy − the nearest object's current xy| (`obj_pos` at that step).
- I take the median per episode, then summarise across episodes (median / mean, m).

| split | n ep | to relocated obj (median / mean) | to nearest obj (median / mean) |
|---|---|---|---|
| all, before first close | 500 | 0.084 / 0.094 | **0.045** / 0.051 |
| all, after first close | 487 | 0.151 / 0.161 | 0.053 / 0.067 |
| success, before | 49 | 0.106 / 0.103 | 0.059 / 0.064 |
| success, after | 49 | 0.187 / 0.210 | 0.119 / 0.117 |
| failure, before | 451 | 0.080 / 0.093 | 0.043 / 0.049 |
| failure, after | 438 | 0.147 / 0.155 | 0.049 / 0.062 |

**Reading.**
- At eval the servo's target point is **≈ 4.5 cm from the nearest object** (median, before the first close) and 8 cm from the relocated object. That is the same order as the 8 cm relocation itself.
- The active candidate is not always the relocated object (its key state may be the drawer / the place target), so "to relocated obj" overstates the error. "To nearest obj" is the fairer number.
- Successes are *not* better: before-close 5.9 cm vs 4.3 cm for failures. The successful episodes do not depend on an accurate servo target. Even so, removing the target hurts: v14 knockout corr gives clean 19.6 vs 36.8, and reloc 8 cm 3.6 vs 9.8. The policy has learned to rely on the shift being there.
- Combined with the probe (training distribution, pending), this says the matcher's point is ≈ 4–5 cm off at eval.

### 2d. "First close near the relocated object, failure": was the object grasped at all? (Fable 5021bfa item 1)

Method:
- `grasped[:, relocated object]` over the rollout (phase 1).
- "stages reached" = the max number of stage predicates true at once (`stage_values`). Each Chain task has 3.
- Script `k7/k11/k14/reloc_geom_2de.py`; output `reloc_geom_2de.json`.

| run | split | n | c_p median | stages reached (count: n) |
|---|---|---|---|---|
| L2 | near, failure, **never grasped** | 103 | **−0.41** | 0: 51, 1: 50, 2: 2 |
| L2 | near, failure, grasped (later stage failed) | 168 | −0.14 | 1: 116, 2: 52 |
| L2 | near, success, grasped | 44 | −0.04 | 2: 28, 3: 16 |
| v14 | near, failure, **never grasped** | 87 | **−0.48** | 0: 54, 1: 32, 2: 1 |
| v14 | near, failure, grasped (later stage failed) | 164 | −0.10 | 1: 116, 2: 48 |
| v14 | near, success, grasped | 26 | −0.04 | 2: 12, 3: 14 |

(Near and success but never grasped: 1 / 2 episodes, i.e. a stage that needs no grasp.)

**Reading.**
- About 38 % (L2) / 35 % (v14) of the near-object failures are **missed grasps**. Those have the larger undershoot: c_p −0.41 / −0.48, ≈ 3.5 cm of the 8 cm, toward the prompt's position.
- The other ≈ 62 % / 65 % grasp the object (c_p −0.14 / −0.10, ≈ 1 cm) and fail at a later stage. Usually one stage was done, i.e. the place / second sub-task.
- So the undershoot costs grasps. Even when the grasp succeeds, most 8 cm episodes still fail later.

### 2e. "First close elsewhere": legitimate earlier stage vs wrong object (Fable 5021bfa item 2)

Rule:
- From `grasped`, take the first object ever grasped in the rollout.
- **Other object first, then progress**: a different object is grasped first and ≥ 1 stage is reached (or the relocated object is grasped later). This is a legitimate earlier stage.
- **Other object grasped, no progress**: a different object is grasped first and 0 stages are reached. This is a wrong-object grasp.
- **No grasp at all**: the gripper closed but nothing was grasped.
- **Relocated object grasped later**: the relocated object is the first one grasped, after an earlier close on nothing.

| run | outcome | other object first, then progress | other object grasped, no progress (wrong object) | no grasp at all | relocated object grasped later |
|---|---|---|---|---|---|
| L2 | failure | 78 (c_p −1.70) | **21** (−2.13) | 57 (−1.38) | 13 (−0.89) |
| L2 | success | — | — | — | 15 (−0.64) |
| v14 | failure | 83 (−1.46) | **32** (−1.79) | 69 (−1.11) | 16 (−0.38) |
| v14 | success | — | — | 2 | 19 (−0.50) |

**Reading.**
- Of the "elsewhere" failures, the largest group is a legitimate earlier stage on another object (78 / 83). Wrong-object grasps with no progress are a minority: L2 21 = 4 % of all 500, v14 32 = 6 %.
- Closes that grasped nothing are 57 / 69. Their c_p (−1.1 to −1.4) puts them closer to the old position than to the new one, so part of them may be "went to the old place and closed on air". They need the ee path to tell apart; I have not looked.
- v14 has more wrong-object (+11) and no-grasp (+12) episodes than L2.
