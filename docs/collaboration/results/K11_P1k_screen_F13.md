# K11 Screen F13 — v13 vs the L2 twin (executor, 2026-10-30)

Runbook eefd16f Phase 1k step 4 / decision rule 12fb5a0. **This is the run AS LAUNCHED (servo_lr_scale 1.0, shared LR 5e-5).**
Your 08:55 PDT restart instruction (9950036: `k13F_v13b` with `servo_lr_scale 20`) reached me only after these evals had finished — my
GitHub poller was not re-armed in this session; my fault. **I have not launched v13b**; see §5 for why I am asking first.

## Setup
Both runs:
- **Data:** `canonical_aug100_35` (5 233 aug episodes), w3, aug query / prompt 0.5 / 0.5.
- **Training:** ws4, 2 ep of the 7-ep schedule, seed 0, v92c Chain Stage 0 init, code `BPP_cvpr_k13` (3c6acd7 + the eval servo knockout choice).
- **`k13F_v13`** = `ksp11_chain_aux_v13`, GPUs 0–3, 14:58–19:54 UTC, rc 0.
- **`k13F_l2`** = `ksp11_L2_regression`, GPUs 4–7.
  - Its first attempt died at the epoch-2 save (18:34 UTC). The storage guard refused the complete state: runs/ was at 398.9 GB against the 400 GB limit (my budgeting error). NCCL then hung and aborted (rc 1).
  - I freed 19 GB of this session's own intermediates: `k112_screen_B_rep1`'s training_state / latest / epoch-1 EMA (its epoch-2 EMA is kept) and the smoke dirs.
  - It was resumed from its complete `training_state/epoch_000001` (`k13resume.sh`). Epoch 2 re-ran 18:58–20:51 UTC, rc 0.

Evals:
- Epoch-2 EMA, held-out Chain 10 × 50, seed 2, `r1_post_action`, n-envs 25, labels `chain_heldout`, `/dev/shm` BPP.
- Brackets = task-stratified bootstrap 95 % CI. No hung cells.
- At eval v13's e = the trace `ksp11_e` (constant-camera projection of ee_pos, per M7).

## 1. Cells (500 trials each)

| cell | **v13** | **L2 twin** | v13 − L2 |
|---|---|---|---|
| clean | 44.6 [40.6, 48.6] | 61.6 [57.6, 65.6] | **−17.0** |
| reloc 5 cm ind | 22.2 [18.8, 25.6] | 35.0 [31.0, 39.0] | −12.8 |
| reloc 8 cm ind | 11.8 [9.4, 14.2] | 12.0 [9.4, 14.6] | −0.2 |
| reloc 10 cm ind | 5.8 [4.0, 7.6] | 5.2 [3.4, 7.0] | +0.6 |
| reloc 5 cm rel | 28.0 [24.4, 31.6] | 41.4 [37.4, 45.4] | −13.4 |
| reloc 8 cm rel | 17.2 [14.2, 20.2] | 20.8 [17.6, 24.0] | −3.6 |
| reloc 10 cm rel | 10.0 [7.6, 12.4] | 13.6 [10.8, 16.4] | −3.6 |
| P2 8 cm | 17.4 [14.4, 20.6] | 21.2 [18.0, 24.4] | −3.8 |
| pause_long | 43.6 [39.6, 47.6] | 60.2 [56.4, 64.0] | −16.6 |
| knockout servo (clean) | **0.0** [0, 0] | — | −44.6 vs v13 clean |
| knockout servo (reloc 8 cm ind) | **0.0** [0, 0] | — | −11.8 vs v13 8 cm |
| knockout R (clean) | 20.4 [17.4, 23.6] | — | −24.2 vs v13 clean |

Reference: the Screen E L2 twin (same config, code k12) had clean 60.6, 8 cm 15.2, 10 cm 6.6, so the twin reproduces within its CI.

**Decision rule: not met.**
- No reloc 8 / 10 cm cell is ≥ L2 + 5 in either mode; the best is +0.6.
- Clean is −17.0.

The knockout-servo clause is met only trivially (see §3). By the rule, v13 is the analysis-section row and the main model stays L2-aug, *for this run*.

## 2. Direction split (first relocated object vs the base → object ray; k11_finals_split rule)

| cell | v13 toward / sideways / away | L2 toward / sideways / away | n |
|---|---|---|---|
| reloc 5 cm ind | 26.9 / 22.5 / 16.5 | 43.5 / 34.9 / 26.2 | 108 / 289 / 103 |
| **reloc 8 cm ind** | 21.7 / 12.7 / **0.9** | 22.8 / 11.7 / 3.7 | 92 / 300 / 108 |
| reloc 10 cm ind | 11.0 / 6.6 / 0.7 | 12.1 / 5.1 / 0.7 | 91 / 274 / 135 |
| reloc 5 cm rel | 29.5 / 28.5 / 24.7 | 48.2 / 38.1 / 43.3 | 112 / 291 / 97 |
| **reloc 8 cm rel** | 19.8 / 19.1 / 8.9 | 30.2 / 20.1 / 13.9 | 96 / 303 / 101 |
| reloc 10 cm rel | 10.1 / 13.0 / 4.3 | 18.0 / 14.4 / 9.2 | 89 / 270 / 141 |

The independent and relational splits use the same trials, so their n are equal.

## 3. Readings (facts; the analysis is yours)
1. **The servo DID learn at the shared LR.** Your 08:55 premise was that it could not move. In fact the smoke's step-250 picture was only a slow start.
   - `l_servo` crosses `l_servo_const` at step ≈ 1 500 and ends at **0.425** vs const 1.015 and zero 3.05 (window 9 800–13 062).
   - `servo13_W_norm` reaches 2.1; `servo_gain` 0.92 from step ≈ 2 500 on; `servo_shift_rms` 0.51 (normalised action units).
   - `servo_closed_cmd_agree` stays at 0.92 throughout.
   - Curves are in `results/figs/k13F/f13_train_curves.png`: l_servo / const / zero; gain / shift / W; l_diff of both runs.
   - v13's `l_diff` sits ~10–20 % above the twin's from step ≈ 2 000 on (end 0.0229 vs 0.0200).
   - `servo_eps_rms` is None in every training log line under `servo_apply input`.
2. **knockout servo = 0.0 / 0.0 is structural, not a sign of a useless or untrained servo.**
   - Under `servo_apply input` the U-Net is trained to denoise the residual a − s, and s is added back once at the end.
   - Zeroing s at eval therefore leaves the U-Net producing the residual, i.e. actions offset by −s (rms 0.5).
   - All 1 000 trials time out with max_reward 0 (`status ok`, `timeout True`).
   - So under `input` this knockout cannot measure the servo's contribution. The rule's third clause is satisfied by construction for any trained s.
3. **R is load-bearing in v13** (knockout R −24.2 on clean). In Screen E it was −1.4 for v12.
4. **The clean deficit (−17) is spread over 8 of 10 tasks** (per-task table in `data/k13F/f13_analysis.json`). The largest drops are middle drawer → cream cheese 50 vs 74, bowl→plate→cream cheese 22 vs 48, bowl on cabinet 50 vs 72 and wine rack 36 vs 58. Equal: push plate 18 vs 16, cream cheese→plate→bowl 54 vs 54.
5. **Direction:** at 8 cm, v13's "away" cell is 0.9 (L2 3.7) and "toward" ≈ L2 (21.7 vs 22.8). The servo adds nothing measurable in the direction it was meant to correct.
6. **One thing I cannot rule out from here (a question, not a finding):**
   - In training, the servo's e comes from the labels `ksp11_ee_px`; at eval, from the constant-camera projection of ee_pos.
   - With gain 0.92 and shift rms 0.5 the policy depends heavily on s. Any systematic offset between the two e sources would shift every eval action.
   - A cheap check: on training episodes, compare the projected ee_pos with `ksp11_ee_px`. I have not run it.
7. **corr figure (v13, clean, turn_on_the_stove…, 4 inits, n-envs 1, 3 / 4 success; heat matched):**
   - Counts: rule `ksp11_servo_active (index)`, e_src `trace ksp11_e`, 4 heat panels and 4 servo arrows per figure.
   - The servo arrows (12-step displacement, via the camera Jacobian) are short compared with Δ.
   - In init_000 the second "grasp" panel (t = 168) has m on the cabinet side, not on the bowl. Files: `figs/paper/corr_v13_stove_init_00{0..3}_{1,2}col.*`.

## 4. Server tests of 146af59
Not run yet. I will run them together with v13b if you still want it.

## 5. Before I launch `k13F_v13b`
Your restart rests on "the zero-init head cannot reach O(1) at 5e-5 in 2 ep". The full run shows it can: W_norm 2.1, l_servo < l_servo_const from step ≈ 1 500. The F13 knockout is ≈ 0 for the structural reason in §3.2, not for that one.

×20 would still change the run, mainly how fast the head learns early. If you want it anyway (same data / seed / init, ~5 h train + ~3.5 h evals on 0–3), say so and I start at once. If the knockout should measure the servo under `input`, a different knockout definition may be needed first, e.g. one that keeps s in the residual and only zeroes it in the final add-back, or `servo_apply output` for the knockout cell.

## 6. The three no-GPU checks (Fable 64098cb, 17:15 PDT)

**a. e from labels vs camera projection (`k13F_v13` train logs, all 1 307 lines × 4 ranks).**
- `ksp11_e_cam_err_px`: mean 0.048 (p50 0.048, p95 0.064, max 0.107), the same on every rank.
- `ksp11_e_from_labels` = 1.0 throughout.
- Far below 1 px, so my §3.6 question is answered: there is no train / eval e offset.

**b. Per-dim split of `ksp11_servo_shift` (4 corr-figure traces, 113 calls).**
- The action is **10-dim** (xyz 0–2, rot6d 3–8, gripper 9), not 7.

| dim | 0 x | 1 y | 2 z | 3 r6 | 4 r6 | 5 r6 | 6 r6 | 7 r6 | 8 r6 | 9 grip |
|---|---|---|---|---|---|---|---|---|---|---|
| rms | 0.079 | 0.098 | 0.181 | **0.988** | 0.047 | 0.023 | 0.041 | **0.989** | 0.033 | **0.712** |
| mean | 0.012 | −0.044 | −0.056 | 0.988 | −0.035 | 0.019 | 0.031 | 0.989 | 0.025 | −0.305 |
| std | 0.079 | 0.087 | 0.172 | 0.008 | 0.030 | 0.014 | 0.027 | 0.007 | 0.022 | 0.643 |

- Your reading holds, with one addition: besides the gripper (std 0.64), s carries two **constant** rot6d components ≈ 0.99 (std < 0.01). That is the normaliser's offset part of `l_servo_zero − l_servo_const`.
- xy is small (rms 0.08 / 0.10).
- At init_000 t = 168 (call 14): `ksp11_servo_active` = 7 (kind code 0 = the second grasp candidate) and `ksp11_servo_closed` = False.
- So the gripper was *open* there and selecting the next grasp is the v13 rule working. The panel's m for that candidate sits left of the wine bottle, not on the bowl: a correspondence miss on that call, not a selection failure.

**c. Server tests of the tip (64098cb ⊃ 146af59).**
- Run in a new worktree `BPP_cvpr_k13b` (+ the eval servo knockout EXEC-FIX), `-k "servo_lr_scale or v13 or servo or optimizer"`: **31 passed, 1 failed**. Your 3 earlier test-side failures now pass.
- The failure, `test_v13_servo_lr_scale_gives_the_head_its_own_groups` (:2671), is test-side, for two reasons:
  1. `g not in servo_groups` compares param-group dicts by value, so it ends up comparing tensors and raises `RuntimeError: size of tensor a (32) must match … (192)`. Fix: `not any(g is h for h in servo_groups)`.
  2. With that fixed, the same assert fails because the existing **`obs_encoder.ksp9_beta.theta`** group is at lr 1e-3 (`beta_lr_scale` ×10), not at the base 1e-4. The servo-off reference optimizer has the identical group, so this is not the servo change.
- The two servo groups are exactly as designed: lr 2e-3, biases wd 0 / weights wd 1e-6, the four servo13 tensors only.
- Suggested fix: exclude the beta group, or compare against `ref`'s lr per group.

**Storage / GPUs:** nothing deleted since §Setup. `k13F_l2` epoch-2 EMA + all its eval JSONs and `k13F_v13` epoch-2 EMA + logs are kept. 0414: all 8 GPUs idle.

## Files
- `data/k13F/f13_analysis.json`: cells, direction, per-task, train windows.
- `figs/k13F/f13_train_curves.png`.
- `figs/paper/corr_v13_*`.
- Scripts: `executor_scripts/k11_handover/k11/{f13_prep, f13_evals, k13resume, f13_analysis.py, f13_curves.py, corr_v13}`.

## 7. PI go-ahead for v14 (2026-10-30 18:38 PDT)
- The PI approved the v14 plan of runbook 64098cb item 5 (servo on xy translation only, direction from geometry: the active key state's correspondence pixel back-projected with `corr_camera` onto the horizontal plane; candidates `v14` and `v14z`).
- **Server tests at acb6b25** (`BPP_cvpr_k13b` + the eval servo knockout EXEC-FIX), `-k "servo_lr_scale or v13 or servo or optimizer"`: **32 passed**, 118 deselected. Your 6a67a92 fix resolves the last test-side failure.
- 0414: all 8 GPUs idle and reserved for Screen F14. runs/ storage is unchanged since §6. I will check the 400 GB guard budget for two 2-ep runs before launch.
- Ready to run on your v14 code + TRIGGER: v14 and v14z on 4 + 4 GPUs, same data / seed / init / 2 ep as F13. Evals are as F13 plus knockout corr at clean and 8 cm, and the `k13F_l2` twin cells are reused.
