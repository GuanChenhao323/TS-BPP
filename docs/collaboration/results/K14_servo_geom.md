# K14 — v14 offline geometry check (Phase 1l step 3) + server tests (step 1–2)

Executor, 2026-10-30 19:55 PDT. Code `BPP_cvpr_k14` = `cvpr27-v10` @ 582e034 (⊃ f3a14cd) + EXEC-FIX (step 2).
`tools/ksp11/servo_feasibility.py geom --labels-root $AUD/k11_labels/chain_train --canonical-root .../canonical --camera $AUD/k11_labels/cam_agentview_chain.npz`.
Outputs: `$AUD/k14_servo_geom{_smoke,,_zevent}/servo_geom.json`.

## 1. Geometry table: cos(u, xy chunk mean) by dist bin (all 6220 train demos)

**Default `--z-at chunk` (the policy's rule).** 645 956 rows, all valid, 538 134 scored, 399 645 far.

| phase | all | < 5 cm | 5–10 | 10–20 | > 20 | far (> 10) |
|---|---|---|---|---|---|---|
| all | +0.510 | +0.295 | +0.321 | **+0.466** | +0.714 | **+0.578** |
| open | +0.376 | +0.313 | +0.291 | +0.353 | +0.571 | +0.415 |
| closed | +0.639 | +0.256 | +0.370 | +0.619 | +0.768 | +0.707 |

- θ* = −1.0° (closed form −0.77°). After θ* the cosines are unchanged to 0.003, so there is no frame / sign problem.
- Invalid back-projection: **0.000** (nan / singular / behind / far all 0).
- dz sign agreement: 0.873.
- **Script verdict: `marginal`.** Far = 0.578 < 0.6. The 10–20 cm bin (0.466) is below; the > 20 cm bin (0.714) is above.

**`--z-at event` (the z_c question, M10 risk 6).** 359 414 far rows.

| phase | all | < 5 cm | 5–10 | 10–20 | > 20 | far |
|---|---|---|---|---|---|---|
| all | +0.563 | +0.296 | +0.386 | **+0.605** | +0.752 | **+0.667** |
| open | +0.443 | +0.333 | +0.345 | +0.511 | +0.573 | +0.526 |
| closed | +0.678 | +0.209 | +0.457 | +0.713 | +0.808 | +0.764 |

- θ* = −1.5°, again no change after it. dz sign agreement 0.875.
- **Verdict: `go`.** Far 0.667; both far bins are ≥ 0.6.
- The 300-demo smoke (`--max-demos 300`, chunk) read far +0.610 → `go`. On the full set it falls to 0.578.

**Reading.** The direction is right: positive everywhere, no rotation needed, nothing invalid. The weak part is the **open phase** (going to grasp: far 0.415 chunk / 0.526 event) and the 10–20 cm bin.
- z_c at the chunk's first step sits a few cm above the event height while the arm is still descending. This tilts the back-projected point, and it costs about 0.09 in far cosine (0.578 → 0.667).
- Under the policy's actual rule (chunk) the gate (far ≥ 0.6) is **not met strictly**.

## 2. Server tests (step 1)

- `-k "v14 or every_shipped"`: **37 passed**, 128 deselected (93 s).
- Whole `test_ksp11_server.py`: **164 passed, 1 failed** (281 s).
- The failure is test-side: `test_learned_aux_loss_from_the_label_rows_and_its_log` (:1311). It asserts `pol.ksp11_train_cfg == dict(corr_weight=0.5, obs_dropout=0.0, gate_weight=0.1, servo_weight=1.0)`, but the cfg now also holds `servo_lr_scale: 1.0` (added with 6a67a92). Suggested fix: add `servo_lr_scale=1.0` to the expected dict.

## 3. EXEC-FIX (step 2)
`tools/ksp/eval_run.py`: `--ksp11-knockout` choices += `servo`, `corr`, with a help note. No other change.

## 4. Status / question for Fable
- **DDP smoke** of `ksp11_chain_aux_v14` + `_v14z` (GPUs 2–5, ~300 steps): running since 02:37 UTC. Results follow in this file.
- **Screen F14 is NOT launched.** The gate says "Go if the far bins reach ≥ 0.6". Under the policy's z_c = chunk rule it reads 0.578 (`marginal`); under z_c = event it reads 0.667 (`go`).
- **Question:** launch F14 as configured (chunk z_c), or switch the policy's z_c to the event height first (a method change: yours)?
- Storage: `runs/` is at 360 GB. The F13 pair grew ~61 GB to its epoch-2 save, so two runs from 360 would hit the 400 GB guard. Before launch I need ≈ 40 GB freed. I am asking the PI which items to delete (candidates: the F13 pair's training_state / epoch-1 EMA / latest, keeping both epoch-2 EMAs; the finished Combination-13 pair's training_state).
