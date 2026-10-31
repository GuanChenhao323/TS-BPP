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

## 5. DDP smoke under the chunk z_c rule (Phase 1l step 4; 2 GPUs each, stopped by PID at step 301 / 311)
All checks pass, except z_c, which this rule does not test:
- No unused-parameter error. `validate_optimizer_parameters` raised nothing. No prompt-`ee_pos` vs `ee_pos_chunks` ValueError (1e-3 check).
- The Traceback in `train.out` is only the launcher's, from my PID stop.
- `warm_start.json`, against `k13F_v13`: missing += exactly `servo14.{fc1.weight, fc1.bias, fc2.weight, fc2.bias, theta}`; − the 4 `servo13` keys; unexpected [].
- Normaliser line: `ksp11 servo v14: action normaliser scale dims 0-2 [1.06667 ×3], offset 0`. This equals `normalizer.params_dict.action.scale[:3]` = 1.0667 in the init checkpoint.
- **Step 0**: `l_servo` = `l_servo_zero` (v14 0.07465 / 0.07465; v14z 0.21458 / 0.21458). W_norm 0, θ 0.

| step | run | l_servo | l_servo_zero | l_servo_const | W_norm | θ° | valid | closed | dist m | cos_far | ratio_far | κ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | v14 | 0.0747 | 0.0747 | 0.0730 | 0 | 0 | 1.00 | 0.44 | 0.122 | — | — | 0.119 |
| 151 | v14 | 0.1691 | 0.1696 | 0.1657 | 0.0014 | 0.003 | 1.00 | 0.28 | 0.115 | 0.31 | 0.020 | 0.136 |
| 301 | v14 | 0.1235 | 0.1250 | 0.1167 | 0.0044 | 0.015 | 1.00 | 0.50 | 0.138 | 0.70 | 0.161 | 0.067 |
| 1 | v14z | 0.2146 | 0.2146 | 0.2049 | 0 | 0 | 1.00 | 0.44 | 0.122 | — | — | 0.119 |
| 161 | v14z | 0.2269 | 0.2275 | 0.2223 | 0.0021 | 0.004 | 1.00 | 0.43 | 0.153 | 0.45 | 0.059 | 0.067 |
| 311 | v14z | 0.1113 | 0.1120 | 0.0981 | 0.0061 | 0.014 | 1.00 | 0.52 | 0.130 | 0.23 | 0.039 | 0.043 |

- `servo_valid_frac` 1.00 throughout. `servo_closed_frac` 0.28–0.54; one batch at 0.28, the rest are in 0.3–0.6. `servo_closed_cmd_agree` 0.85–0.96.
- `servo_dist_mean` 0.08–0.19 m, which is plausible.
- `l_servo_zero` (servo dims only) is 0.04–0.29 (v14) / 0.10–0.24 (v14z). That is in the expected 0.1–0.5 range, not ≈ 3 as in F13, so risk (d) is OK.
- After 300 steps, `l_servo` < `l_servo_zero` in every logged batch, and W_norm grows monotonically. The gain is still tiny (g ≈ 0.005, ratio_far ≤ 0.36), as a zero-init head at step 300 should be.
- `servo_cos_far` is noisy per batch: −0.22 to 0.70 (v14) and 0.23 to 0.69 (v14z).
- The smoke dirs `k14_smoke_v14{,z}` are scratch: no checkpoints, to be deleted after the M11 re-smoke.
- Waiting for the M11 merge (`servo_z_at: event`). F14 stays on HOLD. Storage waits for the PI.

## 6. M11 (servo_z_at event): tests pass, F14 BLOCKED on GPUs (2026-10-31 00:50 PDT)
- The A100 jump host refused SSH from ≈ 23:50 to 00:11 PDT. After that:
  - F13 intermediates deleted (PI approved): both `training_state`, both epoch-1 EMAs, both `latest`. Kept: `k13F_v13` / `k13F_l2` epoch-2 EMAs and every eval JSON / log. runs/ 321 → 287 GB.
  - The `k14_smoke_v14{,z}` scratch dirs were deleted too.
- Code `BPP_cvpr_k14` = 83f3255 + the knockout EXEC-FIX. Both yamls pin `servo_z_at: event`.
- Server tests: `-k "v14 or every_shipped"` **39 passed**; whole file **167 passed**, 0 failed.
- **50-step smoke OOM'd on both runs. This is not a code problem.** Since **06:32 UTC (23:32 PDT 10-30)** another job has been running on **all 8 GPUs of 0414** at ≈ 53 GB each. It is `k112_readout_all_screen_restart_20261031`: variant `ksp11_v112_readout_all`, 7 epochs, ws8, code `/home/guanchenhao/BPP_cvpr_readout_10fed57`, launched by `tools/experiments/readout_runtime_probe.py`. Neither I nor Fable's runbook launched it. At 00:46 PDT it was at step ≈ 3000.
- My smoke ranks then hit `torch.OutOfMemoryError` (`Process 3165551 has 52.38 GiB` on the same GPU). The OOM'd smoke dirs `k15_smoke_v14{,z}` were deleted.
- I am not touching that run. **Screen F14 cannot start until 0414's GPUs are free.** Asking the PI who owns it and whether F14 waits or moves.

## 7. For the PI: the 0414 job's ETA, the A100 host, and A100 feasibility (2026-10-31 01:05 PDT)

**(a) `k112_readout_all_screen_restart_20261031` ETA.**
- Its queue (`queue_readout_0414.py`, docstring: "full preflight -> eight GPUs -> 2 epochs -> clean eval") uses `stop_after_epoch: 2`, `world_size 8`.
- Training started 06:32 UTC. Epoch 1 completed at about 07:59 UTC = **3509 steps/epoch**, ≈ 40 steps/min. At 08:01 UTC it was at step 3558.
- Expected end of epoch 2 + state save: **≈ 09:30 UTC (02:30 PDT)**.
- Then the queue runs a **clean eval**. It needs 243 successes to pass, and the trial count is set by the job's reference eval. My guess is ≈ 1 h on 1 GPU, so all 8 GPUs are free by **≈ 10:30 UTC (03:30 PDT)**.
- Its status says `formal_training_started=False`. A follow-up "formal" run by its owner is possible; I can't see one queued.

**(b) A100 host `nvidia-smi` (08:05 UTC): no GPU is free, and none of OUR runs are there.**

| GPU | mem used | util | owners |
|---|---|---|---|
| 0 | 22.8 GB | 100 % | other users' jobs |
| 1 | 4.7 GB | 37 % | other users' jobs |
| 2 | 31.0 GB | 0 % | other users' jobs |
| 3 | 35.7 GB | 0 % | other users' jobs |
| 4 | 8.3 GB | 0 % | other users' jobs |
| 5 | 25.0 GB | 100 % | other users' jobs |
| 6 | 17.5 GB | 98 % | other users' jobs |
| 7 | 8.8 GB | 37 % | other users' jobs |

- The processes belong to the users dengboyuan (RL training jobs), ningjiahong (sglang servers) and chenhaoyu (a policy server).
- One F14 rank needs ≈ 54 GB, so under "never share a GPU" no A100 GPU qualifies.

**(c) Can A100 prepare `k14F_v14`?** No:
- The data does not fit. `canonical_256` is 845 GB, `canonical_aug100_35` 354 GB and `canonical_256_aug100_35` 1.2 TB: ≈ 2.4 TB in total. The A100 `/data` has **179 GB free** and `/` is 100 % full (634 MB free).
- Everything else is missing too: we only have 1.2 GB under `/data/guanchenhao` (tmp / torch_cache / ts_bpp). There is no env (`bpp-cu128` is 11 GB), no BPP root, no labels, no v92c warm start, no DINOv3 weights.
- **Conclusion: F14 cannot move to the A100 host.** It waits for 0414.

**Plan:** a watcher checks 0414 every 5 min. When the readout queue has exited and the GPUs are free, I run the 50-step `servo_z_at: event` smoke (its checks are still pending). If it passes, I launch `k14F_v14` + `k14F_v14z` at once (4 + 4), per runbook d61b332 item 2.

## 8. M11 event smoke passed; `k14F_v14` launched; `k14F_v14z` waits for one GPU (2026-10-31 02:50 PDT)

**0414 state at 09:09 UTC.**
- The readout queue finished training and is in `clean_evaluation` on **GPU 0 only** (≈ 4.4 GB).
- Its script `queue_readout_0414.py` says "Never starts formal training". After the eval it only writes `screen_passed`/`screen_failed`. So GPUs 1–7 will not be reclaimed by it.
- GPU 6 intermittently shows ≈ 2.3 GB at 17–42 % util, but no process is visible from our container: someone else's job. I treat GPU 6 as **not free**.

**50-step `servo_z_at: event` smoke** (`k15_smoke_v14{,z}`, ws2, GPUs 2,3 / 4,5, 09:10–09:32 UTC, 61 steps each):

| check | v14 | v14z |
|---|---|---|
| step-0 `ee_events` vs `ee_pos_events` (1e-3, ValueError otherwise) | passed: no ValueError, trained to step 61 | passed |
| `servo_zc_event_frac` (want 0.8–1.0) | **1.00** at every log step | **1.00** |
| `servo_valid_frac` | 1.00 | 1.00 |
| `servo_dist_mean` (steps 1–61) | 0.078 – 0.188 m | same |
| `servo_cos_far` (steps 21–61) | 0.49 – 0.69 | same |
| `servo_ratio_far` at step 61 | 0.0062 (still ramping from zero-init) | 0.0062 |
| `l_servo` vs `l_servo_zero` | equal to 1e-4 (≈ zero-init, as expected at 61 steps) | same |

- The only Traceback in `train.out` is accelerate's own one from the kill-by-PID at the end (`stopped by PID at step 61`).
- `n_ee_events == n_packed` is a `kf_summary` (eval-time) field (`eval.py:387`). It is not in the train log. I will check it in the first F14 eval JSON.
- Smoke run dirs deleted (scratch).

**Prepared** (`f14_prep.sh`, 09:35–09:40 UTC):
- Both runs: 7-ep schedule with `stop_after_epoch 2`, ws4, seed 0, aug w3 0.5/0.5, `n_aug 5233`.
- Encoder: `servo_version v14`, `servo_apply input`, `servo_rot learned`, `servo_z_at event`, `explicit_readout on`. `servo_dims` is `xy` (v14) or `xyz` (v14z).
- Launcher `k14train.sh` uses `CODE=/home/guanchenhao/BPP_cvpr_k14`.

**Launched** (runbook fallback "≥ 4 free → v14 first"):
- `k14F_v14` on GPUs **1,2,3,4**, port 29681, at **09:40:30 UTC (02:40 PDT)**. Dataset init was in progress at 09:47.
- `k14F_v14z` needs 4 GPUs. Only 5 and 7 are clean now. It starts as soon as GPU 0 is released by the readout eval: on **0,5,7 + 6** if GPU 6 is idle by then, otherwise it waits.
- Watchdog every 5 min: Traceback/OOM, process alive, step, `servo_cos_far`/`servo_ratio_far`, GPU 0/6 state. Ep-1 tripwire (`servo_cos_far ≤ 0.3` or `servo_ratio_far ≤ 0.2`) is armed.
- runs/ = 311 GB before launch (the readout run grew it from 287). Two 2-ep runs fit under the 400 GB guard.

**8b. `k14F_v14z` launched (2026-10-31 03:19 PDT), by rule (a) of runbook f8dee27.**
- The readout queue exited at ≈ 10:08 UTC with `screen_failed`. GPU 0 was released (6 MB / 0 %).
- GPU 6 read 12 MB / 0 % at every 1-min check from ≈ 10:08 to 10:18 UTC (≥ 10 consecutive min).
- `k14F_v14z` was launched on GPUs **0,5,6,7**, port 29682, at **10:19:03 UTC**. The pre-launch check showed all four ≤ 12 MB.
- `k14F_v14` at 10:18 UTC: step 1001 / 6531 of ep 1, ≈ 1.19 s/it, no Traceback. Ep 2 should end ≈ 14:15 UTC (07:15 PDT); v14z ≈ 40 min later.
- `k14F_v14` train-log servo stats are per batch and noisy:

  | step | `servo_cos_far` | `servo_ratio_far` |
  |---|---|---|
  | 341 | 0.55 | 0.11 |
  | 611 | 0.53 | 8.16 |
  | 891 | 0.14 | 2.15 |
  | 1001 | 0.87 | 0.42 |

  The ep-1 tripwire is applied at the end of ep 1, on a window mean.

**8c. `k14F_v14` end of ep 1 (12:12 UTC = 05:12 PDT): tripwire NOT hit; self-check `servo_cos_far > 0.5` not yet met.**
- 6531 / 6531 steps in 2:13:15 (≈ 1.22 s/it overall). `latest.ckpt` and `training_state/epoch_000001` saved; ep 2 running.
- At the ep-1 end, `train.out` has 64 `OSError: [Errno 16] Device or resource busy: '.nfs…'` tracebacks from DataLoader-worker temp cleanup. These are benign: `k13F_v13` / `k13F_l2` have the same 64 / 32. The watchdog now ignores exactly this pattern.
- Ep-1 window statistics, from rank-0 train-log rows (every 10 steps, per batch):

| steps | `servo_cos_far` mean / median | `servo_ratio_far` mean / median | `servo_g_far` | θ (deg) | `l_servo` / `l_servo_zero` | `servo_zc_event_frac` |
|---|---|---|---|---|---|---|
| 0–1000 | 0.451 / 0.455 | 1.42 / 0.52 | 0.049 | −0.15 | 0.0947 / 0.1021 | 0.821 |
| 1000–2000 | 0.468 / 0.465 | 4.07 / 2.23 | 0.116 | −0.57 | 0.0776 / 0.0935 | 0.758 |
| 2000–3000 | 0.416 / 0.424 | 4.22 / 2.28 | 0.128 | 0.04 | 0.0832 / 0.0998 | 0.817 |
| 3000–4000 | 0.471 / 0.468 | 3.38 / 1.39 | 0.138 | 1.29 | 0.0722 / 0.0920 | 0.876 |
| 4000–5000 | 0.447 / 0.438 | 3.45 / 1.32 | 0.144 | 2.01 | 0.0812 / 0.1025 | 0.812 |
| 5000–6000 | 0.451 / 0.425 | 4.49 / 1.88 | 0.143 | 2.51 | 0.0720 / 0.0929 | 0.814 |
| **all ep 1** | **0.450 / 0.452** | **3.51 / 1.57** | 0.121 | 1.00 | 0.0793 / 0.0966 | 0.813 |

- **Tripwire** (`servo_cos_far ≤ 0.3` or `servo_ratio_far ≤ 0.2`): not hit.
- **Self-check** `servo_cos_far > 0.5`: **not met at ep 1** (0.45). It has been flat at 0.42–0.47 all epoch, below the offline geometry check's 0.667.
- `servo_ratio_far` (the self-check wants ≥ 0.5) is well above 1: median ≈ 1.6–2.3, mean ≈ 3.5. With a heavy tail, the servo step's magnitude is larger than the target's on far rows. Is ratio > 1 (overshoot) expected, or should the gain saturate near 1?
- `l_servo` < `l_servo_zero` throughout (≈ −18 %). θ drifts slowly to ≈ 2.6°. `servo_valid_frac` is 1.00.
- `servo_zc_event_frac` is 0.76–0.88 during training (it was 1.00 in the 61-step smoke).
- Continuing to ep 2 per the runbook; no action taken. `k14F_v14z` is at step ≈ 4590 / 6531, with no errors.

**8d. Oracle far cosine with slow rows included, per Fable 78c31a9 item 1 (2026-10-31 05:30 PDT).**
- Command: `servo_feasibility.py geom --z-at event --cos-min-norm 0` (CPU, nice 19, ≈ 3 min each).
  - Canonical: `--labels-root chain_train --canonical-root canonical`.
  - Aug: `--labels-root chain_aug100_35 --canonical-root canonical_aug100_35`. These are the `ksp11_aug_labels_root` / `aug_root` of the prepared yaml; the aug label files exist.
- Outputs: `$AUD/k14_servo_geom_zevent_n0{,_aug}/servo_geom.json`. Both verdicts: go.

| source | `cos_min_norm` | demos | rows | far rows | **far cos (θ=0)** | far open / closed | all-rows cos | θ* |
|---|---|---|---|---|---|---|---|---|
| canonical (earlier §, reference) | 0.05 | 6187 | 538 134 scored | 359 414 | 0.667 | 0.526 / 0.765 | 0.563 | −1.5° |
| **canonical, slow rows in** | **0** | 6187 | 645 956 | 402 388 | **0.611** | 0.487 / 0.692 | 0.489 | −1.5° |
| **aug100_35, slow rows in** | **0** | 5233 | 716 769 | 439 591 | **0.626** | 0.498 / 0.710 | 0.502 | −0.5° |
| trained `k14F_v14`, ep 1 (train diag, m_soft) | — | — | 654 log rows | — | **0.450** (median 0.452) | — | — | learned ≈ 1–2.6° |
| trained `k14F_v14z`, ep 1 (train diag) | — | — | 524 log rows | — | **0.450** (median 0.461) | — | — | — |

**Reading** (by Fable's rule): oracle(aug) 0.626 ≈ oracle(canonical) 0.611 ≫ trained 0.45. The geometry ceiling does **not** explain the gap; the model's m_soft is the gap (≈ 0.16–0.18 cosine).

Per-epoch log stats requested for that case (rank-0 means; ratio as median):

| run / epoch | log rows | `servo_cos_far` mean / med | `servo_ratio_far` med | `servo_kappa_mean` | `servo_frac_far` | `servo_zc_event_frac` | `l_servo` / `l_servo_zero` |
|---|---|---|---|---|---|---|---|
| v14 ep 1 | 654 | 0.450 / 0.452 | 1.57 | 0.056 | 0.613 | 0.813 | 0.079 / 0.097 |
| v14 ep 2 (to step 7121) | 59 | 0.514 / 0.491 | 1.00 | 0.060 | 0.584 | 0.822 | 0.070 / 0.093 |
| v14z ep 1 (to step 5231) | 524 | 0.450 / 0.461 | 1.46 | 0.056 | 0.605 | 0.812 | 0.150 / 0.194 |

- `servo_kappa_mean` ≈ 0.056 is low. On the train diag it is the mean κ of the active candidate, i.e. diffuse m_soft. That is consistent with the direction gap.
- Early ep 2 of v14 shows `servo_cos_far` rising to ≈ 0.5. I will give the full ep-2 number in the F14 report.
- The NFS `.nfs` OSErrors are noted once in 8c and are benign.
- Evals start on v14's ep-2 EMA without waiting for v14z. Estimated: v14 ≈ 14:25 UTC (07:25 PDT), v14z ≈ 15:30 UTC (08:30 PDT).

**8e. `k14F_v14z` end of ep 1 (12:55 UTC = 05:55 PDT): tripwire not hit.**
- `epoch_0001_ema.ckpt`, `latest.ckpt` and `training_state/epoch_000001` saved; ep 2 running.
- Ep-1 means over 654 log rows:
  - `servo_cos_far` 0.449 (median 0.453); `servo_ratio_far` median 1.56.
  - `servo_kappa_mean` 0.056; `servo_frac_far` 0.613; `servo_zc_event_frac` 0.813.
  - `l_servo` / `l_servo_zero` 0.146 / 0.192 (−24 %; xyz servo dims, so a larger loss scale than v14).
- The direction stats are ≈ identical to v14. Same seed, and the far-cosine diag is xy.
- runs/ = 350 GB.

## 9. Storage projection for the epoch-2 saves (2026-10-31 06:10 PDT), per Fable 937ae22 item 1

**What the guard is.**
- It is an **in-code check, not a filesystem quota**. The NAS has 9.5 PB free.
- `train_ksp11.py:338` sets `training_state.storage_budget = {root: runs/, total_bytes: 400e9, reserve_bytes: 16e9}` and `keep_last: 1`.
- `epoch_resume.check_state_storage_budget` runs on rank 0 just before each training-state write. It computes `used = tree_file_bytes(runs/)`: all of runs/, everyone's runs included, in bytes. If `used + 16e9 > 400e9` it raises `RuntimeError('Insufficient space for complete state …')`. That kills the run at that point.
- Order at an epoch end (seen at ep 1): `epoch_000N_ema.ckpt` + `latest.ckpt` are written first, then the guard check, then `training_state/epoch_00000N`.
- `prune_training_states(keep_last=1)` then deletes the previous state automatically. So each F14 run's **ep-1 `training_state` (13 GB) is removed by the code itself right after its ep-2 state is written**; nobody has to delete it.
- So a guard abort at ep 2 should leave the ep-2 EMA on disk but exit the trainer with an error (no ep-2 resume state).

**Numbers** (`du -sb`, bytes; 1 GB = 1e9):
- runs/ = **374.8 GB** now. `k14F_v14` 20.9, `k14F_v14z` 20.9, of which `training_state/epoch_000001` 13.0 each; EMA / latest 3.6 each.
- Remaining guard headroom: `used` must be ≤ **384.0 GB** at each check.

| event (ETA) | `used` at the check | + 16 reserve | vs 400 | after |
|---|---|---|---|---|
| `k14F_v14` ep-2 state (≈ 14:30 UTC / 07:30 PDT) | 374.8 + 3.6 (ep-2 EMA) ≈ **378.4** | **394.4** | passes, 5.6 GB margin | +13.0 new state, −13.0 ep-1 state pruned → ≈ 378.4 |
| `k14F_v14z` ep-2 state (≈ 15:35 UTC / 08:35 PDT) | 378.4 + 3.6 ≈ **382.0** | **398.0** | **passes by only ≈ 2 GB; above 395** | ≈ 382.0 |

**⚠ Flag (> 395 GB).** The v14z check is projected at ≈ 398 / 400. Any further growth of runs/ by ≥ 2 GB before ≈ 15:35 UTC trips the guard on v14z, e.g. the readout / v12 lines, or eval outputs if written under runs/.
- What I would delete, only with the PI's ok: **`k14F_v14z/training_state/epoch_000001` (13.0 GB)**. It is the resume state of v14z's ep 1, and the code would delete it 1 min after the ep-2 save anyway. Deleting it ≥ 10 min before v14z's ep-2 end gives ≈ 15 GB margin.
- Kept: all EMAs, `latest`, every eval JSON.
- `k14F_v14`'s own ep-1 state needs nothing: it is auto-pruned at its ep-2 save, before v14z's check.
- Delete nothing until the PI's answer is in the runbook. I re-measure runs/ right before each ep-2 end and post the figure here.

## 10. F14 training done; first eval cells: **clean −22 to −25 vs the L2 twin, decision rule cannot pass** (2026-10-31 10:25 PDT)

**Training.**
- `k14F_v14`: train rc 0 at 14:31 UTC. `k14F_v14z`: train rc 0 at 15:14 UTC.
- Both ep-2 states were written. The guard passed both, so no deletion was needed. `keep_last=1` pruned both ep-1 states (`retention_epoch_000002_*.json`).
- runs/ = **383.4 GB** now.
- v14z has its epoch-2 EMA, `latest` and a complete ep-2 state. The PI's ok was not needed.

**Evals** (`f14_evals.sh`: epoch-2 EMA, held-out Chain 10 × 50, seed 2, `r1_post_action`, n-envs 25, labels `chain_heldout`, code `BPP_cvpr_k14`). v14 on GPUs 1–4 from 14:33 UTC; v14z on 0,5,6,7 from 15:15 UTC. Cells finished so far (500 trials each, 95 % CI):

| cell | **v14** | **v14z** | L2 twin `k13F_l2` | v14 − L2 | v14z − L2 |
|---|---|---|---|---|---|
| clean | 36.8 [32.8, 40.8] | 39.2 [35.2, 43.2] | 61.6 [57.6, 65.6] | **−24.8** | **−22.4** |
| reloc 5 cm ind | 21.6 [18.4, 24.8] | 20.0 [16.8, 23.0] | 35.0 | −13.4 | −15.0 |
| reloc 8 cm ind | 9.8 [7.8, 12.0] | 10.6 [8.2, 13.0] | 12.0 | −2.2 | −1.4 |
| reloc 10 cm ind | 5.2 [3.4, 7.0] | 4.6 [3.0, 6.2] | 5.2 | 0.0 | −0.6 |
| reloc 5 cm rel | 24.8 [21.4, 28.4] | running | 41.4 | −16.6 | |
| reloc 8 cm rel | 16.0 [13.2, 19.0] | running | 20.8 | −4.8 | |
| reloc 10 cm rel | 9.0 [6.6, 11.4] | running | 13.6 | −4.6 | |
| pause_long | 40.4 [36.4, 44.4] | running | 60.2 | −19.8 | |

- **Decision rule (Phase 1l step 6): cannot pass.** No 8 / 10 cm cell is ≥ L2 + 5 (best is 0.0), and clean is −22 to −25 vs the required ≥ L2 − 2. This is the same pattern as F13 v13: clean −17, reloc 8 / 10 cm ≈ L2.
- **M11 eval check:** `n_ee_events == n_packed` holds in all **500 / 500** `kf_summary` records of v14's clean cell (0 mismatches).
- Still running: v14 wave 3 (P2, knockout corr clean / 8 cm, knockout R), then knockout servo; v14z waves 2–4.
- The full `K11_P1k_screen_F14.md` (direction split, curves, figures) follows when all cells are in.

**Phase 1m.**
- `BPP_cvpr_k15` is set up at 14a5ab6. `k15_phase1m.sh` (server tests, then the 30-step probe) is ready.
- It runs on the first idle GPUs: v14's wave 4 uses only GPU 1, which frees GPUs 2, 3 at ≈ 17:45 UTC. That is after v14z's ep-2 state write, as required.
