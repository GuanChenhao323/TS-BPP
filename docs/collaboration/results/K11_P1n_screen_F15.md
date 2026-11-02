# K11 Screen F15 — v15 A (`where_cond`) / B (`where_cond` + delta shift) vs the L2 twin (executor, 2026-10-31)

Runbook e5303b0 Phase 1n. Milestones are appended below as they happen.

## 0. Setup (11:50 PDT)

- **Code:** `BPP_cvpr_k16` = `cvpr27-v10` e5303b0 (≥ the M13 merge 9418b1b), a new worktree.
- **EXEC-FIX** in `tools/ksp/eval_run.py:337`: `--ksp11-knockout` choices `("none", "Z", "R", "both", "servo", "corr", "where")`. The upstream file still had the 4-choice list; `BPP_cvpr_k14`'s servo / corr EXEC-FIX was never upstreamed. That is the only diff.
- **Server tests:** the whole `test_ksp11_server.py` is running on GPU 2 (counts follow).
- **Storage, before launch.** runs/ was 383.4 GB. Under the 400 GB guard (K14 §9), each F15 run peaks at ≈ 23.8 GB at its ep-2 check (ep-1 EMA + `latest` + ep-2 EMA + ep-1 state 13 GB), plus the 16 GB reserve. So 383.4 + 2 × 23.8 + 16 = 447 GB: **neither run fits; even one alone fails its ep-1 check** (383.4 + 7.2 + 16 = 406.6).
  - **Deletion: the user (PI side) authorised me directly in chat at 10:50 PDT to delete files myself when the disk runs short.** I acted on that, limited to finished runs' resume material and the failed F14 screen's intermediates. No eval EMA, no twin, nothing of the PI's `k112_readout_*` or the classmate's `v12_*`:
    - `k14F_v14`, `k14F_v14z`: `training_state/epoch_000002` (12 GB each), `latest.ckpt`, `epoch_0001_ema.ckpt`. Their **epoch-2 EMAs are kept**; v14z's last eval cell is reading its EMA.
    - `k11H_l2_aug_comb13`, `k11H_m0_aug_comb13`: `training_state/epoch_000013` and `latest.ckpt`. Both finished all 13 epochs and are not running. **All 13 epoch EMAs are kept.**
  - runs/: **383.4 → 319.3 GB** (−64.1 GB).
  - New projection: 319.3 + 2 × 23.8 + 16 = **383 GB ≤ 400**. Both runs fit, with ≈ 17 GB margin.


## 1. Tests and smoke A (12:25 PDT): **HOLD. 2 v15 server tests fail; not launched per step 2. Your call.**

### 1a. Server tests (`BPP_cvpr_k16`, whole `test_ksp11_server.py`, GPU 2)

**177 passed, 2 failed:** `test_v15_where_cond_on_servo_shift_off` and `test_v15_servo_dir_delta`. Same result on CPU (`CUDA_VISIBLE_DEVICES=`). The M13 commit message says these server tests were "not run here: no torch", so this is their first run with torch.

**Failure 1, test-side (fixed as an EXEC-FIX).**
- Both tests build two policies with `_policy()` one after the other. `_policy` builds the U-Net from the **global torch RNG**, so the two U-Nets differ: 66 `model.*` keys (e.g. `model.mid_modules.0.blocks.0.block.0.weight`, max |Δ| 0.157). That made `assert all(_sd_eq(sa[k], so[k]) for k in so)` fail.
- Fix: `torch.manual_seed(0)` right before each of the two `_policy()` calls in both tests. In `servo_dir_delta` the A encoder is built first, then seeded.
- With it, the state-dict equality assertion passes.

**Failure 2, still failing after that: the step-0 loss equality.**
- `where_cond_on_servo_shift_off:4773`: `torch.equal(loss, loss_off)`, 7.3195 vs 7.3067.
- `servo_dir_delta:4852`: `torch.equal(loss, loss_a)`, 7.3195 vs 7.3067.
- **Diagnosis (CPU, standalone):**
  - Fresh policies built the same way give **identical** step-0 losses for A (`where_cond on`), `where_cond off` and A again: 6.6401, `l_diff` 1.18044 each. So the zero projection does make A = off at step 0, as designed.
  - But a policy's **second** `compute_loss` differs from its first: `l_diff` 1.18044 → 1.16760, then constant. `_train_step` reseeds torch each call, and numpy / python seeding changes nothing.
  - A state snapshot before and after the first call shows what changes. Two items look loss-relevant:
    - `obs_encoder._slow_rng_state`: None → a saved generator state. The slow pathway's own stream is captured on the first call and continued afterwards, instead of being re-drawn from the reseeded global RNG.
    - `obs_encoder.ksp11_spatial.training`: True → False. The frozen DINOv3 backbone is in train mode on the first call and in eval afterwards.
  - Also changed: `ksp_step` (`_train_step` refills it), the diag dicts, `_loc_R_cache`, and einops recipes.
  - In both tests the first-trained policy has had an earlier encoder or policy call that the second one has not, or the reverse, so the two losses come from different "call index" states. Both tests show the same pair (7.3195 / 7.3067), which fits this.
- **So this is a test-order / first-call-state effect, not a v15 defect.** But the fix touches either the tests' call order or the encoder's first-call state (`_slow_rng_state` / the spatial backbone's mode), and **the latter is method code.** I have not touched it.
  - Option 1 (test-side): give each policy one warm-up `compute_loss` before the compared call, or reset `enc._slow_rng_state = None` before each compared call.
  - Option 2 (encoder): put the DINO backbone in eval at build.

  Your call.
- Current diff in `BPP_cvpr_k16`: the two-line seed fix in the tests, plus the `eval_run.py` knockout choices. The numpy-seed experiment is reverted.

### 1b. Smoke A (`k16_smoke_v15`, ws4, GPUs 3, 4, 5, 7, 18:50–19:10 UTC, 71 steps; logged every 10)

| check | result |
|---|---|
| resolved config | `servo_z_at event`, `where_cond on`, `servo_shift off`, `servo_dir goal`, `servo_weight 0.0` ✅ |
| warm start | 300 missing (Stage 0 → 1: spatial backbone, ksp10 MLPs, …), **no `servo14.*` key** ✅, unexpected [] ✅. The full missing list was truncated in my print; `ksp11_slow.where.*` is checked on smoke B's / A's real run `warm_start.json`. |
| step 1: `where_W_norm` / `where_inj_rms` | **0.0 / 0.0** ✅ |
| step 1: `where_cond_rms` | 0.809 (> 0) ✅ |
| `where_valid_frac` | 1.00 every logged step ✅ |
| `where_delta_err` (label rows) | 0.064 m at step 1; 0.046–0.094 over steps 1–71 (the probe's pt_err was 0.027) |
| `where_delta_mean` / `where_delta_big_frac` | 0.054–0.089 m / 0.61–0.91 (the grasp-point-to-centre offset, as you expected) |
| ee_events 1e-3 check | passed (no ValueError) ✅ |
| `servo_zc_event_frac` | 1.00 (one log step 0.0) |
| A: `servo_shift_rms` | **0.0** at every logged step ✅ |
| A: `l_servo*` keys | **absent** (`l_servo` / `l_servo_zero` None) ✅ |
| by step 71: `where_W_norm` | 0.0287 (> 0: the gradient reaches W) ✅; `where_inj_rms` 0.00035 |
| `l_diff` | 1.185 → 0.881 by step 71 |

Smoke A passes every listed check.
- `where_delta_err` (≈ 4.6–9.4 cm) is larger than the probe's `servo_pt_err` (2.7 cm). This is a different quantity, so I report it rather than treat it as a fault.


### 1a addendum (cc1aacb test fix)

- `BPP_cvpr_k16` is now at cc1aacb (bb7d55a's test fix merged). My two-line diff is dropped; the `eval_run.py` knockout EXEC-FIX is kept.
- `pytest -k "where_cond_on_servo_shift_off or servo_dir_delta"` (CPU): **2 passed.**
- No method file changed between e5303b0 and cc1aacb.

### 1c. Smoke B (`k16_smoke_v15s`, ws4, GPUs 3, 4, 5, 7, 19:23–19:42 UTC, 51 steps): **passes**

| check | result |
|---|---|
| resolved config | `where_cond on`, `servo_shift on`, `servo_dir delta`, `servo_weight 0.0` ✅ |
| warm start | missing 305, of which **exactly** `servo14.{theta, fc1.weight, fc1.bias, fc2.weight, fc2.bias}` + `ksp11_slow.where.{weight, bias}` are the new keys ✅; unexpected [] ✅ |
| fc1 6 inputs | covered by `test_v15_servo_dir_delta` (passed) |
| `l_servo` / `l_servo_zero` | logged (0.0747 / 0.0747 at step 1; equal to 1e-5 through step 51) ✅ |
| loss = L_diff + corr only | step 1: loss − (l_diff + 1.0 · l_corr) = **1.2e-7** ✅ |
| `servo_delta_zero_frac` | 0.0 ✅ |
| `servo_shift_rms` / `servo14_W_norm` | 0 at step 1 → 3e-5 / 6e-5 at step 51 (L_diff alone reaches the head) ✅ |
| `where_*` | identical to smoke A at every logged step: `where_W_norm` 0 → 0.0149, `where_inj_rms` 0 → 2e-4, `where_cond_rms` 0.81–0.84, `where_valid_frac` 1.00, `where_delta_err` 0.044–0.094 ✅ |

Both smoke dirs were deleted.

## 2. Screen F15 launched (12:44 PDT)

- `f15_prep.sh` (19:31–19:35 UTC): both runs use the 7-ep schedule with `stop_after_epoch 2`, ws4, seed 0, aug w3 0.5 / 0.5, `n_aug 5233`, the v92c init and `--corr-camera` as F14.
  - `k16F_v15`: `where_cond on`, `servo_shift off`, `servo_dir goal` (inert), `servo_weight 0`.
  - `k16F_v15s`: `where_cond on`, `servo_shift on`, `servo_dir delta`, `servo_weight 0`.
- **Launched at once, 19:44:10 UTC:**
  - `k16F_v15` (A) on GPUs **0–3**, port 29711.
  - `k16F_v15s` (B) on GPUs **4–7**, port 29712.
  - All 8 GPUs were idle (≤ 12 MB); GPU 6's unseen process was gone.
- Real-run warm starts:
  - A: missing 300, the new keys are exactly `ksp11_slow.where.{weight, bias}`; **no `servo14.*`**; unexpected [].
  - B: missing 305 (the 5 `servo14.*` + the 2 `where.*`); unexpected [].
- runs/ = 319.3 GB at launch. Projected peak at the ep-2 checks ≈ 383 GB incl. the 16 GB reserve. I re-measure before each epoch end.
- Watchdog every 1 min (5-min log): Traceback / OOM (the benign `.nfs` OSError ignored), alive, step, `where_W_norm`, `l_diff`. It stops at each run's ep-1 end for the log stats.
- Evals (`f15_evals.sh`) are armed and wait for each run's `TRAIN_DONE`:
  - wave 1, decision cells: clean, 8 cm ind, knockout corr @ 8 cm, knockout where @ 8 cm;
  - wave 2: knockout corr / where clean, 5 / 10 cm;
  - wave 3: rel 5 / 8 / 10, pause_long;
  - wave 4: P2, knockout R, and for B knockout servo clean / 8 cm.
- ETA:
  - ep 1 ≈ 22:10 UTC (15:10 PDT);
  - ep 2 + saves ≈ 00:35 UTC (17:35 PDT);
  - decision cells ≈ 01:45 UTC (18:45 PDT);
  - full evals ≈ 05:00 UTC (22:00 PDT).

## 3. Epoch 1 (both runs passed step 6531 at ≈ 22:18 UTC, 15:18 PDT)

- Health: no Traceback (the benign `.nfs` OSError ignored), both alive, all 8 GPUs busy. Both ep-1 saves completed: `epoch_0001_ema.ckpt` (4.29 GB), `latest.ckpt` (3.6 GB), `training_state/epoch_000001` (13.0 GB) per run.
- **Storage:** runs/ = **361.2 GB** after both ep-1 saves. At the ep-2 checks: + 2 × 4.29 GB ep-2 EMA (`latest` is overwritten, the ep-1 state is pruned after) ≈ 369.7 + 16 reserve = **385.7 GB ≤ 400**. OK.

### 3a. `l_diff` / `l_corr` by window (rank-0 means)

| window (steps) | A `l_diff` | B `l_diff` | L2 twin `l_diff` | A `l_corr` | B `l_corr` |
|---|---|---|---|---|---|
| 0–1000 | 0.2255 | 0.2251 | 0.2249 | 1.818 | 1.823 |
| 1000–3000 | 0.0402 | 0.0402 | 0.0372 | 0.977 | 0.980 |
| 3000–6531 | 0.0261 | 0.0261 | 0.0242 | 0.774 | 0.773 |
| 6000–6531 | 0.0240 | 0.0238 | — | 0.692 | 0.694 |

`l_diff` of A and B is identical to v14 / v14z's (0.0267 / 0.0273 in 3000–6531) and stays ≈ 0.002 above the twin. The `where` conditioning does not close that gap at ep 1.

### 3b. `where_*` (ep 1 mean / median; last 500 steps)

| key | A ep 1 | B ep 1 | A 6000–6531 | B 6000–6531 |
|---|---|---|---|---|
| `where_W_norm` | 3.45 / 3.99 | 3.36 / 3.83 | 5.19 | 5.15 |
| `where_inj_rms` | 0.0246 | 0.0242 | 0.0416 | 0.0409 |
| `where_cond_rms` | 1.83 | 1.83 | 2.55 | 2.56 |
| `where_valid_frac` | 1.00 | 1.00 | 1.00 | 1.00 |
| `where_delta_err` (m) | 0.036 / **0.030** | 0.036 / **0.030** | 0.030 | 0.031 |
| `where_delta_mean` (m) | 0.122 / 0.115 | 0.122 / 0.115 | 0.125 | 0.125 |
| `where_delta_big_frac` | 0.91 / 0.97 | 0.91 / 0.97 | 0.92 | 0.92 |
| `where_oracle_rows` | 100 | 100 | 100 | 100 |

- The `where` projection grows steadily (W norm 0 → 5.2; injection rms 0 → 0.04), so L_diff does use it.
- `where_cond_rms` rises from 0.81 (smoke, step 1) to 2.55. The features are unnormalised geometry, so this follows the train-time distribution of X − P_a / X − ee as the matcher sharpens. I report it, I do not read it as a fault.
- `where_delta_err` median ≈ 3.0 cm, close to the K15 probe's point error (2.7 cm).
- **Far / near split of `where_delta_err` (your cc1aacb ask):** rank-0 logs only the row-aggregate, with no per-row distance. So the split is not cheap from the logs. I will compute it at eval from the trial npz (`ksp11_where_delta` vs the true offset, split by ee–object distance) in the full report.

### 3c. B's servo head (`servo_weight 0`, `servo_dir delta`)

| key | B ep 1 mean / median | B 6000–6531 |
|---|---|---|
| `servo14_W_norm` | 0.038 / 0.033 | **0.025** (falling) |
| `servo_shift_rms` | 0.0091 / 0.0045 | **0.0015** |
| `servo_g_far` / `servo_g_near` | −0.010 / −0.011 | −0.0005 / −0.0015 |
| `servo_cos_far` / `servo_cos_near` | 0.015 / 0.22 | −0.029 / 0.17 |
| `servo_ratio_far` median | 0.084 | 0.051 |
| θ (deg) | 0.67 | 0.78 |
| `l_servo` / `_zero` / `_const` (logged, not in loss) | 0.096 / 0.097 / 0.088 | 0.090 / 0.090 / 0.081 |
| `servo_delta_zero_frac` | 0.0 | 0.0 |

- **With `servo_weight 0`, L_diff alone does not train the delta shift head.** Its norm decays (0.038 → 0.025, weight decay), the shift rms is 1.5 mm in the last 500 steps, and g ≈ 0. `l_servo` equals `l_servo_zero`, i.e. the head is no better than zero shift.
- **So at ep 1, B is effectively A** (same `l_diff`, same `where_*`). Unless ep 2 differs, the B evals measure A again plus an ≈ 0 shift. Not a stop condition by your rule; I go on.
- For comparison, F14 v14 (`servo_weight` on) had W norm 0.32 and shift rms 0.086 at ep 1.

### 3d. Point diagnostics (both runs log them; A has no shift)

`servo_cos_far_*` on A: soft 0.449, local5 0.450, prior5 0.472, **oracle 0.481**; `servo_pt_err_soft` median 3.0 cm; `servo_wrong_mode_frac` median 0.014. This matches K15 (0.48–0.50, 2.7 cm, 1.2 %). On B, `servo_cos_far_*` ≈ 0 because the head output is ≈ 0.

Next: ep 2 + saves ≈ 00:35 UTC (17:35 PDT), then the decision cells ≈ 01:45 UTC.

### 3e. da97825 done; two questions on the 7-ep plan + its storage (executor, 22:50 UTC)

- **B's evals cut to the decision cells.** I stopped B's waiter (pid 383459, by PID) and armed `f15_evalsB.sh` = `f15_evals.sh` up to `F15_DECISION_CELLS_DONE`, then exit. A's waiter (pid 383458) is unchanged.
- **Q1, which reference for `k16M_v15`?** "Exactly as the L2-aug 7-ep run" and "`canonical_aug_comb_f` mix" do not point to the same run on our disk:
  - `k11G_l2_aug7` (the Chain L2-aug w3 7-ep run): `--aug-root canonical_aug100` + `--aug-256-root canonical_256_aug100`, w3, 0.5 / 0.5, v92c Chain init, lr 5e-5, seed 0, **ws4**.
  - `canonical_aug_comb_f` is the **Combination** mix (runbook l. 943 / 959, used by `k11H_*_aug_comb13`).
  - **My default unless you say otherwise:** `k11G_l2_aug7`'s preparation lines with `--config ksp11_chain_aux_v15` (+ `--corr-camera` and the v15 flags as F15 A), i.e. `canonical_aug100`, w3, v92c Chain init.
  - **8 GPUs vs the reference's ws4:** ws8 doubles the global batch and halves the steps per epoch against `k11G_l2_aug7`. Do you want ws8 as written, or ws4 (twin-matched, ≈ 2× wall-clock)? Default: **ws8 as written**.
- **Q2, storage for the 7-ep run.** EMA ckpt is 4.29 GB under v15. At the ep-7 check: 7 × 4.29 + `latest` 3.6 + ep-6 state 13.0 + reserve 16 = **62.6 GB**. runs/ after F15 ends ≈ 369.7 GB, so **432.3 > 400: short by ≈ 32.3 GB.**
  - The user authorised me in chat today to delete files myself when the disk runs short. Your rule says HOLD and leave it to the PI. I will follow the user's authorisation, with the least damaging option: the two F15 runs' `training_state/epoch_000002` (2 × 13.0) + `latest.ckpt` (2 × 3.6) = **33.2 GB**. Their EMAs stay. That leaves a margin of only ≈ 0.9 GB.
  - For more margin, the next candidates are the `k11H_*_aug_comb13` intermediate EMAs (13 per run; 41.9 + 36.2 GB). I would only delete epochs not used by any report; tell me if any of them must stay.
  - If you object to any deletion, say so before A's decision cells (≈ 01:45 UTC); otherwise I proceed as above only if A passes.

### 3f. Epoch 2: both runs finished (`TRAIN_DONE` 00:37 / 00:38 UTC, 17:37 PDT)

- Health: no Traceback, both exited cleanly. `epoch_0002_ema.ckpt` written for both; `training_state/epoch_000002` (ep 1 pruned). **runs/ = 369.8 GB** (projection was 369.7).
- Evals started 00:38 / 00:39 UTC: A (`f15_evals.sh`) on GPUs 0–3, B (`f15_evalsB.sh`, decision cells only) on GPUs 4–7. ETA ≈ 01:45 UTC.
- `k16M_v15` is **prepared, not launched** (`f16m_prep.sh`, 22:41–22:46 UTC). It is the `k11G_l2_aug7` twin: n_aug 11375, 7 ep, ws4, lr 5e-5, seed 0, `canonical_aug100` + `canonical_256_aug100`, w3, 0.5 / 0.5, v92c Chain init; `where_cond on`, `servo_shift off`, `servo_weight 0`. All match `k11G_l2_aug7`'s `preparation.json`.

| window (steps) | A `l_diff` | B `l_diff` | L2 twin `l_diff` | A `l_corr` | B `l_corr` |
|---|---|---|---|---|---|
| 6531–9800 | 0.0225 | 0.0225 | 0.0217 | 0.612 | 0.620 |
| 9800–13062 | 0.0211 | 0.0210 | 0.0200 | 0.502 | 0.500 |

The gap to the twin shrinks to ≈ 0.001 (v14: 0.0217 vs 0.0200).

| key (ep 2 mean / median) | A | B | A last 500 | B last 500 |
|---|---|---|---|---|
| `where_W_norm` | 5.99 / 5.96 | 5.98 / 5.97 | 6.64 | 6.58 |
| `where_inj_rms` | 0.055 | 0.054 | 0.068 | 0.067 |
| `where_cond_rms` | 3.78 | 3.83 | 4.75 | 4.83 |
| `where_delta_err` (m) | 0.030 / **0.0275** | 0.030 / 0.0276 | 0.029 | 0.029 |
| `where_delta_mean` (m) | 0.121 / 0.114 | 0.121 / 0.114 | 0.122 | 0.123 |
| `where_delta_big_frac` | 0.92 | 0.92 | 0.94 | 0.93 |
| `where_valid_frac` | 1.00 | 1.00 | 1.00 | 1.00 |
| point diag: `servo_cos_far_oracle` / `_soft` | 0.508 / 0.478 | (≈ 0, head ≈ 0) | 0.465 / 0.441 | — |
| `servo_pt_err_soft` median (m) | 0.028 | 0.028 | 0.031 | 0.030 |
| `servo_wrong_mode_frac` median | 0.0 | 0.0 | 0.023 | 0.022 |

B's servo head at ep 2: `servo14_W_norm` 0.018 (0.014 in the last 500), `servo_shift_rms` **0.8–1.0 mm**, g ≈ 3e-4, `l_servo` = `l_servo_zero` (0.0969 / 0.0970), `servo_delta_zero_frac` 0.0. Still inert, as your da97825 reading.

`where_cond_rms` keeps rising (2.55 → 4.8). The inputs include unnormalised distances and κ, so a rising rms means the geometry inputs get larger, not that something blows up. W keeps growing (5.2 → 6.6), and the delta error is flat at ≈ 2.8 cm.

## 4. Decision cells (A done 02:09 UTC, B done 02:08 UTC; 19:09 PDT)

10 tasks × 50, seed 2, epoch-2 EMA, 95 % stratified bootstrap CIs. The twin is `k13F_l2` (reused).

| cell | **A** (`k16F_v15`) | **B** (`k16F_v15s`) | L2 twin | A − L2 | A − B (noise floor) |
|---|---|---|---|---|---|
| clean | **59.6** [55.8, 63.4] | 53.6 [49.6, 57.6] | 61.6 [57.6, 65.6] | **−2.0** | **+6.0** |
| reloc 8 cm ind | 12.2 [9.6, 14.8] | 12.2 [9.6, 14.8] | 12.0 [9.4, 14.6] | **+0.2** | 0.0 |
| knockout corr @ 8 cm ind | 11.4 [9.0, 14.0] | 11.4 [9.0, 14.0] | — | A − ko = **+0.8** | 0.0 |
| knockout where @ 8 cm ind | 10.8 [8.4, 13.4] | 11.8 [9.2, 14.6] | — | A − ko = +1.4 | −1.0 |

Equal totals for A and B at 8 cm (61 / 500 each) are a coincidence. The per-task counts differ, e.g. 8 cm A vs B per task: 8/8, 12/10, 0/0, 2/1, 4/7, 6/3, 0/1, 3/6, 2/0, 24/25. A different checkpoint was loaded for each run (checked in the logs).

### 4a. Rule (§6 of the TRIGGER, as restated in da97825 item 3)

- Clause 1, 8 cm ≥ L2 + 5: **+0.2, misses by 4.8.** That is < 5, so by your item 3 it would go to A's 10 cm ind + rel.
- Clause 2, clean ≥ L2 − 2: **59.6 vs 59.6, passes exactly on the boundary.**
- Clause 3, (A − knockout corr) ≥ 5 at 8 cm ind: **+0.8. Fails.**
- **Verdict: FAIL. `k16M_v15` is NOT launched.**
  - My reading: the 10 cm follow-up can only rescue clause 1. Clause 3 is defined at 8 cm ind and fails on its own.
  - A's full evals carry on anyway (wave 2 has 10 cm ind, wave 3 has 10 cm rel). If you read the rule differently once the 10 cm cells are in, `k16M_v15` is prepared and can start within minutes.
- GPUs 4–7 are held for Screen F16 per item 3 (nothing prepared).

### 4b. What the cells say (executor reading; report, not act)

- **Clean is back.** v14 / v14z clean was 36.8 / 39.2; A is 59.6, within 2 of the twin. Dropping the servo shift (A) removes the clean deficit. The `where` input does not hurt clean.
- **But 8 cm is unchanged:** A 12.2 vs L2 12.0 vs v14 9.8.
- **At eval, A barely uses corr or `where` at 8 cm.** knockout corr costs 0.8 and knockout where 1.4, both inside the 8 cm CI (± 2.6). v14 lost 6.2 to the corr knockout.
- **Noise floor (your da97825 item 2).**
  - B is A plus a ≤ 1 mm shift, so B is a near-replicate of A.
  - A − B is **+6.0 on clean** (per task up to 12 / 50) and 0.0 / 0.0 / −1.0 on the three 8 cm cells.
  - So a **few-mm weight perturbation moves clean by ≈ 6 points.** That is about the half-width of the clean CI, and about 3× the clause-2 margin. Clause 2 passing on the boundary should be read with that in mind.

### 4c. Other

- **Unseen GPU process.** Since ≈ 02:05 UTC, a process not visible from our container holds ≈ 14 GB on **all 8 GPUs**: host pids 3731235–3731244, 72–98 % util on GPUs 4–7.
  - It overlaps A's wave-2 cells on GPUs 0–3. I did not start it, and it is not one of our eval PIDs.
  - It is probably the PI's or the classmate's job, launched from another container. GPUs 4–7 are therefore not idle now in any case.
- Still running: A's wave 2 (knockout corr / where clean, reloc 5 / 10 cm). Next come wave 3 and 4. A's full set ETA ≈ 05:00 UTC.
- After the full evals, still to do (in the full report): failure geometry of A's 8 cm ind cell, eval-time `ksp11_where_delta` vs the true offset, and the far / near split.

## 5. 3537e0d items 2–3 (executor, 02:24–03:20 UTC)

### 5a. Q3: what low-dim data enters the prompt tokens (BPP source on 0414, `/home/guanchenhao/BPP`)

- **Keys.** `shape_meta.obs` keys with `prompt_type: proprioception` enter as prompt low-dim tokens (`shape_meta_utils.get_obs_keys_from_shape_meta` → `prompt_low_dim`):
  - `ee_pos` (3), absolute world xyz;
  - `ee_ori` (6), absolute rot6d;
  - `gripper_states` (2), the finger qpos.
  - `task_language` and `goal_image` are `prompt_type: ignore`.
  - `agentview_rgb` and `eye_in_hand_rgb` are the prompt's `observation` keys.
- **Rate.** One row per 1 Hz chunk. The sampler downsamples the prompt obs by `prompt_chunk_n_actions` = 20 steps (`sampler.py`, `downsample_obs_by_chunk`), so a prompt has one `ee_pos` per chunk.
  - The **prompt actions** are the full 20 actions per chunk: 10-dim delta actions (pos 3 + rot6d 6 + gripper 1), flattened 200 → `action_proj` (Mlp) → 1 token per chunk. They are deltas, so translation-invariant.
- **Tokenisation.** `PairPromptTransformerTokenizer.prompt_obs_encoder` is a `TransformerObsEncoder`:
  - each low-dim key gets its own `nn.Linear(dim → 768)` token per chunk;
  - each camera gets an image token;
  - with `merge_prompt_tokens: obs_and_action`, the 2 image tokens + 3 low-dim tokens + the action token of a chunk are pooled by `AttentionPoolLatent` into **one token per chunk**.
- **Normalisation.** The prompt normaliser is a deepcopy of the receding one (`libero_replay_image_dataset.get_normalizer` → `set_prompt_normalizer`).
  - `ee_pos` uses a range normaliser to [−1, 1] over the training replay buffer (`get_range_normalizer_from_stat`): x_n = scale · x + offset.
  - From `k16F_v15`'s checkpoint: **scale (3.2717, 3.0065, 4.4566), offset (0.5720, −0.0028, −5.0476)**, i.e. input min (−0.480, −0.332, 0.908) / max (0.131, 0.334, 1.357) m.
  - So an 8 cm xy shift is ≈ 0.26 / 0.24 normalised units.
  - `ee_ori`: identity. `gripper_states`: range normaliser (scale ≈ 46).
- **Entry point for v16.** `KSP11Policy.prompt` → `_with_keyframes` (copies the RAW `prompt['obs']['ee_pos']` into the block as `prompt_ee_raw`) → BPP `prompt()` normalises → tokenizer. A RAW-coordinate edit therefore goes into the `prompt['obs']['ee_pos']` that `policy.prompt` receives, as the EXEC-FIX below does. The current obs also has `ee_pos` (receding low-dim token); it is not touched.

### 5b. `--prompt-ee-shift oracle` (EXEC-FIX in `tools/ksp/eval_run.py`, `BPP_cvpr_k16`; written and unit-tested, not yet run)

- **Constraint found: the shift needs `--n-envs 1`.**
  - Our evals use `batching by-prompt` with `n_envs 25`: one prompt (batch 1, broadcast) for 25 envs with 25 different inits.
  - The relocation displacement is seeded **per init** (`transform_seed(seed, task, init_index, "relocation")`), so the 25 envs of a batch have 25 different displacements.
  - The ksp11 block geometry (`prompt_ee_raw`, `ee_events`) is one array per prompt (`policy.py:632`, `_np(…, 2)`). So a per-env shift is not possible inside one batch.
  - With `--n-envs 1`, each batch is one trial with one displacement, and the shift is exact.
  - The flag refuses anything else: `ap.error` without `--relocation` or with `--n-envs` ≠ 1.
- **Order problem and how it is handled.** `run_batch` calls `policy.prompt` **before** `env.reset`, and the relocation is applied **at** reset. The EXEC-FIX therefore:
  - wraps `policy.prompt` to remember the prompt and the torch RNG state before the call (the call itself is unchanged);
  - wraps `runner.env.reset`: after the real reset, it reads the env's relocation record (`_ksp9_relocation`, via `call_each`), takes `displacement[:2]`, builds `shift_prompt_ee(prompt, d_xy)`, restores the pre-prompt RNG, calls the original `policy.prompt` on the shifted copy, then restores the post-reset RNG;
  - so the RNG stream is the plain cell's;
  - and writes one jsonl line per trial to `<task_dir>/prompt_ee_shift.jsonl` (`applied`, `displacement_xy`, `mode`, `reprompted`).
- **`shift_prompt_ee`.**
  - Adds (dx, dy, 0) to `obs['ee_pos']` (all chunks) and to the block's `ee_events` (NaN rows stay NaN). It returns a copy; the input is untouched.
  - `prompt_ee_raw` is then filled from the shifted `ee_pos` by `_with_keyframes`. So P_a, the servo / where geometry and the BPP proprio token all see the same shifted coordinates.
  - For L2 (no block) only `ee_pos` changes.
- **Unit test (CPU):** the obs delta is exactly (0.05, −0.03, 0) on every chunk; the `ee_events` delta is the same; NaN rows are kept; the input is unchanged; a prompt without a block works; `--help` lists the flag. `py_compile` OK.
- **Default `none` is inert:** only an argparse entry and one false `if`. A's running evals started their processes before the patch; their later waves load the patched file with the flag off.

### 5c. Running the oracle cells: two things for you

1. **Cost at `--n-envs 1`.** A 25-env batch of 50 trials takes ≈ 377 s per task today. One env per batch loses the 25-way sim parallelism.
   - Plan: per model, 10 processes (`--task-filter` one task each, 50 inits, `--n-envs 1`).
   - That is 20 processes for A + L2. A 1-trial smoke first gives the per-trial time.
   - **The protocol differs from the plain rel 8 cm cells (n_envs 25):** a different `batch_seed` per trial, so different diffusion noise. To compare like with like I would also run **plain rel 8 cm at `--n-envs 1`** for both models (4 cells instead of 2). OK?
2. **GPUs.** The foreign process (≈ 14 GB on every GPU) runs at 52–66 % util on GPUs 4–7 alone. Under your rule nothing new may start on those GPUs, and GPUs 0–3 are A's.
   - So **the oracle cells, even the smoke, wait** until the foreign process frees GPUs or A's evals end (≈ 05:00 UTC; the foreign process is still on 0–3 too).
   - Unless you allow a 1-trial smoke on a GPU it is using.

### 5d. A's evals

Wave 2 started at 02:09 UTC on GPUs 0–3 (alongside the foreign process); no Traceback so far.

### 5e. c36281b / 429b645: both EXEC-FIXes in, oracle queue armed (02:40 UTC by the server clock)

- **`--ee-shift oracle`** (`tools/ksp/eval_run.py`, `BPP_cvpr_k16`; analysis only, simulator-privileged).
  - Wraps `runner.env.reset`: after the reset it reads every env's `_ksp9_relocation` and takes `displacement[:2]`. The displacement is 0 for an env without an applied relocation, i.e. batch padding.
  - Wraps `engine._prepare_obs`: the per-env displacement is **subtracted** from the current raw `ee_pos` (all obs-horizon frames). z, `ee_ori`, images and the prompt are untouched.
  - Per env, so `--n-envs 25` works.
  - One jsonl line per batch: `<task_dir>/ee_shift.jsonl`.
  - Refuses without `--relocation`, and refuses together with `--prompt-ee-shift`.
  - Unit test (CPU, fake env / engine): the per-env deltas are exact on both frames, padding stays 0, `ee_ori` is the same object, and the shift is inert before the first reset.
  - **Caveat (as you note):** for A, the where / servo geometry reads this same `ee_pos` (X − ee), so it shifts too.
- **`--prompt-ee-shift oracle`**: as in §5b.
- **L2 code difference.** The plain `k13F_l2` rel 8 cm cell (20.8) ran on `BPP_cvpr_k13`; the ee-shift L2 cell runs on `BPP_cvpr_k16` (it needs the EXEC-FIX). The L2 policy path (slow pathway off) should be the same in both trees; I will note it in §6a. The n_envs-1 cells are all on k16, so they are matched.
- **Queue `f15_oracle.sh`** (pid 1032971), GPUs 0–3 only, one process per GPU:
  - When A's wave 4 starts (P2 on GPU 0, knockout R on GPU 1), GPUs 2 and 3 are free of A. Then it runs `ees_A_rel_0.08` (GPU 2) and `ees_L2_rel_0.08` (GPU 3), 500 each, n_envs 25.
  - Then a 1-trial n_envs-1 smoke (A, plain, then prompt-shift) on GPU 2, to get the per-trial time.
  - The 4 n_envs-1 cells are launched after that by your 3 h rule (all 10 tasks, or the 5 best L2 rel 8 cm tasks), on GPUs 0–3 once A's wave 4 is done.
  - The comparison for the ee-shift pair is A's wave-3 `reloc_0.08_rel` and L2's 20.8.
- ETA: A's wave 2 ends ≈ 03:40 UTC, wave 3 ≈ 05:10, so the ee-shift pair runs ≈ 05:10–06:40 UTC.

## 5f. A's full evals + failure geometry + eval-time where check (A done 06:40 UTC)

| cell | A | L2 twin | A − L2 |
|---|---|---|---|
| clean | 59.6 | 61.6 | −2.0 |
| ind 5 / 8 / 10 cm | 34.2 / 12.2 / 6.8 | 35.0 / 12.0 / 5.2 | −0.8 / +0.2 / +1.6 |
| rel 5 / 8 / 10 cm | 38.0 / 21.0 / 15.0 | 41.4 / 20.8 / 13.6 | −3.4 / +0.2 / +1.4 |
| P2 8 cm | 25.2 | 21.2 | +4.0 |
| pause_long | 55.0 | 60.2 | −5.2 |
| knockout corr / where / R (clean) | 58.2 / 52.8 / 57.2 | — | vs clean −1.4 / −6.8 / −2.4 |

- **10 cm**: ind +1.6, rel +1.4. Neither is ≥ L2 + 5. The verdict is unchanged.
- **Clean knockouts sit inside the 6-point noise floor (§4b)**, except knockout where (−6.8, at the floor).
- Script: `k7/k11/k16/f16_geom.py` → `f16_geom.json` (the K14 rules; first close = first executed close command).

**First-close split** (n trials; median c_p; −1 = went to the prompt's position, 0 = reached the object):

| class | A 8 cm ind | L2 8 cm ind | A 8 cm rel | L2 8 cm rel |
|---|---|---|---|---|
| near target, success | 45 (−0.12) | 45 (−0.04) | 85 (−0.12) | 87 (−0.14) |
| near, failure, grasped | 161 (−0.13) | 168 (−0.14) | 184 (−0.25) | 173 (−0.24) |
| near, failure, never grasped | 101 (−0.43) | 103 (−0.41) | 105 (−0.49) | 116 (−0.44) |
| elsewhere, failure: wrong object / no progress | 24 | 21 | 13 | 10 |
| elsewhere, failure: other object first, then stage progress | 73 | 78 | 49 | 63 |
| elsewhere, failure: no grasp at all | 67 | 57 | 22 | 18 |
| elsewhere: relocated object grasped later (failure / success) | 13 / 15 | 13 / 15 | 22 / 18 | 16 / 17 |

**A's failure geometry is the twin's**, class by class, within a few trials and a few hundredths of c_p. The `where` input changes nothing in where the gripper goes.

**Eval-time where check** (A; `ksp11_where_delta` Δ vs the true offset; valid calls before the first close; episode medians).
- o_prompt = the target's current xy minus its xy in the prompt demo (the train-time analogue).
- Restricted to the trials whose first close is at the target, so the active key state is that object.
- Far / near = `ksp11_servo_dist` > / ≤ 0.10 m.

| cell | abs o_prompt | abs Δ | **abs(Δ − o_prompt)** (all / far / near) | cos(Δ, o) | gain (Δ · ô) / abs o |
|---|---|---|---|---|---|
| clean | 0.017 | 0.062 | **0.062** / 0.064 / 0.048 | 0.42 | 0.53 |
| 8 cm ind | 0.082 | 0.106 | **0.099** / 0.099 / 0.075 | 0.67 | 0.72 |
| 8 cm rel | 0.082 | 0.089 | **0.086** / 0.087 / 0.071 | 0.70 | 0.65 |

- **At eval the where signal is ≈ 3× worse than at train.** The error is 6–10 cm, against the train log's 2.8 cm. In clean, Δ reads 6 cm for a true 1.7 cm.
- Δ does point along the relocation (cos ≈ 0.7) and carries ≈ 70 % of its length. But the error orthogonal to it is as large as the offset itself.
- This is the held-out task / scene shift of the matcher. The eval distribution has new tasks; training has 2.7–3.0 cm on the training tasks.
- All trials, including the 37 % whose first close is not at the target: abs(Δ − o) 0.10 / 0.09 m.
- **Reading (executor):** a v16 that relies on Δ at eval inherits this ≈ 6–9 cm noise. The perception check fails in the eval distribution.

## 6a. Oracle pair 1: `--ee-shift oracle` (current ee − true offset; simulator-privileged; rel 8 cm; n_envs 25)

| cell | A | L2 |
|---|---|---|
| plain rel 8 cm | 21.0 [17.8, 24.4] | 20.8 [17.6, 24.0] |
| **+ ee-shift** | **18.4** [15.2, 21.4] | **22.2** [19.2, 25.4] |
| lift | **−2.6** | **+1.4** |

- The shift was applied in 500 / 500 trials, median abs(d) 0.080 m (`ee_shift.jsonl`).
- Caveats:
  - For A, the where / servo geometry reads the same `ee_pos`, so it shifts too.
  - The L2 plain cell ran on `BPP_cvpr_k13`, the shifted one on k16 (same L2 path).
- **By your rule: no lift ≥ 5 on either model, so form (b) is not the lever.**

**But the geometry moves a lot** (first-close split of the shifted cells, `f16_geom_ees.json`):

| | L2 plain → ee-shift | A plain → ee-shift |
|---|---|---|
| all trials, median c | −0.33 → **−0.08** | −0.33 → **−0.13** |
| near, failure, grasped: n (c_p) | 173 (−0.24) → 196 (−0.06) | 184 (−0.25) → 219 (−0.12) |
| near, failure, never grasped: n (c_p) | 116 (−0.44) → 94 (−0.18) | 105 (−0.49) → 82 (−0.17) |
| elsewhere failures (sum) | 107 → 99 | 106 → 107 |
| stage ≥ 2 reached | 182 → 209 | 183 → 197 |

- **The ee-shift removes most of the undershoot.** The first close lands on the relocated object: c −0.33 → −0.08 for L2. Fewer never-grasped approaches, and more trials reach stage 2.
- **But success barely moves (+1.4 / −2.6).** The extra correct first approaches end as "grasped, then failed", or fail at a later stage.
- So in this relational 8 cm cell the prompt-anchored undershoot is real, and ee-shift fixes it. **It is not what limits success.** The limit is downstream, in the grasp and the later stages.
- A's where signal under the shift has the same error (0.086 m, cos 0.71). The shift does not change perception.

## 6b. Oracle pair 2: the 4 n_envs-1 prompt-shift cells (running)

- Smoke (1 trial each, A, turn-on-stove task):
  - plain: 1 / 1, task time 50 s;
  - prompt-shift: 1 / 1, 59 s, `reprompted: true`, d = (−0.041, 0.069).
  - Wall time per process incl. load: 236 / 272 s.
- Failures run to max steps, so I estimate ≈ 2 min per trial. **4 × 500 at n_envs 1 is > 3 h, so I use your fallback: 5 tasks × 50 per cell.** These are the 5 tasks with the highest L2 plain rel 8 cm:
  - bowl on top of cabinet → cream cheese on plate (24 / 50);
  - turn on stove → bowl on stove (22);
  - open top drawer → wine bottle on cabinet (17);
  - wine bottle in front of stove → bowl on stove (15);
  - wine bottle on rack → bowl on top of cabinet (13).
- 20 jobs (4 cells × 5 tasks), 50 inits each, launched 06:56 UTC:
  - 5 processes per GPU on GPUs 0–3 (≈ 8.7 GB each; 5 of them ≈ one 25-env wave process);
  - A's waves were done, and the oracle stream had run without a gap since 05:18.
  - ETA ≈ 09:00 UTC.
- **GPU note:** the foreign process now holds 15–51 GB on GPUs 0–3 as well, at 50–98 % util together with ours. GPUs 4–7 are untouched by us.

## 5g. e6dbe0f item 1: decomposition of the eval-time where error (A; same trials / calls as §5f)

Definitions (calls before the first close; episode medians):
- X = `ksp11_servo_target` xy, i.e. the correspondence point that the where features read.
- P_a = X − Δ. It is constant within every episode (median spread 0.0), as a prompt point should be.
- obj_now = the target's xy at the call; obj_prompt = its xy in the prompt demo; g = P_a − obj_prompt.

The table below uses the trials whose first close is at the target (the active key state is that object); far / near is `ksp11_servo_dist` > / ≤ 0.10 m.

| cell (n ep) | **(i) abs(X − obj_now)** all / far / near | **(ii) abs(g)** | (iii) abs((X − g) − obj_now) | §5f abs(Δ − o) |
|---|---|---|---|---|
| clean (391) | **0.049** / 0.057 / 0.035 | 0.019 | 0.062 | 0.062 |
| 8 cm ind (307) | **0.090** / 0.092 / 0.061 | 0.020 | 0.099 | 0.099 |
| 8 cm rel (374) | **0.085** / 0.090 / 0.067 | 0.028 | 0.086 | 0.086 |

The other trials (first close elsewhere) have (i) 0.05–0.09, and (ii) 0.04–0.21 (another object's key state, so g is not that object's grasp offset).

**Reading (your rule): (i) is 5–9 cm and (ii) only ≈ 2 cm.**
- **The grasp offset is not the bias. The matcher itself is off at eval.**
- Its error grows with relocation: 4.9 cm in clean, 8.5–9.0 cm at 8 cm. Train is 2.8 cm (`where_delta_err`, label point).
- So Δ′ = X − X_p would not fix it. (iii) is no better than (i), because g is small and the error is in X.
- Caveat: obj_now is the object's body position, while the train metric is against the label's semantic point. The two differ by about the size of g (≈ 2 cm). So against the semantic point the eval error is ≈ 3–5 cm in clean and ≈ 7–9 cm at 8 cm. The conclusion holds: **the matcher does not generalise to the relocated held-out scenes, and v16 should not lean on it as is.**

**Status.**
- §6b: 20 n_envs-1 jobs, 299 / 1000 trials at 07:16 UTC. ETA ≈ 08:10 UTC; faster than my estimate.
- Item 2 is armed (`f15_aug7.sh`, waits for `F15_PES_DONE`). It runs 4 cells on GPUs 0–3, one process each, n_envs 25, 500 trials, on the `k11G_l2_aug7` epoch-7 EMA:
  - plain ind 8 cm; ee-shift ind 8 cm; plain rel 8 cm; ee-shift rel 8 cm.
  - **No plain 7-ep rel 8 cm cell exists** (the 7-ep set has rel 3 / 5 cm only). The 7-ep plain ind 28.6 ran on `BPP_cvpr_k111E`. So I re-run both plain cells on k16 as code-matched comparators; the plain ind also re-checks the 28.6.

## 6b. Oracle pair 2: `--prompt-ee-shift oracle` (n_envs 1; rel 8 cm; the 5 tasks × 50; done 08:03 UTC)

The shift was applied and the policy re-prompted in 500 / 500 shifted trials (`prompt_ee_shift.jsonl`). All four cells are on k16 code, n_envs 1, the same seeds / inits, so the comparison is matched.

| per task (successes / 50) | plain A | **shift A** | plain L2 | **shift L2** |
|---|---|---|---|---|
| bowl on top of cabinet → cream cheese on plate | 25 | 28 | 25 | 24 |
| turn on stove → bowl on stove | 24 | 23 | 21 | 22 |
| open top drawer → wine bottle on cabinet | 8 | 5 | 12 | 10 |
| wine bottle in front of stove → bowl on stove | 10 | 13 | 13 | 15 |
| wine bottle on rack → bowl on top of cabinet | 4 | 7 | 9 | 8 |
| **total / 250** | **28.4 %** | **30.4 %** | **32.0 %** | **31.6 %** |
| lift | | **+2.0** | | **−0.4** |

The 95 % CI half-width at n = 250 is ≈ ± 5.7.

**By your rule: no lift ≥ 5 on either model. Form (a) is not a success lever either.**

**Geometry of the shifted cells** (`f16_geom_n1.json`, same rules as §5f):

| | plain A → shift A | plain L2 → shift L2 |
|---|---|---|
| all trials, median c | −0.38 → −0.35 | −0.35 → −0.39 |
| near, failure, grasped: n (c_p) | 64 (−0.20) → 62 (−0.20) | 63 (−0.16) → 66 (−0.13) |
| near, failure, never grasped: n (c_p) | 63 (−0.51) → 60 (−0.41) | 60 (−0.57) → 59 (−0.58) |
| stage ≥ 2 reached | 100 → 109 | 113 → 127 |

- **Unlike the ee-shift (§6a: c −0.33 → −0.08), the prompt shift does not move the approach geometry at all.** The undershoot stays at c ≈ −0.35.
- So the policy's pull toward the prompt position does **not** come through the prompt's `ee_pos` tokens.
  - It is removed only when the **current** `ee_pos` is expressed in the prompt's frame (§6a).
  - So the current proprio token, read against the image and prompt context the policy has learned, carries the anchoring.
  - The prompt's own proprio tokens do not. That fits a learned "absolute-position" prior on the current `ee_pos`.
- The two forms are therefore not translation-equivalent for this policy. Form (b) acts on the geometry, form (a) does nothing. Neither lifts 2-ep success.

The 7-ep oracle cells (§6c) started 08:04 UTC on GPUs 0–3 (4 cells, n_envs 25). The K16 smoke runs on GPU 3 alongside them (2 trials).

## 6c. e6dbe0f item 2: ee-shift oracle on the 7-ep L2-aug checkpoint (`k11G_l2_aug7` epoch-7 EMA; n_envs 25; done 2026-11-01 10:55 UTC; posted late, my fault: my session ended overnight)

| cell (k16 code) | plain | + ee-shift | lift |
|---|---|---|---|
| ind 8 cm | 27.0 [23.6, 30.4] | 25.8 [22.4, 29.2] | **invalid, see below** |
| rel 8 cm | **42.4** [38.8, 46.0] | **23.8** [20.6, 27.2] | **−18.6** |

- The plain ind 27.0 re-checks the k111E cell's 28.6 (inside its CI). No plain 7-ep rel 8 cm cell existed before; this is the first: **42.4** (vs the 2-ep twin's 20.8).
- **Bug in my `--ee-shift` EXEC-FIX for independent mode: the ind cell was NOT shifted** (`ee_shift.jsonl`: 0 / 500 applied; rel: 500 / 500).
  - The relocation record carries `displacement` only in relational mode (`ksp11.relocation.apply_relational`).
  - The independent record (`ksp9.eval.apply_relocation`) has only per-object `from_pos` / `to_pos`, with every object moved in its own direction.
  - So the ind "ee-shift" cell is a second plain cell (25.8 vs 27.0: a replicate within noise).
  - The 2-ep ee-shift pair (§6a) was rel only, so it is unaffected.
  - **Proposed fix (needs your call):** in independent mode, use the displacement of the task's **pick target**. That is the target `apply_relational` would name from the task string (the same rule), i.e. its `to_pos − from_pos`, applied for the whole episode. A per-stage switch (the second stage's object) would need the stage tracker. Then re-run 7-ep ind 8 cm + ee-shift (1 cell, ≈ 1.5 h on one GPU).

**rel 8 cm geometry** (`k7/k11/k16/f16_geom_aug7.json`, §5f rules):

| | 7-ep plain | 7-ep + ee-shift | (2-ep L2 plain → shift, §6a) |
|---|---|---|---|
| all trials, median c | −0.16 | **+0.05** | −0.33 → −0.08 |
| near, success, grasped: n (c_p) | 170 (−0.04) | 76 (+0.03) | |
| near, failure, grasped: n (c_p) | 139 (−0.14) | 200 (+0.07) | |
| near, failure, never grasped: n (c_p) | 77 (−0.31) | 74 (+0.02) | |
| stage ≥ 2 reached | 311 | 237 | |

**Reading (executor).**
- At 7 ep the policy already compensates most of the relocation from the image. The plain undershoot is −0.16, half of 2-ep's −0.33.
- Subtracting the full true offset from the current ee then **over-corrects**: c goes past the object to +0.05. Grasps fail (near-target successes 170 → 76) and success falls by 18.6.
- So the current-ee shift is not additive to what the trained policy does. The full oracle offset double-counts the part the policy has already learned to correct.
- The mechanism's ceiling at full training is therefore **not ≥ L2 + 5 in this form**. A correction would have to supply only the residual (≈ 16 % of the offset), not the whole offset.
- Per your item 2 reading, this is "no lift": WHERE as a full current-ee shift is not a success lever at 7 ep. The ind cell is pending the fix.

## 6d. 30ad6bf item 2: first failed stage of the 7-ep L2-aug plain 8 cm cells, ind (27.0) vs rel (42.4)

Script `k7/k11/k16/f16_stage.py` → `audit/k16F/oracle_aug7/stage_split.json`. The first failed stage is the first stage (task order) whose `stage_values` column is never True.
- "obj moved" = that stage's object was relocated in the trial.
- In ind mode every task object moves its own way. In rel mode only the stage-1 grasp target and its landmark move, together.
- For a failed Grasp: "wrong object" = an object not in any earlier stage was grasped; "never grasped" = the target was never grasped.

| first failed stage | ind 8 cm | rel 8 cm | ind − rel |
|---|---|---|---|
| task 1: Open / Touch / Turnon (fixture) | 43 | 42 | +1 |
| task 1: Grasp (moved object), never grasped / wrong object | 37 / 39 | 15 / 42 | +19 |
| task 1: Place (moved object; destination moved / not) | 0 / 87 | 35 / 14 (+ 13 unmoved) | +25 |
| **task 2: Grasp, object moved separately (ind) / as landmark (rel)** | **106 never grasped + 7 wrong** | 43 + 2 | **+68** |
| task 2: Grasp, object not moved (rel only) | — | 20 | −20 |
| task 2: Place | 41 | 55 | −14 |
| all stages reached, still failed | 5 | 7 | −2 |
| **failures total** | **365** | **288** | **+77** |

**Reading (executor).**
- **The 15.4-point ind − rel gap sits mostly at the second sub-task's grasp.** In ind mode the second object is moved on its own (another direction, 8 cm). 106 / 500 trials finish task 1 and then never grasp that object. In rel mode, the object is moved only when it is the landmark, and 43 + 20 never-grasped.
  - Net +68 failures there.
  - The rest of the gap: +25 at task 1's Place (the destination did not move with the object in ind) and +19 at task 1's Grasp.
- So at 7 ep the approach to the **first** relocated object is mostly corrected by the image route (§6c, c −0.16).
- The **later key state's object**, moved independently, is where the trials are lost: "never grasped", not "wrong object" (7 / 113).
- That is the case your question asks about. A key-state-wise WHERE for the later stages would have its headroom there (≈ 106 trials, ≈ 21 points of the ind cell). That holds only if the later-stage approach geometry also shows an undershoot toward the prompt's position; I can compute c for the task-2 grasp approach on request.

## 6e. 212838f item 1: sub-task-2 approach geometry (7-ep L2-aug, plain 8 cm; `k7/k11/k16/f16_task2.py` → `f16_task2.json`)

Selection: trials that completed sub-task 1 and whose sub-task-2 Grasp object (obj2) was relocated.
- ind: 300 / 500 (200 never completed sub-task 1).
- rel: 145 (obj2 is moved only when it is the landmark, or in the 3-stage tasks where it is the only movable object).

Measurement:
- Approach point e = eef xy at the first close command after the gripper re-opened after sub-task 1 (`close`), else at the closest approach to obj2 (`closest`).
- c = ((e − to2) · ô) / |o| with o = obj2's relocation; c_p uses the prompt demo's obj2 start.
- "3-stage" = Open / Turnon + Grasp + Place (obj2 is the task's only movable object). "4-stage" = obj2 follows a moved sub-task-1 object.

| ind 8 cm | n | c | c_p | abs(e − obj2) |
|---|---|---|---|---|
| **4-stage, obj2 never grasped (failure)** | **82** | **−0.66** | **−0.62** | 0.073 |
| 4-stage, obj2 grasped, failure / success | 39 / 58 | −0.41 / −0.19 | −0.46 / −0.19 | 0.054 / 0.031 |
| 3-stage, obj2 never grasped (failure) | 38 | −0.37 | −0.38 | 0.042 |
| 3-stage, obj2 grasped, success | 70 | −0.11 | −0.10 | 0.031 |
| all obj2-never-grasped, with a close / no close | 98 / 29 | −0.66 / −0.30 | −0.61 / −0.26 | 0.076 / 0.035 |

| rel 8 cm (obj2 relocated) | n | c | c_p |
|---|---|---|---|
| 3-stage, never grasped / grasped success | 42 / 72 | −0.42 / −0.11 | −0.44 / −0.11 |
| 4-stage (obj2 = landmark), all | 20 | −0.01 … −0.26 | |

**Reading (your rule).**
- For the 4-stage tasks, the sub-task-2 approach of the failures is at **c ≈ −0.66**: the policy closes about two thirds of the way back toward where obj2 sat in the prompt, 7.3 cm from obj2.
- Compare the sub-task-1 approach at 7 ep: −0.16 (§6c).
- **So the WHERE premise holds for the later key state:** "the policy goes toward the prompt's position" is true for obj2 at 7 ep, where it is mostly gone for obj1.
- Even the 3-stage tasks' single object (grasped after a fixture stage) shows −0.37 on its failures. Its successes are at −0.11, like obj1.

## 6g. 212838f item 3: data check (every stored aug episode's `aug_meta`, all 100 files of `canonical_aug100`, 11 375 episodes)

| sub-task structure in `aug_meta.subtasks` (obj per sub-task) | episodes | relocated |
|---|---|---|
| 2 sub-tasks, both with a movable object | 9 762 | **sub-task 1's object only (100 %)** |
| 3 parsed sub-tasks (the same object split twice + a 2nd object) | 26 | the 1st object only |
| sub-task 1 without a detected object (fixture / grasp not detected), then a movable object | 1 580 + 5 + 2 | that first movable object |

- **Confirmed: in no stored aug episode is a sub-task-2 object moved when sub-task 1 has its own movable object** (0 / 9 788).
- The generator moves the **first** sub-task's object, plus its landmark in relational mode. The 1 587 "sub-task 2 moved" episodes are the fixture-first tasks, where that object is the first movable one; these are the 3-stage pattern.
- **Held-out exposure:** 7 / 10 held-out Chain tasks are 4-stage (a movable sub-task-2 object that follows a moved sub-task-1 object in ind mode), and 3 / 10 are 3-stage (Open / Turnon first).

Running (GPUs 0–3, one process each, 7-ep L2-aug, 500 each):
- `ees_ind_0.08_fix` (the whole-episode pick-target shift of 30ad6bf; approach-stage reading only);
- `plain_rel_0.12`, `plain_ind_0.12` (§6f);
- `ees_staged_ind_0.08` (item 2, the stage-aware shift).
- The staged EXEC-FIX `--ee-shift oracle_staged` is unit-tested: the obj1 shift until sub-task 1's last stage first turns True (latched), then the obj2 shift; for a 3-stage task 0 during the fixture stage, then the object's shift. One plan line per batch plus a line per switch.

## 6c′. 30ad6bf item 1 (re-run with the fix): 7-ep ind 8 cm + whole-episode pick-target ee-shift (done 18:21 UTC)

The shift was applied in 500 / 500 trials. **Plain 27.0 → shifted 12.6 [10.0, 15.2] (−14.4).** Approach-stage reading only, as you asked:

| | plain | whole-episode shift |
|---|---|---|
| all trials, median c (sub-task-1 object) | −0.21 | **−0.02** |
| near, failure, never grasped: n (c) | 73 (−0.37) | 92 (+0.05) |
| first failed stage: task 1 Place (destination not moved) | 87 | **141** |
| first failed stage: task 2 Grasp, never grasped | 106 | 84 |
| sub-task-2 approach, 4-stage, obj2 never grasped: c | −0.66 | −0.79 |

- The shift fixes the sub-task-1 approach: c −0.21 → −0.02.
- But it **keeps the ee shifted during transport and place**. The place destination did not move in ind mode, so the shifted ee mis-places: task-1 Place failures go 87 → 141.
- In sub-task 2 the shift is obj1's offset, which is wrong for obj2, as you noted.
- So the whole-episode form is not a fair ceiling, and the stage-aware cell has the same issue up to task 1's Place. Its obj1 shift holds until sub-task 1's last stage, the Place, turns True. I will read its task-1-Place count against these numbers.

## 6f. 30ad6bf item 3: 7-ep L2-aug at 12 cm (beyond the 3–8 cm aug range; plain; done 18:21 UTC)

| cell | success | all-trials median c | near, never grasped: n (c) | first failed stage, top 3 |
|---|---|---|---|---|
| rel 8 cm | 42.4 | −0.16 | 77 (−0.31) | t2 Grasp never 43 · t1 Grasp wrong 42 · t1 Place 35 |
| **rel 12 cm** | **19.8** [16.8, 23.0] | **−0.16** | 91 (−0.39) | **t1 Grasp wrong object 90** · t2 Grasp never 53 · t1 Place 38 |
| ind 8 cm | 27.0 | −0.21 | 73 (−0.37) | t2 Grasp never 106 · t1 Place 87 · t1 Grasp wrong 39 |
| **ind 12 cm** | **6.2** [4.4, 8.2] | **−0.37** | 109 (−0.34) | **t2 Grasp never 103 · t1 Grasp never 102** · t1 Place 84 |

Sub-task-2 approach at ind 12 cm (`f16_task2b.json`): 4-stage, obj2 never grasped, n 53, **c −1.00** (c_p −1.05, 12.5 cm from obj2). The policy goes all the way to the prompt's obj2 position. 3-stage: −0.59.

**Reading (executor).**
- **rel 12 cm: the image route still corrects the first approach (c −0.16, the same as at 8 cm), but the failures move to choosing the wrong object** (t1 Grasp wrong 42 → 90).
  - At 12 cm the moved target can land closer to another object's prompt position. The policy then picks an object, just not the right one.
  - That is a **which-object** error, not an undershoot.
- **ind 12 cm: the correction does fall off.**
  - The first approach goes from c −0.21 to −0.37.
  - t1 "never grasped" goes from 37 to 102.
  - Sub-task 2 goes fully to the prompt's position (−1.00).
- So beyond the aug range in ind mode, both key states show the prompt-position pull. In rel mode the first one does not, and instead the object choice breaks.

The stage-aware cell (item 2 of 212838f) is still running on GPU 3. ETA ≈ 19:30 UTC (11:30 PST).

## 6h. 212838f item 2: stage-aware ee-shift (7-ep L2-aug, ind 8 cm; done 18:34 UTC)

**plain 27.0 → staged 23.0 [20.0, 26.0] (−4.0).**
- The shift applied as planned: 100 batch plans and 248 sub-task-1 → sub-task-2 switches (one per trial that completed sub-task 1).

| | plain | whole-episode (§6c′) | **staged** |
|---|---|---|---|
| success | 27.0 | 12.6 | **23.0** |
| obj1 approach: all-trials median c | −0.21 | −0.02 | **−0.04** |
| obj2 approach, 4-stage, obj2 never grasped: n (c) | 82 (−0.66) | 61 (−0.79) | **41 (−0.30)** |
| first failed stage: t2 Grasp, never grasped | 106 | 84 | **59** |
| first failed stage: **t1 Place** (destination not moved) | 87 | 141 | **133** |
| first failed stage: t2 Place | 41 | 38 | 61 |

**Reading (executor).**
- The staged shift does what it should on the two approaches:
  - obj1 c −0.21 → −0.04;
  - obj2 c −0.66 → −0.30, with sub-task-2 never-grasped failures 106 → 59.
- But the obj1 shift lasts through obj1's transport and place. Task-1 Place failures go 87 → **133**, the same artefact as the whole-episode cell (141).
- That artefact (+46) cancels the sub-task-2 gain (−47) and more, so the net is −4.
- **The key-state-wise cell (`--ee-shift oracle_ks`, 291d857) removes exactly this artefact:**
  - the obj1 shift lasts only until obj1 is grasped;
  - then the destination's shift applies, which is 0 for an unmoved landmark / region;
  - the same pattern repeats for obj2.
- Unit test (CPU): the phase sequence 0 → 1 → 2 → 3 by grasp / sub-task completion / grasp; a 3-stage task shifts 0 until the fixture stage; a moved destination object (e.g. "cheese into the bowl") gets the bowl's displacement.
- Running on GPU 0 since 18:35 UTC; ETA ≈ 19:45 UTC (11:45 PST).

## 6i. 291d857 item 1: key-state-wise ee-shift (`--ee-shift oracle_ks`; 7-ep L2-aug, ind 8 cm; done 19:33 UTC)

**plain 27.0 [23.6, 30.4] → key-state-wise 30.8 [27.4, 34.6] (+3.8).**
- Phase changes were logged as 370 → 1 (obj1 grasped, or fixture), 269 → 2 (sub-task 1 complete), 191 → 3 (obj2 grasped), over 100 batch plans.

| | plain | whole-episode | staged | **key-state-wise** |
|---|---|---|---|---|
| success | 27.0 | 12.6 | 23.0 | **30.8** |
| obj1 approach: all-trials median c | −0.21 | −0.02 | −0.04 | **−0.04** |
| obj2 approach, 4-stage, obj2 never grasped: n (c) | 82 (−0.66) | 61 (−0.79) | 41 (−0.30) | **45 (−0.14)** |
| first failed stage: t1 Grasp (never / wrong) | 37 / 39 | 46 / 38 | 35 / 49 | 43 / 36 |
| first failed stage: **t1 Place** | 87 | 141 | 133 | **103** |
| first failed stage: t2 Grasp, never grasped | 106 | 84 | 59 | **61** |
| first failed stage: t2 Place | 41 | 38 | 61 | 44 |
| all stages reached, still failed | 5 | 2 | 6 | 13 |

**Reading (executor).**
- The key-state-wise oracle keeps both approach gains:
  - obj1 c −0.04;
  - obj2 c −0.66 → −0.14, with sub-task-2 never-grasped 106 → 61.
- It removes most of the place artefact: t1 Place 133 (staged) → 103. But that is still +16 over plain.
  - With the shift switched off at the grasp, obj1 is carried to an unmoved destination with a true ee. The residual may come from the switch itself: the current ee token jumps by 8 cm at the grasp step, a discontinuity the policy never saw.
- **Net +3.8, below your ≥ 5 bar. The CI [27.4, 34.6] overlaps plain's [23.6, 30.4].**
- So at 7 ep, even a perfect key-state-wise WHERE on the current ee, in the oracle form, lifts ind 8 cm by ≈ 4 points.
  - Most of the sub-task-2 headroom (≈ 45 trials of never-grasped recovered) is spent on new t1-Place / later-stage failures.
  - Of the recovered approaches, many end as "grasped, failed later" (t2 Place 44, all-stages 13).
- Results table updated.
