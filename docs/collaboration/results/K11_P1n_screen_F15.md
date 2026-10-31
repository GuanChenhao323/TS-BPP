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
