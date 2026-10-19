# K11 Phase 0 — tests, regressions, smoke, eval plumbing: PASS (DINOv2 backbone); Phase 1 + Phase 2 launched (ws8, user-approved)

SSH executor, 2026-10-19 (UTC). Trigger 071eaf8; code `cvpr27-v10` worktree `/home/guanchenhao/BPP_cvpr_k11` at e343948
(= 7a95cd7 `ksp11: tools C2` + the two executor fixes below). Backbone: `ksp11_dinov2` (DINOv3 not relayed;
`results/K11_P0_weights.md`). Machine 0414 (A100-SXM4-80GB), GPUs 1 / 2.

## Fixes
| commit | file | kind | what | numbers changed? |
|---|---|---|---|---|
| 8471b58 | `implementation/ksp11/tests/test_ksp11_server.py` | test-only (engineering) | (1) `test_cond_is_l2_then_zeros_at_init_and_trace_keys` compared the L2 dims of a `need_weights=False` call with a `need_weights=True` reference: the two attention paths differ by 2.4e-7 in fp32 **even at zero gates** (with `need_weights=True` the L2 dims are bit-identical at gates 0.5) → the second call uses `need_weights=True`. (2) `test_missing_block_or_seed_is_an_error`: `inputs(seed=True)` sent `True` to the RNG seed (`manual_seed(True)` → RuntimeError) instead of the kf-block seed flag → `inputs()` (kf seed defaults to True). | no |

## EXEC-FIX
| commit | file | what | numbers changed? |
|---|---|---|---|
| e343948 | `tools/ksp11/checks/k11_regression.py` (tool) | bpp check: `bpp_key_report` ran before `set_normalizer`, so the 72 `normalizer.*` statistics the R1 checkpoint carries were reported as "lacking" on the fresh ksp11 model → excluded from the key-list comparison (the strict load right after still verifies them: missing 0 / unexpected 0). | no |
No method file (`matcher.py`, `policy.py`, `keyframes.py`, `config.py`, `spatial.py`) was touched.

## 1. Tests
`pytest -q ksp11/tests ksp10/tests ksp9/tests ksp/tests/test_eval_run_ksp11.py ksp/tests/test_eval_ksp7.py
ksp/tests/test_eval_pipeline.py ksp/tests/test_eval_libero_state.py` on 0414:
- at 071eaf8: 320 passed, **2 failed** (the two test bugs above), 1 skipped;
- after 8471b58 + the C2 merge (7a95cd7, incl. `ksp11/tests/test_configs.py`): **341 passed, 1 skipped**. The skip is
  `test_real_backbone_196_tokens_frozen_deterministic` (hard-wired to DINOv3; the DINOv2 equivalent passed in the weights check).

## 2. Regressions (`tools/ksp11/checks/k11_regression.py --check both --batches 3`, 0414 g2)
Runs: `k11_regression_l2` (`ksp11_dinov2`, slow on, fresh init, seed 0, init v92c Chain Stage 0) vs `k11_regression_l2_twin`
(`ksp10_L2_B_pooled`, same Stage 0); `k11_regression_bpp` (`ksp11_bpp_regression`) vs BPP R1 Chain
(`bpp_r1_chain311_7epochs_seed0_20261001/checkpoints/latest.ckpt`).
- Run 1 (tol fp32 1e-6, `$AUD/k11_p0/regression`): l2 failed **only** on the fp32 loss (rel diff 6.2e-6 / 2.1e-6 / 4.1e-6
  per batch), everything else passing; bpp failed on the key-report bug (EXEC-FIX above).
- Run 2 (`--tol-fp32 1e-5`, the runbook-accepted fp32 GEMM-order exception; `$AUD/k11_p0/regression_tol1e5`): **passed: true**.

| check | cond rel max-abs (L2 dims) | slow + explicit dims | loss rel diff (fp32 / bf16) | RNG stream | strict load | step-time ratio |
|---|---|---|---|---|---|---|
| l2 | **0.0** (fp32 and bf16, eval and train mode) | **exactly 0** (max 0.0) | 6.2e-6 / 1.2e-4 (max) | equal | missing = 280 ksp11 keys + 12 reshaped U-Net cond Linear, unexpected 0 | v11 / L2 = **1.40** (compute_loss, bf16, no grad) |
| bpp | **0.0** | – (slow off: 0 dims) | 1.1e-7 / 1.1e-7 | – | missing 0, unexpected 0 (extra key = `ksp_step` only) | – |
cond_layout (l2 run): l2 16896 / slow 3072 / explicit 7680 (D = 768: 22 / 4 / 10 × D).

## 3. 5-step smoke (`k11_regression_l2`, `--smoke-steps 5`, 1 GPU, 0414 g1)
First attempt crashed at the end-of-run state save: `runs/` storage guard (`epoch_resume.check_state_storage_budget`, hard
cap 400 GB, reserve 16 GB; used 386 GB). After the user-approved clean-up (≈ 120 GB: training_state of 7 finished runs,
2 old smoke dirs, the failed smoke) the re-run finished: `ksp11 smoke rc=0`, twin `rc=0`.
- `warm_start.json`: new_keys ksp10 9 / **ksp11_slow 106 / ksp11_spatial 174**; reshaped_reinitialised 12 (= the U-Net cond
  Linear weights); dropped task PE 2; `spatial_backbone` dinov2_b14, **weights_loaded true**; cond_layout as above;
  unexpected 0.
- Train log (step 1 → last): loss 1.128 → 0.950 (finite); **ksp11_a_1 = ksp11_a_2 = 0.0 at step 1** (−0.0003 / −0.0002
  later); ksp11_C 11 → 5, ksp11_C_wrist 4 → 0, ksp11_n_transit 2 → 1, ksp11_tokens 735 → 980, ksp11_budget 1.0 → 0.0,
  attention transit_start / transit_end 0.18 / 0.18; profiled t_phi 0.118 s, t_matcher 0.248 s (first step) / 0.021 s,
  t_readout 0.041 / 0.008 s.
- Step time on the same card (log interval of 30 steps): v11 56.25 s vs L2 twin 49.06 s → **1.15×** (regression
  compute_loss ratio 1.40×); both < the 1.6× engineering flag. Peak memory: the train log has no memory field; measured on the running ws8 main
  run (0414): 52.0–52.8 GB per A100-80GB (nvidia-smi). Per-kind `ksp11_g_* / ksp11_kappa_*` rows present (first, grasp,
  release, random, transit_start, transit_end).

## 4. Eval plumbing (one held-out Chain task, 2 inits, `--policy-kind ksp11 --log-attention`, smoke checkpoint, 0414 g7)
- clean `rc=0`, `pause_long` `rc=0` (success 0 / 2 each, as expected after 5 steps).
- `run.json` carries `ksp11` (spatial_backbone dinov2_b14, weights_loaded true); trial json carries `ksp11_summary` and
  `ksp11_kf` (event source chunks [11, 15]); npz carries `ksp11_t / kind / chunk / g / budget / n_transit / n_events /
  gates / kappa / m / kappa_w / m_w / attn_kind / valid / valid_w`.
- `ksp11_kf` record: clean `src_map_identity` **true** (n_chunks 17 / 16), pause_long `src_map_identity` **false** (n_chunks
  31 / 28), same events (grasp / release at native steps 227 / 304 and 212 / 286), `src_map_other_source` 0 ✓.

## Launches (Phase 1 and Phase 2 together, runbook)
User decision (2026-10-18 PDT): **world size 8 × batch 100 instead of ws6 × 100**, for speed. The formal protocol does not
allow a per-rank batch change, so the global batch is 800 (native LR = base × world size, i.e. LR / batch unchanged) and an
epoch has 25 % fewer optimizer steps than the ws6 references (L2 / BPP@256 / M0_tempo). Both runs were first started at
ws6 (2026-10-19 03:50 UTC), stopped, and relaunched at ws8 with `k7/k11/k11train8.sh`:
- **Phase 2** `k11_chain` (7 ep, official schedule), 0414 g0–7.
- **Phase 1** `k11_chain_ep2` (`--stop-after-epoch 2`), 1010 g0–7; afterwards (`k7/k11/k11p1_8.sh`) the epoch-2 EMA → clean,
  P2 (8 cm), pause_long, D2b nearest, D2b farthest (assignments `$AUD/k10_P1d/d2a/assign_{nearest,farthest}.json`), 500
  episodes each, in parallel.
Resolved configs checked: `num_epochs 7`, batch 100, `spatial_backbone dinov2_b14`, `spatial_input 196`, weights sha256
`55cbb5d8…`, `stop_after_epoch` 2 (Phase 1) / null (Phase 2).

## Incident
The A100 jump host (117.148.167.221) went down 2026-10-19 between 02:30 and 03:30 UTC (hardware; repair expected the next morning). The three
Volcano machines are only reachable through it; the platform's public SSH ports accept TCP but close before the SSH banner.
Since then the user ran the commands in the Volcano WebIDE terminals. Consequence: the two runs have **no health watchdog**
until the jump host was back (≈ 05:20 UTC); peak memory and the src_map check were read out afterwards (above).

## Phase 1 crash and relaunch
The first ws8 Phase 1 run on 1010 died at epoch 0, step 333 / 3266 (2026-10-19 04:31 UTC): rank 1's DataLoader worker was
killed by **SIGSEGV** (`RuntimeError: DataLoader worker (pid …) is killed by signal: Segmentation fault`, raised in the EMA step),
rank 1 then hung in NCCL and the watchdog aborted the job after 480 s (`train rc=1`, 04:39 UTC). Not memory (/dev/shm 1.3 TB,
2 % used); the identical ws8 main run on 0414 was unaffected. Treated as transient: relaunched unchanged 05:29 UTC
(log of the crash kept in `k7/k11/crash1/`). A second worker segfault would be investigated as an engineering issue.
