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

## 1. Smokes (Phase 1n step 2)

- **A** (`ksp11_chain_aux_v15`): ws4 on GPUs 3, 4, 5, 7, launched 18:48 UTC.
- **B** (`ksp11_chain_aux_v15s`): next, on 4 free GPUs. GPU 0 is still busy with F14 v14z's last eval cell. GPU 6 has the unseen ≈ 2.3 GB process, active at 23 % util, so it does not count as idle.
