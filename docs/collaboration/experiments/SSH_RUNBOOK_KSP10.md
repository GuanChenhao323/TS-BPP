# SSH 实验执行手册：KSP v10（WIBM，World-Indexed Behavior Memory）

> 给用户：把本文件**整份**交给能连 GPU 服务器的 SSH 代理（Code 模式）。它取代 KSP9 手册中 Phase 2 以后的全部内容；KSP9 手册的
> Phase 0–1（data256、Stage 0、G-a）与环境说明继续有效。每个阶段结束都提交结果并停下汇报；不允许自行修改方法。
> 方法规格：`docs/collaboration/design/v10_spec.md`（A/B/训练/评测的唯一权威）+ `v9_spec.md` §15.6–§15.13（Stage 0 与定位器）；
> 实现 brief：`experiments/KSP10_IMPLEMENTATION_BRIEF.md`；实现日志与 FABLE-REVIEW 清单：`worklog/2026-10-17_opus_ksp10.md`。

---

## PROMPT FOR THE SSH EXECUTOR (English, verbatim)

You are the experiment executor for KSP v10 (WIBM: world-indexed behavior memory on top of BPP, trained from scratch).

**Repository**: https://github.com/chengu-123/TS-BPP.git, branch **`cvpr27-v10`** (never `main`; `cvpr27-dev` is frozen
at v9.6 and is only read for the v9.6 ablation). Code reaches the servers only through the bundle relay in
`docs/collaboration/SERVER_ACCESS.md` §5; make a FRESH worktree `/home/guanchenhao/BPP_cvpr_k10` at the head of
`cvpr27-v10`. Commit results with clear messages (only docs / small JSON); large artifacts stay on the server (record
path + SHA256). Results go to `docs/collaboration/results/K10_<phase>_<name>.md` + a folder of JSON.

**Read first**: `docs/collaboration/ROLES.md`; `docs/collaboration/CORE.md`; `design/v10_spec.md` (all); `design/v9_spec.md`
§15.6–§15.16 (Stage 0, localiser, what failed before); `worklog/2026-10-17_opus_ksp10.md`; this runbook;
`docs/collaboration/SERVER_ACCESS.md`; the KSP9 runbook's environment section (paths, data256, R1 selection inputs,
launch pattern) — all of it still applies with `ksp9` → `ksp10` in tool paths.

**Rules** (unchanged): you run experiments and fix ENGINEERING bugs only (crashes, shapes, dtypes, OOM, paths, data keys);
never the method (losses, weights, schedules, architecture, augmentation ranges, data protocol, configs, thresholds).
If a fix would touch the method, or a decision rule below says STOP, stop and report. Each engineering fix = its own
commit with the symptom and a test. Never tune on held-out results. Single training seed 0; eval `--seed 2 --n-inits 50`
(500 episodes = 10 held-out tasks × 50 inits) unless stated. GPU rules as before (`free_gpus.sh`, one training per GPU
set, never touch other users' processes, `setsid nohup`, credentials never in repo / logs). Machines: 0414, 1012 and the
A100 box — use whichever is free; record the GPU set of every run. Storage: keep ≥ 60 GB free under `$RUNS` before any
training; delete superseded smoke run dirs after their report is committed (keep `latest.ckpt` + eval JSON).

**References for every gate** (official 7-epoch schedule, ws6, epoch-2 EMA checkpoints, held-out Chain clean, P2d):
BPP R1@256 ep2 **57.6 %** (ep7 81.8 %), M0_tempo ep2 **60.0 %** (ep7 79.4 %); first sub-task 92.6 / 91.4 %.
E0 (BPP R1, no augmentation, Chain): pause_long 63.4, speed_0.5 64.0, mixed 70.4, retry 81.0, P2 26.8, P3 17.6, P4 20.8
(RSR 10.1 / 15.7 / 22.4 %).

---

### Phase 0 — tests + regression (≤ 2 h, g6 or any single GPU)
1. `pytest $CODE/implementation/ksp10/tests -q` (CPU) and the server test file on one GPU. All must pass.
2. Regression: `tools/ksp9/checks/k9_regression.py` adapted by Opus for ksp10 — `ksp10_bpp_regression` vs the BPP R1
   path on a fixed batch: same global cond (bf16 tolerance) and same loss. Report the max abs diff. **If it fails, STOP**
   (it is a method-equivalence bug, Opus fixes it).
3. 5-step smoke of `ksp10_L3_full` on 1 GPU (`--smoke-steps 5`): shapes, memory size M = 4 + n + K − 1, the resolved
   config printed, step time logged.
4. Resolved-config checklist for every ksp10 run (print and paste into the report): `mem_split, events, u_pe, dup_norm,
   rope, prompt_pe, query_world_token, query_coord_token, prompt_self_layers, bias, pt_jitter, dup_pos_tol_m,
   prompt_proprio=absolute, hsmm_trainable_stage1=off, stage1_event_losses=off, world_vit=frozen_copy,
   world_proj=fixed, patch_space=full, localizer=geometric, localizer_phase=static_only, localizer_metric=task_weighted,
   world_augment=off, world_image=invisible, aug.p_aug=0.5, partner=false`.

### Phase 1 — the ablation ladder (Chain, low-data R1, 2 epochs each, init = v92c Chain Stage 0) — run in parallel
Launch each ladder config exactly like the v9.6 smoke (`train_ksp10.py --config <cfg> --suite chain --out
$RUNS/k10_<cfg> --bpp-root $BPP_ROOT --plan <chain plan> --sidecar <chain sidecar> --data-root $DATA256 --world-size 6
--init-checkpoint $RUNS/k9_s0v92c_chain/checkpoints/latest.ckpt --stop-after-epoch 2`), one 6-GPU set per config:
- `ksp10_L3_full` (first; 0414 g0–5), `ksp10_L4_full_selfenc` (1012 g0–5 or the A100 box), then `ksp10_L2_B_pooled`
  and `ksp10_L1_A_abspe` as GPU sets free up. ≈ 3 h training each (expect ≈ 1.3 × the BPP step time).
- After each: evaluate the epoch-2 EMA checkpoint on held-out Chain **clean, pause_long, speed_0.5** (500 episodes
  each; `--ksp9-mask-flip vertical --image-root canonical=canonical_256`, world key `agentview_world_256`), then
  `tools/ksp10/k10_gate_b.py` → success + 95 % CI, first sub-task, success | first, per task, attention mass by entry
  type (chunk / event / sink) and on inserted chunks (pause_long), inference step time ratio measured on an IDLE GPU
  against BPP R1@256 (same GPU, same episodes).
- Report `results/K10_P1_ladder.md` with the table: rows L1–L4 (+ v9.6 50.0 / BPP@256 ep2 57.6 / M0_tempo ep2 60.0),
  columns clean / pause_long / speed_0.5 / first / success|first / step ratio.

**Decision rule (do not wait for Fable):**
- a. L3 or L4 clean ≥ **58.0 %** → the higher one is the MAIN configuration. Copy its switches into `ksp10_chain.yaml`
  and `ksp10_combination.yaml` (nothing else changes) and start Phase 2 immediately.
- b. Only L2 ≥ 58.0 → MAIN = L2 switches (A becomes an ablation). Start Phase 2.
- c. None ≥ 58.0, best ≥ 54.0 and its pause_long / speed_0.5 within 3 points of its clean → commit the report, post the
  table, do NOT start Phase 2; Fable decides.
- d. Best < 54.0 → STOP and report.
In every case also report whether pause_long and speed_0.5 stay within 3 points of clean for the best config, and the
step-time ratio (≤ 1.25 expected; > 1.4 is an engineering flag, not a method failure).

### Phase 2 — main runs (start the moment Phase 1 decides a / b)
1. Chain 7 epochs: `ksp10_chain` (MAIN switches), ws6, `init: stage0` (v92c Chain), checkpoint selection by
   `unseen_test_mean_score` (BPP protocol; record the rule). ≈ 12–16 h.
2. Combination 13 epochs: Stage 0 for Combination exists (`k9_s0v92c_comb` or re-run `ksp9_stage0` for Combination,
   ≈ 20 min); then `ksp10_combination`, ws6 on another machine.
3. While they train (single free GPUs): 2-epoch quick ablations of the MAIN config on Chain, one switch flipped each:
   `rope: off + prompt_pe: absolute`, `events: off`, `mem_split: pooled`, `u_pe: off`, `dup_norm: off`,
   `prompt_self_layers` (the other value), `p_aug: 0.0` (`ksp10_chain_noaug`), and the non-privileged
   `ksp10_chain_plate` line (needs the plate renders from the KSP9 post-G-b item 4). Clean + pause_long each.
   → `results/K10_P2_quick_ablations.md`.

### Phase 3 — evaluation matrix (main checkpoints of v10, BPP R1@256, M0_tempo; Chain then Combination)
Same runner settings for all three models, same inits; 500 episodes per cell; paired differences with task-stratified
bootstrap (as E0). Conditions:
1. clean;
2. tempo (E0 protocol): pause_long, speed_0.5, mixed, retry;
3. recovery P1–P4 (E0 / K7 P1h protocol): success, RSR, time to recovery; log `ksp10_p_t` at the perturbation →
   `tools/ksp9/k9_recovery_curve.py` (ksp10 keys) → recovery rate vs progress at the perturbation (figure 1);
4. oracle p_t (`--ksp9-pt-source oracle`, VALIDATION ONLY) and p_t noise σ ∈ {0.1, 0.25, 0.5, 1.0} on v10;
5. non-privileged world view: v10 main checkpoint evaluated with `world_image: masked_plate` (online per-env plate,
   `--ksp9-plate-dilate-px 7`), clean + P4;
6. attention figures: `tools/ksp10/k10_attention_fig.py` on one clean, one pause_long and one P4 episode for v10 and
   BPP (figure 2 / 3); attention mass on inserted chunks (table).
7. object relocation (±5 cm outside the BDDL region) — only if the runner condition exists; otherwise note "not run".
Report `results/K10_P3_matrix_<suite>.md` with the full table and the three figures' data.

### Phase 4 — 7-epoch ablations (after Phase 3, by priority, Chain): **`coord: time`** (same machinery on BPP's clock —
spec §9.7.1; the decisive "coordinate vs machinery" row), `rope: off + prompt_pe: absolute`, `events: off`,
`mem_split: pooled`, `u_pe: off`; then `p_aug: 0.0`; then v9.6 (from `cvpr27-dev`) as the "bias" row. Clean + pause_long
+ P4 each.

### Reporting
After every phase: commit the report, post the headline numbers, and stop. Numbers that disagree with the expected
trend (spec §9) are reported immediately, as before.
