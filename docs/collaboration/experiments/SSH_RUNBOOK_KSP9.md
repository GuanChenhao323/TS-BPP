# SSH 实验执行手册：KSP v9（TC-BPP，Task-Coordinate Behavior Prompting）

> 给用户：把本文件**整份**交给能连 GPU 服务器的 SSH 代理（Code 模式）。它取代 KSP7 / v8 手册。每个阶段结束都提交结果并停下汇报；
> 不允许自行修改方法。方法规格：`docs/collaboration/design/v9_spec.md`（唯一权威）；实现 brief：`experiments/KSP9_IMPLEMENTATION_BRIEF.md`；
> 实现日志与 FABLE-REVIEW 清单：`worklog/2026-10-15_opus_ksp9.md`。前置：SSH 任务 data256 已完成（`results/data256_report.md`）。

---

## PROMPT FOR THE SSH EXECUTOR (English, verbatim)

You are the experiment executor for KSP v9 (TC-BPP: task-coordinate behavior prompting, trained from scratch).

**Repository**: https://github.com/chengu-123/TS-BPP.git, branch `cvpr27-dev` (never `main`). Code reaches the servers
only through the bundle relay in `docs/collaboration/SERVER_ACCESS.md` §5; make a FRESH worktree
`/home/guanchenhao/BPP_cvpr_k9` at the head of `cvpr27-dev` (do not pull in `/home/guanchenhao/BPP_cvpr`). Commit results
with clear messages (only docs / small JSON); large artifacts stay on the server (record path + SHA256).

**Read first**: `docs/collaboration/ROLES.md`; `docs/collaboration/CORE.md`; `docs/collaboration/design/v9_spec.md`
(§2–§8); `docs/collaboration/worklog/2026-10-15_opus_ksp9.md` (what was decided in code); this runbook;
`docs/collaboration/SERVER_ACCESS.md` (machines, env, GPU rules).

**Rules**
- You run experiments and fix ENGINEERING bugs (crashes, shapes, dtypes, OOM, paths, data keys). You must NOT change the
  method (losses, weights, schedules, architecture, augmentation ranges, data protocol, configs, thresholds). If a fix
  would touch the method, or a gate fails, STOP and report. Each engineering fix = its own commit with the symptom and
  a test.
- Never tune on held-out test results. Report negative results exactly; only native simulator success counts.
- Single seed: training seed 0 (BPP's official seed, as R1). Eval seeds as written below.
- GPU rules: `bash /data/guanchenhao/ts_bpp/k7/free_gpus.sh`; one training per GPU; never touch other users'
  processes; long jobs with `setsid nohup … &`; credentials never in repo / logs / commits.

**Environment (verify every path)**
- `source /data/guanchenhao/ts_bpp/k7/env.sh` (sets `BPP_ROOT=/home/guanchenhao/BPP`, `PY`, `RUNS`, `DATA`, `AUD`,
  `TMPDIR`, `TSBPP_MTIME_TOLERANCE_NS=1000`). `CODE=/home/guanchenhao/BPP_cvpr_k9`.
  `export PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP_ROOT`. DataLoader workers use `fork`.
- Data (`results/data256_report.md`): `DATA256=/data/guanchenhao/ts_bpp/data/canonical_256` mirrors `canonical/` file by
  file; RGB in `obs/<key>_256`, masks in `obs/agentview_robot_mask` (raw robosuite orientation, like the stored rgb).
  The R1 selection, manifests and causal sidecar stay on `canonical/`; the ksp9 configs re-point only the RGB arrays and
  the masks (`ksp9_data.image_root_map` canonical → canonical_256, `rgb_suffix: _256`). Eval: `--image-root
  /data/guanchenhao/ts_bpp/data/canonical=/data/guanchenhao/ts_bpp/data/canonical_256` (prompt RGB + masks from the 256
  files, runner renders at 256), `--ksp9-mask-flip vertical` (data256 §6: offline mask == online[::-1]; confirmed by
  check r). Chain stage-2 (50 demos / training task) may still be rendering; the R1 20+5 low-data subset is complete.
- R1 selection inputs (identical to the BPP R1 baselines; the data256 report says whether canonical_256 needs its own
  plan / sidecar — use those if it does):
  Chain `--plan /data/guanchenhao/ts_bpp/audit/chain311_preparation_20261001/scope_plan.json
  --sidecar /data/guanchenhao/ts_bpp/audit/source_protocol_chain311_20261001_v1/manifest.json`;
  Combination `--plan /data/guanchenhao/ts_bpp/audit/libero_formal_data_plan_200gb_20260930.json
  --sidecar /data/guanchenhao/ts_bpp/audit/source_protocol_snapshot_20261001_v1/manifest.json`.
- World size 6 by default (any free 6 GPUs on 0414 / 1012); record the GPU set of every run.
- Launch a prepared run exactly like the R1 / KSP7 runs:
  `accelerate launch --num_processes 6 $CODE/tools/ksp9/train_ksp9.py --worker --out RUN_DIR`.

---

### Phase 0 — tests, regression, data checks (≤ 1 day)
1. Tests: `cd $CODE/implementation && $PY -m pytest -q ksp9/tests` → all pass INCLUDING `test_ksp9_server.py`
   (CPU tiny ViT + one CUDA bf16 test; it is skipped where `behavior_prompting` is missing — here it must RUN, check the
   count). Also `$PY -m pytest -q ksp/tests ksp7/tests -k "not server"` (regression of shared code: `eval_run.py`,
   `libero_rollout.py` gained a `ksp9` kind and `--relocation`).
2. BPP R1 regression (spec §5.4, must pass before anything else):
   ```
   $PY $CODE/tools/ksp9/train_ksp9.py --config bpp_r1_regression --suite chain --out $RUNS/k9_regression_chain \
     --bpp-root $BPP_ROOT --plan <chain plan> --sidecar <chain sidecar> --data-root $DATA --world-size 1 --smoke-steps 5
   $PY $CODE/tools/ksp9/checks/k9_regression.py --run $RUNS/k9_regression_chain \
     --r1-checkpoint <BPP R1 Chain latest.ckpt> --out $AUD/k9_p0/regression --batches 3
   ```
   PASS = fp32 relative loss difference ≤ 1e-6 and bf16 ≤ 2e-2 on every batch (`k9_regression.json`). Also run a
   200-step worker smoke of this config (world size 1) and compare its first logged losses with an R1-config run of the
   same 200 steps (same seed): equal within bf16 noise.
3. Data checks on canonical_256: prepare a Stage 0 Chain run (step 1 of Phase 1, prepare only), then
   `$PY $CODE/tools/ksp9/checks/k9_p0_data_checks.py --run <prepared stage0 run> --out $AUD/k9_p0/data --render-check
   --bpp-root $BPP_ROOT` → `passed: true`. Report: robot-pixel fractions (a), motion-inside-mask ratio and the 3 mask
   strips (m), the query frame-convention result (`best_shift` must be all 0; if it is consistently ±1 → STOP, the
   query-mask index must be fixed in `ksp9/data.py` — engineering, but report it), and the online-mask flip (`r`:
   the raw render equals the stored mask with `flip: none`, IoU > 0.9; eval then uses `--ksp9-mask-flip vertical` because
   the env wrapper returns images flipped upright). Check a must show `rgb_swap` arrays of (…, 256, 256, 3).
   Orientation of the ONLINE mask vs the online image: run step 4 with `KSP9_DUMP_MASK=$AUD/k9_p0/eval` and overlay
   `image` / `mask` of the dumped npz (the arm must be covered).
4. Eval plumbing smoke: one task × 2 inits with a random-init Stage 1 model is enough:
   `eval_run.py --policy-kind ksp9 --checkpoint <prepared smoke latest.ckpt> --n-inits 2 --task-filter <one stem> …`
   (plus once with `--relocation`). Check: trial npz has `ksp9_k_star`, `ksp9_rho_t`, `ksp9_s`, `ksp9_pi` with one row
   per policy call; `ksp_compiled.K ≥ 2`; relocation record `applied: true` with |Δxy| = 0.05 m; no mask errors.
Commit `docs/collaboration/results/K9_P0.md`. STOP on anything that is not a pure engineering fix.

### Phase 1 — Stage 0 warm-up → gate G-a (v9.1, spec §14; ≈ 1–2 GPU·h per suite)
History: the v9.0 Stage 0 collapsed to K = 2 on both suites (`results/K9_P1_gate_a.md`); diagnosis spec §14.1 (matching
bootstrap failure, not λ_rec). v9.1 changes (code ≥ the `ksp9: v9.1 …` commits; all are config defaults now):
forced monotone matching for the first 30 % of Stage 0, then Hungarian with adaptive μ = 2 × median matched cost;
FIXED world vector in Stage 0 (`encoder.world_proj: fixed`: frozen ViT, mean-pool 768 ⊕ seeded random layout
projection, no trainable head; G-a reads the same features); gates initialised open (`gate_bias_init +1`); λ_g = 0;
L_rec target detached. Re-run Phase 0 step 1 tests first (incl. `ksp9/tests/test_v91.py` torch tests) and Phase 0
check q (below) before Stage 1.

**Order (do not skip):**
1. **Wait for `results/K9_P1b_feature_diag.md` = pass** (spec §14.4 checks 1 + 2 on the fixed features; a separate SSH
   task). If it fails, STOP: the feature / reconstruction form is changed by Fable + Opus first, nothing is trained.
   If the diagnostic selects the pooled-only variant, use a COPY of the config with `encoder.fixed_layout_dim: 0`
   (and say so); the default is mean-pool ⊕ layout (256).
2. Stage 0 with the v9.1 defaults:
```
$PY $CODE/tools/ksp9/train_ksp9.py --config ksp9_stage0 --suite chain --out $RUNS/k9_s0v91_chain \
  --bpp-root $BPP_ROOT --plan <chain plan> --sidecar <chain sidecar> --data-root $DATA256 --world-size 6
accelerate launch --num_processes 6 $CODE/tools/ksp9/train_ksp9.py --worker --out $RUNS/k9_s0v91_chain
# same for --suite combination --out $RUNS/k9_s0v91_comb
```
Stage 0 trains only the boundary gates and the comparator (fixed world head, ViT frozen, β = 0, no diffusion);
3000 steps per rank; the log has one row PER STEP (`log_every: 1`). Watch `ksp9_train_log.rank0.jsonl`: `l_rec`,
`l_inv`, `l_gate` (0: λ_g = 0), `l_loc`, `K`, `K_partner`, **`match_mode`** (must switch from `forced_monotone` to
`hungarian_adaptive` at 30 % of the steps — if it never switches or switches at a different point, the step total is
wrong: report it), **`mu_eff`**, **`matched_cost_median`**, **`n_unmatched`** (≈ 0 on clean pairs after the switch),
`inv_inversions`, `loc_acc`, `loc_overshoot`, `step_seconds`. Expected: K starts near 0.7 N (gates open) and is pruned
by the matching cost, NOT collapsing to 2. Report per-decile tables of all fields.
   Variant only if asked: `--config ksp9_stage0_mdl` (λ_g = 0.01 tie-breaker, spec §14.3.4) once K is reasonable.
3. Then G-a (unchanged gate; the tool rebuilds the encoder from the run config, so Stage 0 checkpoints are evaluated on
   the same fixed features):
```
$PY $CODE/tools/ksp9/k9_gate_a.py --bpp-root $BPP_ROOT --out $AUD/k9_ga_v91 \
  --suite-run chain=$RUNS/k9_s0v91_chain --suite-run combination=$RUNS/k9_s0v91_comb \
  --test-manifest-glob chain='<chain held-out manifests glob>' --test-manifest-glob combination='<comb held-out glob>' \
  --world-sidecar chain=<object-state sidecar dir> --world-sidecar combination=<dir> --demos-per-task 5
```
(object-state sidecars from `tools/ksp7/gen_k8_world_sidecar.py`, metrics only.) `ga_*.json` records `world_proj`.

**Query-frame convention (spec §14.5, before ANY Stage 1 run):** `k9_p0_data_checks.py --run <prepared Stage 1 run>
--out $AUD/k9_p0/data_v91 --skip a,m` runs check q (deterministic: index-coded replay frames through the dataset's own
sampler; the second obs frame must be `within + query_frame_offset`). If it fails with a single consistent offset,
set `ksp9_data.query_frame_offset` to the measured value in a COPY of the Stage 1 configs (engineering; report it);
inconsistent offsets → STOP.

**Gate G-a (spec §8, verbatim thresholds)**: Chain K median > Combination K median; pause/speed boundary Jaccard
≥ 0.8; teacher boundary recall ≥ 0.8 (±1 chunk); comparator k* accuracy on D′ ≥ 0.8 and overshoot < 15 %.
Not passing: do NOT tune. Report the numbers (incl. the per-decile match fields); the adjustment is decided by Fable +
Opus with the user. Commit `docs/collaboration/results/K9_P1c_gate_a_v91.md` (+ `ga_*.json`, K histograms per suite, 3 example prompts per suite
with boundaries and teacher boundaries marked). STOP and report.

### Phase 2 — Stage 1 Chain 2-epoch smoke → gate G-b (≈ 12 GPU·h)
Only after G-a passes (or the user says go).
```
$PY $CODE/tools/ksp9/train_ksp9.py --config ksp9_chain --suite chain --out $RUNS/k9_s1_chain_smoke \
  --bpp-root $BPP_ROOT --plan <chain plan> --sidecar <chain sidecar> --data-root $DATA256 --world-size 6 \
  --init-checkpoint $RUNS/k9_s0v91_chain/checkpoints/latest.ckpt --stop-after-epoch 2
accelerate launch --num_processes 6 $CODE/tools/ksp9/train_ksp9.py --worker --out $RUNS/k9_s1_chain_smoke
```
REAL schedule (7-epoch curriculum: w_diff 0.1 → 1 over the first 20 %, β frozen at 0 for the first 10 %), stopped after
epoch 2. BPP reference at the same point: the `bpp_r1_regression` config prepared with the same selection, world size
and `--stop-after-epoch 2` (it is the R1 code path; it also gives the BPP step time on the same GPUs).
Evaluate (held-out Chain, `--seed 2 --n-inits 50`, 500 episodes per condition, `--ksp9-mask-flip vertical --image-root $DATA=$DATA256`):
clean for both; `--prompt-transform pause_long --log-attention` for the v9 smoke. Then
```
$PY $CODE/tools/ksp9/k9_gate_a.py … --suite-run chain=$RUNS/k9_s1_chain_smoke --checkpoint epoch_0002_ema.ckpt --out $AUD/k9_gb_ga
$PY $CODE/tools/ksp9/k9_gate_b.py --out $AUD/k9_gb --smoke-run $RUNS/k9_s1_chain_smoke --bpp-ref-run <bpp 2-ep run> \
  --clean-eval <v9 clean eval> --bpp-clean-eval <bpp clean eval> --pause-eval <v9 pause_long eval> \
  --gate-a-json $AUD/k9_gb_ga/ga_chain.json
```
**Gate G-b (spec §8, verbatim)**: clean success ≥ BPP@2ep − 2; β > 0.1; attention mass on inserted chunks < 10 %;
k* overshoot < 20 % (on held-out D′); INFERENCE step time ≤ 1.25× BPP (training step time is reported only; 1.3–1.5× expected). **β stuck near 0 = the task coordinate gives no better anchor than absolute
pose → method-level failure: STOP and diagnose** (first check whether PE is swamped by p_i: report |PE| vs |p_i| norms
from one batch; a PE-scale run is a method change → user decision).
Commit `docs/collaboration/results/K9_P2_gate_b.md` with per-decile log tables (l_diff, l_rec, l_inv, l_loc, K,
beta_value, loc_acc, loc_overshoot, step_seconds). STOP and report.

### Phase 3 — main runs + evaluation matrix → gate G-c
Only after G-b passes (or the user says go). Priority: Chain first (W2), Combination in parallel when GPUs allow.
1. Stage 0 for each suite is reused from Phase 1. Main runs (official epochs: Chain 7, Combination 13):
   ```
   … train_ksp9.py --config ksp9_chain --suite chain --out $RUNS/k9_s1_chain --init-checkpoint $RUNS/k9_s0v91_chain/checkpoints/latest.ckpt …
   … train_ksp9.py --config ksp9_combination --suite combination --out $RUNS/k9_s1_comb --init-checkpoint $RUNS/k9_s0v91_comb/checkpoints/latest.ckpt …
   ```
2. Baselines (same selection, from scratch, official epochs, seed 0): **BPP R1** (existing 128 px checkpoints;
   re-evaluate with the identical protocol), **BPP R1 @256** = `--config bpp_r1_256` (resolution-matched: v9 and M0_tempo
   train on canonical_256), and **M0_tempo** = `--config m0_tempo` (the BPP R1 code path @256 + exactly the v9 prompt
   augmentation), both suites. G-c compares against the better of BPP R1 and BPP R1 @256.
3. Checkpoint selection (BPP / PACE rule, state it in the paper): every epoch's EMA is saved as
   `checkpoints/epoch_XXXX_ema.ckpt`; evaluate each on the held-out tasks (clean, `--seed 2 --n-inits 20`) and pick the
   best `unseen_test_mean_score`; apply the same rule to M0_tempo. BPP R1: as reported (record which rule).
4. Evaluation matrix on the selected checkpoints (Chain and Combination, held-out tasks, `--seed 2 --n-inits 100` = 1000
   paired episodes for clean; `--n-inits 50` for the others; v9 with `--ksp9-mask-flip vertical`; every 256-trained model with
   `--image-root $DATA=$DATA256`):
   clean; `pause_long`; `speed_0.5`; `mixed`; `retry`; `--perturbation P1|P2|P3|P4`; `--relocation` (objects shifted
   5 cm, new condition) — for v9, BPP R1 (@128 and @256) and M0_tempo. Add `--log-attention` on clean and pause_long (figure 1).
**Gate G-c (spec §8, verbatim)**: clean ≥ BPP R1; pause_long / speed_0.5 drop ≤ 5; P2–P4 recovery ≥ 50 %; object
relocation ≥ BPP + 10.
Report per suite: success with Wilson / bootstrap 95 % CI, paired differences vs BPP R1 and M0_tempo
(`tools/ksp/eval_analyze.py compare`), and the three mechanism figures' numbers: (1) attention mass on inserted chunks
(BPP ≈ 40 % → v9 ≈ 0; from `prompt_inserted_chunks` + `attn_chunks`), (2) recovery rate vs pre-perturbation progress
(P2–P4, binned by `perturbation.trigger_step` / episode stage), (3) K distribution per suite (from the trial
`ksp_compiled.K`). Commit `docs/collaboration/results/K9_P3_main.md`. STOP and report.
If G-c fails: finish the evaluation, collect the diagnostics (K distribution, Jaccard, overshoot, β, inserted-chunk
attention), STOP. No fallback to any older method; Fable + Opus revise with the user.

### Reporting format (every phase)
`docs/collaboration/results/K9_<phase>.md`: exact commands; source commit; config / checkpoint SHA256; GPU set; tables
with n, success, 95 % CI and paired differences; wall time and GPU hours; deviations; open issues. Small JSON summaries
under `docs/collaboration/results/K9_<phase>/`. Then STOP and report to the user with a 5-line summary.
