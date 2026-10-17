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
(§2–§8); `docs/collaboration/worklog/2026-10-15_opus_ksp9.md` (what was decided in code; v9.1 / v9.2 additions in
`…_opus_ksp9_1.md`, `…_opus_ksp9_2.md`; spec §14 / §15); this runbook;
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
  v9.2: robot-invisible world view `obs/agentview_world_256` (same files, same raw orientation; Phase 1 step 2 renders
  it). Eval reads the prompt renders with `--ksp9-world-key agentview_world_256` (default) and renders the current
  world view in the env workers (robot hidden, same flip as the masks); with `KSP9_DUMP_MASK=<dir>` the dump also
  holds `world` (normalised) — its static scene must overlay `image` exactly.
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

### Phase 1 — Stage 0 (plateau model) → gate G-a (v9.2, spec §15; ≈ 1–2 GPU·h per suite + rendering)
History: v9.0 Stage 0 collapsed to K = 2 (`results/K9_P1_gate_a.md`); v9.1 fixed the matching bootstrap (§14); the P1b
feature diagnostics then showed that teacher boundaries sit at PLATEAU EDGES and that chord reconstruction rewards
cutting curves (`results/K9_P1b_feature_diag.md`, spec §15.1). v9.2 replaces the boundary gates + L_rec / L_gate by a
two-regime plateau chain on robot-invisible world images (code ≥ the `ksp9: v9.2 …` commits; config defaults
`encoder.extractor: plateau`, `encoder.world_image: invisible`, `data.world_image: invisible`). Policy, encoder,
data protocol, matching and the evaluator are unchanged. The v9.1 extractor stays available as
`encoder.extractor: gates` (record only; do not run it unless asked).

**Order (do not skip):**
0. Pull the new head into the k9 worktree; re-run Phase 0 step 1 tests (now incl. `ksp9/tests/test_plateau.py`,
   `ksp9/tests/test_v92_plumbing.py` and the v9.2 tests at the end of `ksp9/tests/test_ksp9_server.py`). All must pass.
1. **Wait for `results/K9_P1c_plateau_diag.md` = pass** (spec §15.5; a separate SSH task: still / change ‖Δw‖ ratio,
   threshold-plateau K and edge recall, plateau reconstruction teacher vs uniform / random, on mask+fill / unmasked /
   robot-invisible). If it fails, STOP (the spec prescribes patch-level object-region features next, decided by Fable +
   Opus; nothing is trained). **Normalisation (§15.6.3):** P1c, and the re-run of the two P1b columns that P1c
   includes (check 1 change ratio / recall, check 2 reconstruction landscape), use the TRAINING prompt normaliser:
   `tools/ksp9/checks/k9_feature_diag.py --normalize prompt` (default; the P1b run fed raw [0, 1]) and the same helpers
   in the P1c script (`policy.normalizer.get_prompt_normalizer()` on the images, `policy.normalize_world` on the
   robot-invisible renders, `enc.vit_input_check = True`). The check raises `ViT input … is not CLIP-normalised` if
   the ViT sees raw / uint8 / doubly normalised pixels — do not bypass it; report the printed min / max / mean.
   Report the P1b columns side by side: P1b (raw) vs re-run (normalised).
2. **Render the robot-invisible world view** (`obs/agentview_world_256`, agentview only, every robot0_ / gripper0_ /
   mount0_ geom hidden for rendering, physics untouched, same state mapping and flip convention as `agentview_rgb_256`).
   First the R1 low-data subset + held-out tasks (the existing `jobs_r1.json`), any number of workers, one EGL device each:
```
cd $CODE/tools/data256
MUJOCO_EGL_DEVICE_ID=<gpu> setsid nohup $PY render256.py worker --robot-invisible --out-root $DATA256 \
  --bpp-root $BPP_ROOT [--asset-marker …as for the RGB render] > $AUD/k9_world_render_<gpu>.log 2>&1 &
$PY render256.py status --robot-invisible --out-root $DATA256     # jobs / finished / failures / leak_demos
```
   Claims / results go to `$DATA256/_claims_world` / `_results_world`; a file whose RGB render is not finished is
   skipped (re-run the worker later). Requirements: `failures = 0`, **`leak_demos = 0`** (robot pixels in the
   segmentation of the hidden scene). Report per suite: median `first_frames_maxdiff`, `still_pair_frac`,
   `outside_mask_absdiff` (shadows only; large values = wrong frame mapping), and save side-by-side PNGs (rgb_256 |
   world_256 at frames 0, T/2, T−1) of 2 demos per suite. The full 50-demo files (`--stage full_*`) are rendered the
   same way after their RGB stage-2 render finished; they are needed only if a later phase uses those demos.
3. **Stage 0 v9.2** (fixed world features of the robot-invisible renders; ViT frozen; only the emission MLP,
   σ_s / σ_c and the two switch logits train; β = 0; no diffusion forward; localisation = parameter-free geometric):
```
$PY $CODE/tools/ksp9/train_ksp9.py --config ksp9_stage0 --suite chain --out $RUNS/k9_s0v92_chain \
  --bpp-root $BPP_ROOT --plan <chain plan> --sidecar <chain sidecar> --data-root $DATA256 --world-size 6
accelerate launch --num_processes 6 $CODE/tools/ksp9/train_ksp9.py --worker --out $RUNS/k9_s0v92_chain
# same for --suite combination --out $RUNS/k9_s0v92_comb
```
   The data loader prints a LOUD warning if `obs/agentview_world_256` is missing and falls back to mask + fill: any
   such warning = STOP, render first. Watch `ksp9_train_log.rank0.jsonl` (one row per step): `l_seq`, `l_static`,
   `l_inv` (`l_rec` = `l_gate` = 0 by construction), `K`, `K_soft`, `K_partner`, `n_edges`, `sigma0`, `sigma_s`,
   `sigma_c` (σ_c / σ_s must stay > 1), `p_pt`, `p_tp`, `qP_mean`, `qP_static` (posterior "still" on pause-inserted
   chunks; expected → ≥ 0.9), `match_mode` (forced_monotone → hungarian_adaptive at 30 %), `mu_eff`,
   `matched_cost_median`, `n_unmatched`, `geo_acc`, `geo_overshoot` (geometric localiser on D′), `step_seconds`.
   Expected: K near K_teacher from the first steps (Chain ≈ 4, Combination ≈ 3) because the Gaussian initialisation
   already separates still from moving on invisible renders; training should mostly sharpen σ_s / σ_c and the switch
   rates. Report per-decile tables of all fields.
4. **G-a v9.2** (the tool rebuilds the encoder from the run config; world renders when `world_image: invisible`;
   prompt images normalised exactly like training):
```
$PY $CODE/tools/ksp9/k9_gate_a.py --bpp-root $BPP_ROOT --out $AUD/k9_ga_v92 --world-key agentview_world_256 \
  --suite-run chain=$RUNS/k9_s0v92_chain --suite-run combination=$RUNS/k9_s0v92_comb \
  --test-manifest-glob chain='<chain held-out manifests glob>' --test-manifest-glob combination='<comb held-out glob>' \
  --world-sidecar chain=<object-state sidecar dir> --world-sidecar combination=<dir> --demos-per-task 5
```
   A `WARNING G-a: … missing … masks used` line means a file without world renders was read: render it and re-run.
   `--normalize prompt` is the default (training prompt normaliser + the loud ViT-input check; never pass `none` for
   the gate). Pause Jaccard excludes edges inside the inserted chunks (±1) on both sides (§15.6.1: a pause in mid
   transit is a genuine still state); during Stage 0, plateaus made ≥ 50 % of inserted pause chunks get no unmatched
   penalty (`n_pause_plateaus` in the log).

**Query-frame convention (spec §14.5, before ANY Stage 1 run):** `k9_p0_data_checks.py --run <prepared Stage 1 run>
--out $AUD/k9_p0/data_v91 --skip a,m` runs check q (deterministic: index-coded replay frames through the dataset's own
sampler; the second obs frame must be `within + query_frame_offset`). If it fails with a single consistent offset,
set `ksp9_data.query_frame_offset` to the measured value in a COPY of the Stage 1 configs (engineering; report it);
inconsistent offsets → STOP.

**Gate G-a v9.2 (spec §15.4, verbatim thresholds)**: K_detected median = K_teacher median per suite (Chain ≈ 4,
Combination ≈ 3; K_teacher = teacher boundaries + 1); plateau edges recall the teacher boundaries ≥ 0.8 (±1 chunk);
plateau-edge Jaccard before / after pause and speed (training ranges) ≥ 0.8, **speed_0.5 reported separately**;
geometric k* accuracy on D′ ≥ 0.8 and overshoot < 15 % (**superseded by the §15.9 continuous criteria, addendum
below**). Also report (not gated): edge precision (all edges / plateau
starts only), held-out recall and k* numbers, and the pause Jaccard of demos whose inserted pause fell inside a transit
vs on a plateau if you can tell from the K change (a pause in mid-air creates an extra plateau by construction).
σ₀ = max(median first / last-2-chunk change, 0.02 × p90) (§15.6.2; `encoder.plateau_sigma0_*`); speed_0.5 is the
known risk on masked / real images — report its Jaccard separately.
Not passing: do NOT tune. Commit `docs/collaboration/results/K9_P1d_gate_a_v92.md` (+ `ga_*.json`, K vs K_teacher
histograms per suite, 3 example prompts per suite with plateau edges (P→T, T→P) and teacher boundaries marked, the
rendering report of step 2). STOP and report.

**Phase 1 addendum — continuous task coordinate (spec §15.9, code ≥ `ksp9: continuous task coordinate …`).
No Stage 0 retraining.** The localiser is now threshold-free (nearest point of w_t on the prompt's path; p_t = k + ρ;
no rest band / σ_s) and the attention distance is |p_i − p_t|; the K / edge / Jaccard parts of G-a are unchanged.
1. Pull; re-run Phase 0 step 1 tests (`ksp9/tests` incl. the new localiser / distance / dp tests).
2. Re-run G-a on the **v92c** Stage 0 checkpoints (same command as step 4 above, new `--out $AUD/k9_ga_v92c_p`),
   and `tools/ksp9/checks/k9_loc_errors.py` on the same runs (its rows now carry p*, p_target, dp).
3. **Localisation criteria (§15.9.4, replace the k* accuracy / overshoot gate)** on dp = p* − p_target
   (p_target = k̂ + ρ′ of the partner row mapped to the prompt), training split, every suite:
   frac(|dp| ≤ 0.25) ≥ 0.85; wrong plateau frac(|dp| ≥ 0.75) < 0.10; overshoot frac(dp > 0.25) < 0.15; report
   median |dp|. The integer k* accuracy stays as a reference column; report all numbers per split and suite (held-out
   too), plus the dp_far_by_class table of k9_loc_errors (where |dp| > 0.25 falls: edge / mid / plateau).
   The K and Jaccard criteria are as in the v92c report (§15.8 K definition).
4. Commit `docs/collaboration/results/K9_P1e_gate_a_continuous.md`. **On pass** go to Phase 2 (Stage 1 Chain 2-epoch
   smoke) as soon as GPUs 0–5 are free; Stage 1 starts from the v92c Stage 0 checkpoint (the comparator inputs are
   the new geometric features: distances to vertex / polyline k, ρ on polyline k, p_t − k). **Not passing**: STOP and
   report; do not tune.

**Phase 1 addendum 2 — object-state reference (spec §15.10, code ≥ `ksp9: object-state reference p_obj …`).**
G-a is RELEASED (§15.10.3: the structural checks pass; Chain frac(|dp| ≤ 0.25) = 0.81 is a reference-frame question).
The p_obj diagnostic runs on **g6 / g7 in parallel with Phase 2** (v92c checkpoints, no retraining):
```
$PY $CODE/tools/ksp9/k9_gate_a.py … --suite-run chain=$RUNS/k9_s0v92c_chain --dp-ref object --out $AUD/k9_ga_v92c_obj_chain \
  --world-sidecar chain=<object-state sidecar dir>          # same for combination on g7
$PY $CODE/tools/ksp9/checks/k9_loc_errors.py … --world-sidecar chain=<dir> --out $AUD/k9_loc_v92c_obj
```
`--dp-ref object` (default) scores p* against p_obj = k̂ + ρ_obj (ρ_obj = path-length fraction of the transit's
moving object / articulation joint from the simulator sidecar — SIMULATION VALIDATION ONLY, never a model input);
`--dp-ref self` reproduces P1e. Report per suite / split / class (edge, mid, plateau): frac(|p* − p_obj| ≤ 0.25),
frac(|p_self − p_obj| ≤ 0.25), both medians, the sign of p* − p_obj (over / under fractions, signed median) and
obj_undefined. Decision rule (§15.10.1): Chain frac(|p* − p_obj| ≤ 0.25) ≥ 0.85 and p_self no closer to p_obj than
p* → localiser passes against the physical reference; otherwise the localiser needs work in mid-transit (Fable +
Opus decide; the smoke checkpoint can be re-evaluated, the localiser has no parameters). Commit
`docs/collaboration/results/K9_P1f_object_reference.md`.

**GPU order (0414, §15.10):** g0–5, as soon as Chain BPP R1@256 ends → Stage 1 Chain 2-epoch smoke (≈ 3 h) → if G-b
passes, Chain 7-epoch main training. g6 / g7 → the p_obj diagnostic and the BPP 2-epoch reference. The two Combination
baselines (≈ 10 h) never block the method line: on 1010 if approved, otherwise after the Chain main training.

**Phase 1 addendum 3 — phase-aware localiser (spec §15.11, code ≥ `ksp9: phase-aware nearest-point localiser …`).**
Still rows snap to the nearest plateau vertex (p = k), changing rows to the nearest transit point (p = k + ρ); the
phase comes ONLINE from the plateau emission on the row's last-chunk world change (prompt's σ₀; no progress memory;
eval keeps a one-chunk ring buffer, reset per episode; training reads the query frame 20 steps earlier).
`localizer_phase: off` = the §15.9 unconstrained ablation. Re-run G-a (`--dp-ref object`, v92c checkpoints) and
`k9_loc_errors.py --world-sidecar …` on **g6 / g7 in parallel with the smoke**: the gate uses the online phase; also
report `oracle_*` (Viterbi phase, upper bound), `off_*` (unconstrained) and the online-vs-Viterbi phase confusion,
per class as before. **If Chain still fails frac(|p* − p_obj| ≤ 0.25) ≥ 0.85 with the online phase, stop the
smoke** and report. Commit `docs/collaboration/results/K9_P1g_phase_aware.md`.

**Phase 1 addendum 4 — v9.3 localiser (spec §15.12, code ≥ `ksp9: v9.3 localiser …`).** Three fixes, no
retraining: (A) the world branch is NEVER augmented (`world_augment: off`; prompt, partner, query, query_prev and
eval all use the deterministic eval transform; the content branch keeps BPP's augmentation) — this was the
training-time localisation gap (0.41–0.52 vs 0.84); (B) the localiser measures distances in the task-weighted patch
metric (`localizer_metric: task_weighted`: per-patch seeded projection 768 → 16 scaled by √ of the PROMPT's
patch-change map, floor 0.1/P, 3136-d; vertices, polylines and rows all embedded; extraction unchanged);
(C) `localizer_phase: static_only` (still → vertices only, changing → unconstrained). Re-run G-a (`--dp-ref object`,
online phase) and `k9_loc_errors.py --world-sidecar …` on the v92c checkpoints (g6 / g7). Expectation: Chain
frac(|p* − p_obj| ≤ 0.25) ≥ 0.85. Report as P1g, plus `localizer_metric` / `localizer_phase` recorded in `ga_*.json`.
Commit `docs/collaboration/results/K9_P1h_v93_localiser.md`. If Chain < 0.85: STOP and report (no smoke).

### Post-G-b batch (spec §16.2; launch the moment G-b passes on the v9.6 smoke) — in this order
Same protocol as the smoke (Chain, R1 low-data, seed 0, `--stop-after-epoch 2` for screening runs; held-out Chain
eval `--seed 2 --n-inits 50`, 500 episodes per condition: clean, pause_long, speed_0.5). Estimates on 0414.
1. **PE-only** `ksp9_chain_smoke_v96_peonly` (β = 0 the whole run): g0–5, ≈ 3 h + eval 3 × 1 GPU·h.
2. **abs-PE + bias** `ksp9_chain_smoke_v96_abspe`: g0–5, ≈ 3 h + eval 3 × 1 GPU·h. (1 + 2 + the v9.6 smoke + BPP@2ep = the
   §16.2.2 2 × 2 table on clean LIBERO-Gen.)
3. **BPP + static de-duplication** `bpp_static_dedup_pixel` and `bpp_static_dedup_robot` (BPP R1 code path; prompt keeps
   at most one chunk per static run, in training AND at eval: add `--static-dedup pixel|robot` to every eval of these
   checkpoints): g0–5, ≈ 2.5 h each + eval 3 × 1 GPU·h each. These are the "pause invariance by construction" controls.
4. **Non-privileged world view** (§16.1.2): `make_plate_world.py --data-root $DATA256 --shard i --num-shards 8` (CPU,
   ≈ 1 h for the R1 files) → P1c-style diagnostic on the same 80 demos with the plate image
   (`tools/ksp9/checks/k9_plateau_diag.py …` now also reports `masked_plate` and `false_changing_on_static` per image)
   on g6 (≈ 1 GPU·h) → Stage 0 `ksp9_stage0_plate` on g7 (≈ 20 min) → smoke `ksp9_chain_smoke_v96_plate` (init: that
   Stage 0) on g0–5 ≈ 3 h; eval with the online per-env plate (the encoder's `world_image: masked_plate`;
   `--ksp9-plate-dilate-px 7`). Report the gap to the invisible-render smoke.
5. **Oracle + noise curve** (§16.2.3) on the v9.6 smoke checkpoint, clean held-out Chain, 500 episodes each, g6 / g7:
   `--ksp9-pt-source oracle --ksp9-object-sidecar <chain object-state sidecar>` (VALIDATION ONLY) and
   `--ksp9-pt-noise σ` for σ ∈ {0, 0.1, 0.25, 0.5, 1.0} (geometric p_t + noise) ≈ 6 × 1 GPU·h. Plot success vs the
   localisation error (σ; oracle = 0).
6. **Recovery curve** (§16.2.5, figure 2): P1–P4 perturbation evals of the main checkpoints (v9, BPP R1@256, M0_tempo;
   ksp9 trials now log `ksp9_p_at_perturbation` / `ksp9_K`), then `tools/ksp9/k9_recovery_curve.py --eval-dir v9=… --eval-dir
   bpp=… --eval-dir m0=… --out $AUD/k9_recovery` → recovery rate by p_t at the perturbation (v9) and by time at the
   perturbation (all) ≈ 12 GPU·h.
7. **Aliasing example** (§16.1.1): none of the LIBERO-Gen Chain / Combination tasks we use revisits a world state (no
   open → take → close task: the drawer tasks are "open … and then put …"; checked against the task names in the
   results); the limitation example comes from the real robot (open → take → close).

### v9.6 (spec §15.16) — READ FIRST
P2b ruled out the bias and the HSMM drift (β = 0 → 11.6 %, Stage 0 HSMM → 13.4 %, as is 12.0 %, BPP 66 %): the
missing absolute proprio in the prompt CONTENT is the cause. Localisation stays world-only; the content token is BPP's.
1. **21:00 PDT, when the v9.5 smoke finishes (g0–5):** start the v9.6 smoke exactly like v9.5 (A below) with
   `--config ksp9_chain_smoke_v96 --out $RUNS/k9_s1v96_chain_smoke` (init v92c Stage 0, `--stop-after-epoch 2`). Resolved
   config checklist = the v9.5 list + **`prompt_proprio: absolute`**. G-a′ at 500, end-of-epoch-2: stage 1 reached ≥ 90 %
   + the G-b trio + inference step time, as for v9.5.
2. **In parallel on g6 / g7:** evaluate the v9.5 smoke checkpoint (`epoch_0002_ema.ckpt`, held-out Chain clean, 500
   episodes, `--seed 2 --n-inits 50`, success + stage-1-reached) → `results/K9_P2c_v95_eval.md`.
   **Interpretation:** v9.5 ≈ 12 % confirms the proprio hypothesis (HSMM fixed, still no WHERE → still fails);
   v9.5 ≈ BPP means the HSMM drift WAS the cause after all and P2b (b) failed for another reason (content branch
   trained under the drifting window) → STOP and report.
3. After the smoke (first batch, 2 epochs each, same protocol): `ksp9_chain_smoke_v96_peonly` (β = 0 the whole run =
   PE only) and `ksp9_chain_smoke_v96_abspe` (`prompt_pe: absolute` + bias) — separate PE and bias contributions.
   `prompt_proprio: none` remains only as the ablation that reproduces P2.
4. **P2c partial outcome (2026-10-16 22:00 PDT, 3 tasks / 150 episodes) and the v9.6 read-out rule.** v9.5 = 36.0 %
   (first sub-task 79 %) vs P2 12.0 % (51 %) vs BPP 52.7 % (87 %) on the same three tasks: neither case of item 2.
   Reading (Fable): BOTH causes were real — the HSMM drift hurt at training time (freezing it recovers 12 → 36; the
   eval-time swap of P2b could not repair a policy trained under the drift) and the missing WHERE is still open
   (36 < 53; the first-sub-task deficit 79 vs 87 falls in the approach / grasp phase, where the coordinate is constant
   and absolute proprio is the only source of the target configuration). Let P2c run to 500 episodes (it is the
   `prompt_proprio: none` record). The v9.6 smoke is the test — change NOTHING. Read it out as follows (G-b unchanged):
   a. **Early read.** As soon as the v9.6 clean eval has finished the same three tasks (open_the_middle_drawer…,
      open_the_top_drawer…, push_the_plate…), post v9.6 / v9.5 / BPP on those three (success + first sub-task);
      do not wait for the full 500.
   b. **G-b passes on the full set** (clean ≥ 64 %, β > 0.1, inserted-chunk attention < 10 %, inference step time
      ≤ 1.25×): post-G-b batch in the written order; no need to wait for Fable.
   c. **Middle** (full-set clean < 64 % but ≥ P2c + 10 points on the tasks both runs finished): proprio helped but did
      not close the gap. Run, in this order, without changing anything (all code is in 35b3b2f):
      1. oracle p_t on the v9.6 checkpoint (post-G-b item 5, the σ = 0 oracle point only; g6, ≈ 1 GPU·h) → how much
         of the remaining gap is localisation error (VALIDATION ONLY: sim object state);
      2. `--config m0_tempo --stop-after-epoch 2` on g0–5 (BPP R1 code path @256 + exactly the v9 prompt augmentation
         `p_aug: 0.5`; ≈ 2.5 h) + clean held-out eval 500 → the balanced 2-epoch reference (BPP R1 trains on clean
         prompts, `p_aug: 0.0`; the smoke trains on augmented ones).
      Decision: v9.6 ≥ M0_tempo@2ep − 2 → G-b passes under the balanced criterion → post-G-b batch as in (b).
      Otherwise report both numbers to Fable and do NOT start the main run: if the oracle point closes ≥ half of the
      gap to M0_tempo@2ep the localiser is the bottleneck; if not, run post-G-b items 1–2 (PE-only, abs-PE) as the
      diagnosis and report. No method change either way.
   d. **No gain** (full-set clean < P2c + 10 on the tasks both runs finished): the proprio hypothesis was wrong → STOP
      and report; launch c.1 (oracle p_t, 1 GPU·h) anyway — it is cheap and the next question is the same.
5. **G-b on the v9.6 smoke (2026-10-17 03:00 PDT, 580cdfa) = middle case. Decisions (Fable, 03:40 PDT).**
   Numbers: clean 50.0 % (first sub-task 91.2 %, success | first ≈ 0.55); v9.5 36.8 % (87.2 %, 0.42); β 2.41;
   overshoot 0.06; inserted-chunk attention 0.157; inference step time 1.29× (measured with the proj-64 G-a on the same
   card); oracle p_t 49.6 % = geometric 50.0 %. Balanced references (official 7-epoch schedule, 6 GPUs, epoch-2 EMA
   checkpoints, 500 episodes): BPP R1@256 57.6 % (81.8 % at 7 ep), M0_tempo 60.0 % (79.4 %).
   a. **G-b ruler from now on:** clean ≥ M0_tempo@2ep − 2 = **58.0 %** (balanced) and ≥ BPP R1@256@2ep − 2 = 55.6 %
      (minimum). The 66 % reference (2-GPU BPP run) is retired; mark it "not the official schedule" wherever it appears.
      The inserted-chunk-attention gate (< 0.10) is replaced by the outcome criterion **pause_long − clean ≥ −2 points**;
      attention mass stays a logged figure (with a shared coordinate, duplicated static chunks share PE and content, so
      softmax mass grows with their count — the 0.10 number was set for a different architecture). Step time: re-measure
      on an idle card before judging; 1.29× under interference is not a fail.
   b. **Main run: do NOT start.** Oracle p_t = geometric p_t ⇒ localisation is not the bottleneck; the −10 points are
      in the policy's use of PE(τ) and / or the bias, and the running 2 × 2 attributes them. Wait for PE-only (≈ 1 h) and
      abs-PE + bias (≈ 4 h, d980b95). Report the 2 × 2 (clean / pause_long / speed_0.5; first sub-task; success | first;
      per task) with M0_tempo@2ep as the "abs PE, no bias" cell and BPP R1@256@2ep beside it →
      `results/K9_P2d_v96_gate_b.md`. Fable decides the fix from that table; nothing in the method changes before it.
   c. **Meanwhile on g6 / g7 (evaluation only):** (1) v9.6 smoke: pause_long and speed_0.5 if not already evaluated;
      (2) M0_tempo@2ep and BPP R1@256@2ep: pause_long and speed_0.5, same protocol (first policy-level look at motivation 1);
      (3) the per-task / per-sub-task breakdown of v9.6 vs M0_tempo@2ep vs BPP R1@256@2ep on clean (success, first
      sub-task, success | first). Put all of it in `K9_P2d_v96_gate_b.md`.
   d. **proj-64 (P1i′) failed on Chain** (0.839 / 0.782 vs 0.836 / 0.770 at 16-d): the cached-projection line is closed
      for both suites. Every Stage 1 run from here (smokes and main) uses the online `full` patch space with the 16-d
      task-weighted localiser — the P1h-validated configuration the smokes already use. Keep the Combination 64-d cache
      as a stored artifact only; build no further caches.
   e. Storage: keep deleting superseded runs; before the 2 × 2 evaluations make sure ≥ 60 GB are free.

### v9.5 (spec §15.15, code ≥ `ksp9: v9.5 …`) — READ FIRST; supersedes the Phase 2 / 2b instructions below where
they differ
P2 failed (clean 12 % vs 66 %) because Stage 1 kept training the HSMM (σ_s 1.1 → 7.1, static 0.92). Now: the HSMM is
fitted in Stage 0 only and FIXED in Stage 1 (`encoder.hsmm_trainable_stage1: off`; `on` = P2 ablation); the Stage 1
loss is L_diff alone (`ksp9_train.stage1_event_losses: off`; w_diff = 1 from the start; β frozen for the first 10 %
as before); Stage 1 loads no partner except 5 % of batches for the no-grad diagnostics (`data.partner: false`,
`partner_diag_prob: 0.05`; geo_dp_within etc. are averaged over those steps, `<key>_n` = count per log row).

**A. v9.5 smoke — g0–5 now** (online, `full` patch space with the validated 16-d localiser of P1h; init = the v92c
Stage 0 HSMM):
```
$PY $CODE/tools/ksp9/train_ksp9.py --config ksp9_chain_smoke_v95 --suite chain --out $RUNS/k9_s1v95_chain_smoke \
  --bpp-root $BPP_ROOT --plan <chain plan> --sidecar <chain sidecar> --data-root $DATA256 --world-size 6 \
  --init-checkpoint $RUNS/k9_s0v92c_chain/checkpoints/latest.ckpt --stop-after-epoch 2
accelerate launch --num_processes 6 $CODE/tools/ksp9/train_ksp9.py --worker --out $RUNS/k9_s1v95_chain_smoke
```
Resolved config check: `patch_space: full`, `localizer_proj_dim: 16`, `world_source: online`, `world_vit:
frozen_copy`, `world_proj: fixed`, `world_augment: off`, `localizer_metric: task_weighted`, `localizer_phase:
static_only`, `hsmm_trainable_stage1: off`, `stage1_event_losses: off`, `partner: false`. Train log: `l_seq` /
`l_static` / `l_inv` = 0, `w_diff` = 1, `sigma_s` / `sigma_c` / `p_pt` / `p_tp` CONSTANT (= the v92c values), report
`step_seconds` and the `t_*` profile fields (expect a lower step time than P2).
G-a′ at step 500 (`k9_gate_b.py --ga-prime-only`, ≥ 0.75; it weights the rows by `geo_dp_within_n`). At the end of
epoch 2: first-order check **"stage 1 reached" ≥ 90 %** (BPP 95 %) on held-out Chain clean, then the G-b trio (clean ≥
BPP@2ep − 2, β > 0.1, inserted-chunk attention < 0.10) and the inference step time (below).
**B. P2 diagnostics — g6 / g7, in parallel, no retraining** (P2 smoke checkpoint `epoch_0002_ema.ckpt`, held-out
Chain clean, `--seed 2 --n-inits 50`, 500 episodes each, the usual ksp9 eval flags):
`eval_run.py … --ksp9-eval-beta 0` (attention bias off) and `eval_run.py … --ksp9-hsmm-from
$RUNS/k9_s0v92c_chain/checkpoints/latest.ckpt` (Stage 0 HSMM swapped in; world branch and the rest unchanged).
Report success, stage-1-reached, β, query static fraction and ρ_t from the trace → `results/K9_P2b_diag.md`.
**C. Inference step time (the G-b step-time criterion, §15.15.5):** add `--ksp9-time-inference` to one clean eval of
the v9 checkpoint and to one of the BPP R1@256 Chain checkpoint, same runner settings, same GPU
(`inference_times.json`); `k9_gate_b.py … --infer-eval <v9 eval> --bpp-infer-eval <bpp eval>` gates the median ratio
≤ 1.25. The training step-time ratio is reported only, and only vs a BPP run with the same number of GPUs.
**D. proj line (Phase 2b with 64-d):** build the 64-d cache (`cache_world_features.py build … --localizer-proj-dim 64
--cache-root /data/guanchenhao/ts_bpp/data/world_cache_v95_p64`, ≈ 25 KB/frame, ≈ 70 GB; manifest; verify with the
same `--localizer-proj-dim 64`) → Stage 0 proj-64 (`--config ksp9_stage0` → `$RUNS/k9_s0v95p64_{chain,comb}`) →
G-a on those (`--world-cache …/world_cache_v95_p64`) = **P1i′, must pass Chain/Combination frac(|p* − p_obj| ≤
0.25) ≥ 0.85** (+ the other P1h gates) → `results/K9_P1i2_proj64.md`. Main runs (`ksp9_chain` / `ksp9_combination`,
cache, proj-64, Stage 1 = L_diff only) warm-start from `k9_s0v95p64_*`.

### Phase 2 — Stage 1 Chain 2-epoch smoke → gate G-a′ (step 500) → gate G-b (≈ 12 GPU·h)
**v9.4 (spec §15.13, code ≥ `ksp9: v9.4 …`): the world branch is a frozen measurement.** P2a collapsed because the
world features were trainable (`world_proj: trainable` + the shared, L_diff-trained content ViT). Now the world
branch has its OWN frozen ViT copy (`world_vit: frozen_copy`; for the v92c Stage 0 checkpoint it is filled at load
from that checkpoint's frozen content ViT = the exact weights of the v92c fixed features; the warm-start record in
the run log shows `world_vit_source`) and `world_proj: fixed`; L_seq / L_static / L_inv train only the HSMM
parameters. **Restart from scratch** at the v9.4 head (new prepare); the resolved config must show
`world_vit: frozen_copy`, `world_proj: fixed`, `world_augment: off`, `localizer_metric: task_weighted`,
`localizer_phase: static_only`, `localizer: geometric`, `distance: continuous`. Report `step_seconds` vs the BPP
2-epoch reference: if > 1.25×, say so (the per-demo world-feature cache is the prepared engineering fix).
G-a′ is now a consistency check: training-batch `geo_dp_within` must stay ≈ the G-a value (≈ 0.84) at every logged
step, threshold 0.75 over the first 500 steps; `l_seq` must not collapse (it should stay near its Stage 0 level). Set `ksp9_data.object_sidecar` to the Chain object-state sidecar
in a COPY of the config if you want `geo_dp_within_obj` in the log (logging only). Start it together with the P1h
G-a re-run if GPUs allow; stop it if P1h fails on Chain.
**Gate G-a′ (§15.12) at step 500:** `$PY $CODE/tools/ksp9/k9_gate_b.py --ga-prime-only --smoke-run
$RUNS/k9_s1_chain_smoke --out $AUD/k9_ga_prime` → mean `geo_dp_within` of the first 500 Stage 1 steps (training
batches, same transform as G-a) ≥ 0.75. Not passing → stop the smoke and report. The train log shows
`query_static_frac`, `geo_dp_within`(`_obj`) and the eval trace `static` / `p_t`. **Re-prepare** `k9_s1_chain_smoke` at the current head
(the `ksp9_chain` config now names `localizer: geometric` and `distance: continuous`; check the prepared
`run.json` / resolved config shows them): Stage 1 localises with the parameter-free geometric localiser (comparator
frozen, no L_loc), losses L_diff + L_seq + L_static + L_inv; the eval trace logs p_t from the geometric localiser.
The comparator variant is the ablation `encoder.localizer: comparator` (not run now).
```
$PY $CODE/tools/ksp9/train_ksp9.py --config ksp9_chain --suite chain --out $RUNS/k9_s1_chain_smoke \
  --bpp-root $BPP_ROOT --plan <chain plan> --sidecar <chain sidecar> --data-root $DATA256 --world-size 6 \
  --init-checkpoint $RUNS/k9_s0v92c_chain/checkpoints/latest.ckpt --stop-after-epoch 2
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
k* overshoot < 20 % (on held-out D′; v9.2: the continuous dp overshoot frac(dp > 0.25) of G-a, dp_ref object); INFERENCE step time ≤ 1.25× BPP (training step time is reported only; 1.3–1.5× expected). **β stuck near 0 = the task coordinate gives no better anchor than absolute
pose → method-level failure: STOP and diagnose** (first check whether PE is swamped by p_i: report |PE| vs |p_i| norms
from one batch; a PE-scale run is a method change → user decision).
Commit `docs/collaboration/results/K9_P2_gate_b.md` with per-decile log tables (l_diff, l_seq, l_static, l_inv, K,
K_partner, n_pause_plateaus, beta_value, geo_dp_within, geo_overshoot, k_star_mean, rho_t_mean, step_seconds; l_loc
must be 0 with the geometric localiser). STOP and report.

### Phase 2b — world-feature cache (spec §15.13.4; the running v9.4 smoke stays ONLINE, do not restart it)
The world branch is frozen and deterministic, so main runs and ablations read precomputed world features
(`ksp9_data.world_source: cache`, `world_cache_root: /data/guanchenhao/ts_bpp/data/world_cache_v94`; encoder
`patch_space: proj` = every patch-level quantity in the localiser's seeded 768 → 16 projection, the only patch space
a ~8 KB/frame cache can reproduce exactly). Train-log profile fields on every logged step: `t_data` (previous backward
end → forward start: data + optimizer + EMA), `t_fwd`, `t_cpu_sync` (HSMM / Hungarian / localiser host sections),
`t_bwd_prev` — report them for the smoke (online) and for the first cached run.
1. Build (6 GPUs, one shard each; resumable; expect minutes):
```
for i in 0 1 2 3 4 5; do CUDA_VISIBLE_DEVICES=$i setsid nohup $PY $CODE/tools/ksp9/cache_world_features.py build \
  --checkpoint $RUNS/k9_s0v92c_chain/checkpoints/latest.ckpt --bpp-root $BPP_ROOT --data-root $DATA256 \
  --cache-root /data/guanchenhao/ts_bpp/data/world_cache_v94 --shard $i --num-shards 6 --device cuda:0 \
  > $AUD/k9_cache_$i.log 2>&1 & done
$PY $CODE/tools/ksp9/cache_world_features.py manifest --checkpoint … --bpp-root $BPP_ROOT --cache-root …/world_cache_v94
```
   Every file records `world_vit_hash`; the data path / G-a / eval refuse a cache whose signature differs from the
   model's. Any v9.4 checkpoint of the same world branch has the same hash (the v92c content ViT = the copy).
2. Equivalence: `cache_world_features.py verify … --demos 3 --random-frames 50` (cached vs online world_vectors,
   every chunk frame + 50 random frames; must print `passed: true`), the server tests
   (`test_v94_cached_world_equals_online_and_signature_is_checked`), and G-a on the v92c checkpoints twice:
   `k9_gate_a.py … --world-cache …/world_cache_v94` and `k9_gate_a.py … --patch-space proj` (online) - must agree to
   fp16 noise; both differ from P1h only through the projected patch space (top-k change / reg / change-map weights),
   report the deltas to P1h.
3. **One patch space for train, G-a and eval (FABLE-REVIEW 18, approved).** `patch_space: proj` is set in every
   run config (`ksp9_stage0`, `ksp9_chain`, `ksp9_combination`); `full` remains only for the running online smoke
   (its saved config predates the key) and as an ablation.
   a. **Stage 0 re-run under proj** (≈ 20 min per suite, g6 / g7, cache on): `train_ksp9.py --config ksp9_stage0
      --suite chain --out $RUNS/k9_s0v94p_chain …` (same for combination → `k9_s0v94p_comb`). The resolved config
      must show `patch_space: proj`, `world_source: cache`, `world_vit: frozen_copy`; the train log must not show the
      online-fallback warning.
   b. **G-a under proj** on `k9_s0v94p_*` (`k9_gate_a.py … --world-cache …/world_cache_v94 --dp-ref object`): the
      same gates as P1h (K, edge recall, Jaccard, Chain and Combination frac(|p* − p_obj| ≤ 0.25) ≥ 0.85, wrong
      plateau < 0.10, overshoot < 0.15); report every delta vs P1h (`results/K9_P1h_v93_localiser.md`). Commit
      `docs/collaboration/results/K9_P1i_proj_patch_space.md`. **If a gate drops below its threshold, do NOT relax
      it:** widen the per-patch projection to 64-d (`encoder.localizer_proj_dim: 64` in a COPY of the configs →
      ≈ 25 KB/frame, ≈ 70 GB; the cache signature includes the dimension, so rebuild the cache), re-run 3a/3b.
   c. **Stage 1 warm-starts from `k9_s0v94p_*`** (`--init-checkpoint $RUNS/k9_s0v94p_chain/checkpoints/latest.ckpt`),
      never from v92c (its HSMM was fitted in the 768-d patch space).
4. Main runs and ablations with the cache (a missing cache file falls back to online LOUDLY). Eval: add
   `--ksp9-world-cache …/world_cache_v94`: the prompt side comes from the cache, the robot's current rows are computed
   online with the SAME frozen ViT and the same 16-d projection (the checkpoint's `patch_space: proj`); eval_run
   refuses a cache whose signature (world_vit_hash, patch space, projection) differs from the model's and records
   `world_vit_hash`, `world_vit_source`, `patch_space` in the run metadata.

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
   pause_long split (§15.6.1, metrics only) for every model: `$PY $CODE/tools/ksp9/k9_pause_split.py --eval-dir
   <pause_long eval> --world-sidecar <object-state sidecar> --out $AUD/<model>_pause_split` → success, inserted
   attention mass and k* back-steps for pauses on a plateau vs in a transit (teacher phases).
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
