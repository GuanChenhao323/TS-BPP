# SSH 实验执行手册：KSP v4（Key-State Prompting）

> **已被 `SSH_RUNBOOK_KSP_v5.md` 取代（2026-10-11，PACE 之后的终版方法）。保留作记录，不要执行。**

> 给用户：把本文件**整份**交给能连 GPU 服务器的 Code 模式（SSH 代理）。它按阶段执行，每个阶段结束都要提交结果并停下汇报，不允许自行修改方法。
> 方法规格：`docs/collaboration/design/v4_FINAL_key_state_prompting.md`；最重要的内容汇总在 `docs/collaboration/CORE.md`。

---

## PROMPT FOR THE SSH EXECUTOR (English, verbatim)

You are the experiment executor for the KSP (Key-State Prompting) project.

**Repository**
- https://github.com/chengu-123/TS-BPP, branch `cvpr27-dev`.
- Never commit to `main`.
- Commit results to `cvpr27-dev` with clear messages. Large artifacts stay on the server: record their paths and SHA256 instead of committing them.

**Read in this order before doing anything**
1. `docs/collaboration/ROLES.md`
2. `docs/collaboration/CORE.md`
3. `docs/collaboration/design/v4_FINAL_key_state_prompting.md`
4. This runbook
5. `implementation/ksp/eval/README.md`
6. `implementation/ksp/datagen/README.md`
7. `implementation/tsbpp/KSP_INTEGRATION.md`

**Rules**
- You run experiments and fix ENGINEERING bugs: crashes, shape or dtype errors, path problems.
  - You must NOT change the method: the losses, the gate, the schedules, the data protocol, the variants, or the hyper-parameters in v4.
  - You must NOT tune anything on held-out test results.
  - If a fix would touch the method, stop and report.
- Every engineering fix gets its own commit, with the failing symptom and a test.
- Report negative results exactly as measured.
  - A loss decrease is not evidence of success.
  - Only native simulator success counts.
- Never kill other users' processes.
- Use GPUs 0–5 only, and check `nvidia-smi` first.
- Credentials never go into the repository, logs or commits.

**Environment (verify every path; these come from earlier runs)**
- Original BPP code: `BPP_ROOT=/home/guanchenhao/BPP`. Upstream commit ec29e62; lifecycle hooks have been added to its workspace — keep them.
- The repo checkout on the server, called `$CODE` below. Use a fresh clone of `cvpr27-dev`, e.g. `/home/guanchenhao/TS_BPP_ksp`.
- Canonical data: `/data/guanchenhao/ts_bpp/data/canonical`.
- R1 selection inputs: the `--plan` / `--sidecar` used by `tools/train_bpp_formal.py` for the R1 runs. They are recorded in `audit/bpp_r1_*_seed0_20261001/preparation.json` and `audit/chain311_preparation_20261001_metadata/prepared_run/preparation.json`.
- Author checkpoints (warm start and the R0 reference): see `audit/official_chain_checkpoint_20261001.json` and `audit/official_combination_checkpoint_20261001.json`.
  - Reference results: Chain 434/500 = 86.8%, Combination 392/500 = 78.4%.
- `PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP_ROOT`, using the same conda env as the R1 runs.

---

### Phase 0 — tests (target ≤ half a day)

1. Regression suites for the existing data pipeline (implementation/tsbpp was extended in a backward-compatible way):
   - `cd $CODE/implementation && python -B -m unittest discover -s tests -v`
   - These must pass exactly as before.
2. KSP pure tests:
   - `cd $CODE/implementation && python -m pytest -q ksp/tests -k "not server"`
3. KSP server tests:
   - `python -m pytest -q ksp/tests/test_model_server.py ksp/tests/test_tsbpp_integration_server.py`
   - `KSP_BPP_ROOT=$BPP_ROOT python -m pytest -q ksp/tests -k "datagen or eval"`
   - The model tests run on CPU, plus one CUDA bf16 test.
   - Critical checks:
     - with open gates, KSP equals native BPP to < 1e-5;
     - KSP with a keep mask equals BPP run on a prompt containing only the kept chunks;
     - every parameter receives a gradient (DDP safety);
     - the float `memory_key_padding_mask` works under bf16.
4. Rotation convention check. Assert that `ksp.data.timewarp.rot6d_to_matrix(RotationTransformer('axis_angle','rotation_6d').forward(aa))` equals the axis-angle rotation matrix on 1000 random samples. `RotationTransformer` is BPP's class.
5. Real-checkpoint equivalence. Load the author Chain checkpoint into the KSP policy with `ksp.model.warmstart.warm_start_from_bpp`, variant B. On one real batch in eval mode, compare `global_cond` against native BPP:
   - open gates and `b_det = b_q = -1e9` → max abs diff < 1e-4;
   - the real −6 biases → relative diff < 1e-2.

Commit `docs/collaboration/results/P0_tests.md` with exact commands and outputs. STOP and report if anything fails that is not a pure engineering fix.

### Phase 1 — E0 diagnostics with the author checkpoints, no training (2–3 days; run in parallel with Phase 2)

Use the commands in `implementation/ksp/eval/README.md` ("Server commands"), in this order:
1. Smoke test (1 task, 2 inits), then the oracle prepass.
2. **Clean R0 reproduction**: 50 inits × 10 held-out tasks per suite.
   - It MUST reproduce 434/500 and 392/500 within the 95% CI before any other number is trusted.
   - Record the wall time of one 500-trial evaluation.
3. **E0.2 prompt perturbations** (20 inits × 10 tasks, paired):
   - global 0.5× and 2×;
   - piecewise in-range;
   - **out-of-range 0.25× and 4×** — report the strict rate and the `not_applicable` count for BPP;
   - pauses, short and long;
   - delete transit vs delete event (equal count).
   - PASS signal: any temporal/path perturbation drops success by ≥ 10 pt.
4. **E0.3 baseline recovery** P1–P4 (P4 Chain only).
   - Report RSR, time to recovery, and re-localization accuracy from attention.
   - Room for goal 2 if RSR ≤ 60%.
5. **Training-free pruning curves** (rate-distortion baseline for Fig. 1):
   - methods: uniform / random / gripper-event / BPP-attention top-K;
   - K ∈ {10, 20, 30, 50, 100}%;
   - both suites.
6. **E0.1 failure taxonomy** and E0.4 attention statistics, using the clean logs.
7. **E0.5 wrong-task prompt.**

Commit `docs/collaboration/results/E0_bpp_diagnostics.md` with:
- a "signals" section: E0.2 pass/fail, RSR, dominant failure category, attention index-vs-content verdict;
- the R-D table;
- CIs and wall times.

### Phase 2 — training smoke (≤ 1 day, 6 GPUs, can overlap Phase 1 if GPUs allow)

Prepare and run, Chain suite:
```
python $CODE/tools/ksp/train_ksp.py --variant B --suite chain --out /data/guanchenhao/ts_bpp/runs/ksp_smoke_B_chain \
  --bpp-root $BPP_ROOT --plan <R1 plan> --sidecar <R1 sidecar> --init-checkpoint <author chain ckpt> \
  --world-size 6 --smoke-steps 200
accelerate launch --num_processes 6 $CODE/tools/ksp/train_ksp.py --worker --out /data/guanchenhao/ts_bpp/runs/ksp_smoke_B_chain
```
(Use the same accelerate/torchrun launcher style that launched the R1 runs; see `audit/chain_formal_launch_20261001/launch.py`.)

`--smoke-steps` compresses the whole KSP schedule into the smoke run: the λ ramp, β anneal and hard-gate phase all execute. Measure and report from `ksp_train_log.rank*.jsonl` and `progress.rank*.json`:
1. Loss is finite through the hard phase.
2. `expected_keys` and `kept` stay ≈ `n_chunks` while λ = 0, then decrease monotonically once λ ramps.
   - Separately run 300 steps with constant λ = 3e-3 (`--lambda-star 3e-3`), to see how fast `expected_keys` falls from the +4 initialisation.
   - If it has not dropped ≥ 10% within 1k steps of a full run, report it; do NOT change the initialisation yourself.
3. Pre-clip gradient norms per group (pretrained / scorer / detail / ordinal table) vs an M0 smoke run.
   - Add temporary logging if needed; do not commit changes to the method.
4. B1 warp statistics on real data:
   - distribution of warped chunk counts;
   - fraction of `ksp_warp_attempts` > 1 and of −1 (identity fallback);
   - save 3 warped prompts as images to check monotone frames and preserved gripper events.
5. Pose dropout fires in ≈ 30% of prompts (`len(encoder.pose_idx) == 2`).
6. Step time and peak memory for B vs M1 vs M0. Expected B overhead: +10–20%.
7. M0 smoke for 300 steps: val loss must not rise by more than 5%. If it does, report it; the LR decision is the user's.
8. Resume: stop after epoch 1 of a short 2-epoch smoke and resume. `ksp_step` must continue rather than reset, and the schedule must stay consistent.

Commit `docs/collaboration/results/P2_smoke.md`.

### Phase 3 — Tier-1 fine-tuning matrix (≈ 5 h wall per variant for both suites at 6 GPUs)

All variants share the same data, split, warm start (author checkpoint of the suite), epochs (Chain 3, Combination 6), LR (base 1e-5 → ×6), seed 0 and shared-prompt batching (no self-pairing). The reported model is the final-epoch EMA `checkpoints/latest.ckpt`, never a test-selected checkpoint.

Order:
1. **M0** (BPP fine-tune control) and **M1** (BPP + pose dropout + time-warp).
2. **A1** — learned gate + ordinal time — on Chain with `--lambda-star` ∈ {1e-4, 3e-4, 1e-3, 3e-3}, plus 1e-2 if 3e-3 still keeps > 60%.
   - Pick λ* by the rule in v4 §f: the largest λ with clean ≥ M1 − 1 and kept ≤ 35%.
   - Use that λ* for Combination too, and report the Combination sweep at 2 values if time allows.
3. **Kill check after the first A1 run.** Stop and report if any of these hold:
   - event recall < 0.6 (±1 s; compute with `eval_analyze.py mi` / oracle events);
   - MI(keep, index) ≫ MI(keep, event);
   - prompt-sensitivity gap < 0.5 × M1;
   - clean < M1 − 3 pt.
4. **A2** (detail tokens) → **B** (Full).
5. Controls at A1's measured retention per suite: take the mean `kept / n_chunks` over the last 10% of A1's `ksp_train_log`.
   - `uniformK`, `randomK`, `gripperK` with `--fixed-keep-fraction <that value>`.
   - Ablations: `A1_absPE`, `A1_ratio`, `A1_noWarp`.
6. Seeds: M1 and B, +2 seeds each (`--seed 1`, `--seed 2`).

After each run:
- record `preparation.json`, `warm_start.json`, the final `ksp_train_log` tail and the checkpoint SHA256 in `docs/collaboration/results/T1_<variant>_<suite>.md`;
- then run the Phase 4 evaluations for that checkpoint.

### Phase 4 — evaluations of each final EMA

Use the "Final evaluations" section of `implementation/ksp/eval/README.md`:
- clean, 50 inits × 10 held-out tasks;
- out-of-range tempo/path, 20 × 10: 0.25×, 4×, long pauses, many segments;
- prompt surgery: swap transit while keeping keys, and swap keys;
- re-localization readout;
- for gated models, the learned-gate R-D points from the λ sweep, plus BPP-attention top-K applied to the A1/B checkpoint through `set_keep_override`;
- for B and M1, the stochastic- vs deterministic-gate gap if the option exists; otherwise note "not run".

Commit tables comparing every variant with CIs, paired by init and prompt.

### Phase 5 — generated data and recovery (after the user's storage decision)

The generated data is estimated at ~115 GB (EC ≈ 34 GB, B2 ≈ 82 GB) and exceeds the current 200 GB budget.
- **Do not start full generation** until the user confirms either a new allocation or a scale-down.
- The B2 PROBE (≈ 3 GB) and EC smoke may run now.

Steps (`implementation/ksp/datagen/README.md`):
1. B2 probe: go if ≥ 80% success and ≤ 120 s/demo/worker.
2. EC P1/P3 for training tasks. Five Chain tasks are ineligible — that is expected.
3. Publish canonical data (resumable).
4. Recovery runs: **M1+EC** and **B+EC**, using the SAME `--generated-publications` and `--prompt-only-prob 0.5` if B2 data is included.
5. Recovery evaluation:
   - train P1/P3;
   - test P2/P4 and the 10 held-out tasks;
   - report RSR, re-localization accuracy and wrong-subgoal rate.

### Phase 6 — Tier 2 constrained executor (stretch, only if time remains)

- Feasibility labels and an infeasible subset of about 30%, on Combination.
- Train from scratch, BPP(all) / BPP(filtered) / Ours(mask): `--feasibility-sidecar`; filtered = subset manifests.
- Evaluate with the constrained-executor wrapper.
- Review `calibration_report.json` first: commanded transport steps may exceed 0.015 m/step on natural demos. If thresholds need changing, ask the user.

### Reporting format (every phase)

`docs/collaboration/results/<phase>.md` with:
- the exact commands;
- source commit, config and checkpoint SHA256;
- tables with n, success, 95% CI and paired differences;
- wall time and GPU hours;
- deviations;
- open issues.

Small JSON summaries go under `docs/collaboration/results/<phase>/`. Then STOP and report to the user with a 5-line summary.
