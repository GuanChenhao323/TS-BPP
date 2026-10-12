# SSH 实验执行手册：KSP v5（Key-State Prompting + Key Belief）

> 给用户：把本文件**整份**交给能连 GPU 服务器的 Code 模式（SSH 代理）。它取代 `SSH_RUNBOOK_KSP_v4.md`。
> 每个阶段结束都要提交结果、停下汇报；不允许自行修改方法。
> 方法规格：`docs/collaboration/design/v5_FINAL_key_belief_prompting.md`（v5 未提到的部分沿用 v4 规格）；汇总见 `docs/collaboration/CORE.md`。

---

## PROMPT FOR THE SSH EXECUTOR (English, verbatim)

You are the experiment executor for the KSP v5 project (Key-State Prompting with a key-space progress belief).

**Repository**: https://github.com/chengu-123/TS-BPP, branch `cvpr27-dev` (never `main`). Commit results with clear
messages; large artifacts stay on the server (record path + SHA256).

**Read first, in order**: `docs/collaboration/ROLES.md`; `docs/collaboration/CORE.md`;
`docs/collaboration/design/v5_FINAL_key_belief_prompting.md` (+ `review_v5_code_fable.md` resolutions);
`docs/collaboration/design/v4_FINAL_key_state_prompting.md` (unchanged parts); this runbook;
`implementation/ksp/eval/README.md`; `implementation/ksp/datagen/README.md`; `implementation/tsbpp/KSP_INTEGRATION.md`.

**Rules**
- You run experiments and fix ENGINEERING bugs (crashes, shapes/dtypes, paths). You must NOT change the method: losses,
  gate, belief kernel/filter, schedules, data protocol, variants, hyper-parameters. If a fix would touch the method, stop
  and report. Each engineering fix = its own commit with the symptom and a test.
- Never tune on held-out test results. The only tunable inference settings (belief eps, kappa) are chosen on
  TRAINING-task rollouts (Phase 4.2). `--belief-center-offset` is set only by the rule in Phase 3.3.
- Report negative results exactly. Only native simulator success counts; a loss decrease is not evidence.
- Never kill other users' processes; GPUs 0–5 only, check `nvidia-smi`; credentials never in repo/logs/commits.

**Environment (verify every path)**
- `BPP_ROOT=/home/guanchenhao/BPP` (upstream ec29e62 + lifecycle hooks; keep them). Fresh clone of `cvpr27-dev` as
  `$CODE` (e.g. `/home/guanchenhao/TS_BPP_ksp`). Canonical data `/data/guanchenhao/ts_bpp/data/canonical`.
- R1 selection inputs (`--plan`, `--sidecar`): see `audit/bpp_r1_*_seed0_20261001/preparation.json` and
  `audit/chain311_preparation_20261001_metadata/prepared_run/preparation.json`.
- Author checkpoints: `audit/official_chain_checkpoint_20261001.json`, `audit/official_combination_checkpoint_20261001.json`;
  references Chain 434/500 = 86.8%, Combination 392/500 = 78.4%.
- `PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP_ROOT`, same conda env as the R1 runs.
- DataLoader workers must use the `fork` start method (dataset class-attribute configs). A `use_belief` model raises
  if a training batch lacks `ksp_belief` — that error means the config was lost, not a method problem.

---

### Phase 0 — tests (≤ half a day)
1. Existing pipeline regression: `cd $CODE/implementation && python -B -m unittest discover -s tests -v` (must pass as before).
2. Pure KSP tests: `python -m pytest -q ksp/tests -k "not server"` (includes `test_belief_numpy.py`).
3. Server tests: `python -m pytest -q ksp/tests/test_model_server.py ksp/tests/test_tsbpp_integration_server.py`, and
   `KSP_BPP_ROOT=$BPP_ROOT python -m pytest -q ksp/tests -k "datagen or eval"`. Critical: open gates == native BPP
   (< 1e-5); keep mask == pruned BPP; all params get gradients; float mask under bf16; **v5**: w=0 == native also on the
   inference filter path; w=0 output independent of the belief; kernel values; per-layer `_decode` == native decoder;
   masked columns never reopened; kernel injection in the training family; arclength/changepoint keep exactly k.
4. Rotation convention: `ksp.data.timewarp.rot6d_to_matrix(RotationTransformer('axis_angle','rotation_6d').forward(aa))`
   == axis-angle matrix on 1000 random samples.
5. Real-checkpoint equivalence: author Chain checkpoint -> KSP policy, variant **K1**, via
   `ksp.model.warmstart.warm_start_from_bpp`; one real batch, eval mode: open gates, `belief_w = 0` -> max |Δ global_cond|
   < 1e-4 vs native BPP, both with the prompt in the batch and with `policy.prompt(...)` + cached prediction (filter path).
6. Prompt padding check: print the raw actions of the last (partial) chunk of 3 real prompts; padded steps must be zeros
   (the label-free alignment assumes zero padding adds no arc length and no gripper sign).

Commit `docs/collaboration/results/P0_tests.md`. STOP on anything that is not a pure engineering fix.

### Phase 1 — W1 diagnostics on the author checkpoints, no training (2–3 days, parallel with Phase 2)
Commands: `implementation/ksp/eval/README.md` ("Server commands", "v5").
1. Smoke (1 task, 2 inits) + oracle prepass.
2. **Clean R0 reproduction**, 50 inits × 10 held-out tasks per suite; must reproduce 434/500 and 392/500 within the
   95% CI before any other number is trusted. Record the wall time of one 500-trial evaluation.
3. **Pruning curves (Fig. 3 baseline)**: uniform / random / gripper_event / **arclength** / **changepoint** /
   bpp_attention top-K, K ∈ {10, 20, 30, 50, 100}%, both suites, 20 inits × 10 tasks, paired.
4. **Tempo / path (fair baseline)**: global 0.5×, 2×; piecewise in-range; out-of-range **0.25×, 4×**; long pauses.
   For BPP use `--overlength resample` (uniform chunk resampling to 50) and ALSO report the strict rate +
   `not_applicable` count. Delete-transit vs delete-event (equal count).
5. **Recovery + re-localization (belief GO gate 1)**: P1–P4 (P4 Chain only) with `--log-attention`; report RSR, time to
   recovery, PACE taxonomy (`eval_analyze.py pace`), and readout re-localization accuracy (`eval_analyze.py relocalize`,
   sources readout + offline_filter) on clean rollouts and after P1/P3 injection.
   **GO for belief training if clean readout re-localization ≥ 60%** and the post-injection drop is measurable.
6. Aliasing subset: Chain tasks containing "stove" (and any task the oracle shows revisiting a state): clean success,
   wrong-stage rate.
7. E0.1 failure taxonomy, E0.4 attention statistics, E0.5 wrong-task prompt.

Commit `docs/collaboration/results/E0_bpp_diagnostics.md` with a "signals" section (tempo pass/fail, RSR, dominant failure
category, wrong-stage share, readout re-localization %, belief GO 1 yes/no), the R-D table, CIs, wall times.

### Phase 2 — training smoke (≤ 1 day, 6 GPUs)
Prepare + run **K1** on Chain with `--smoke-steps 200` (the whole schedule incl. λ ramp, σ anneal, β anneal, hard phase
executes), plus **A1** and **M0** smokes (300 steps):
```
python $CODE/tools/ksp/train_ksp.py --variant K1 --suite chain --out /data/guanchenhao/ts_bpp/runs/ksp_smoke_K1_chain \
  --bpp-root $BPP_ROOT --plan <R1 plan> --sidecar <R1 sidecar> --init-checkpoint <author chain ckpt> \
  --world-size 6 --smoke-steps 200
accelerate launch --num_processes 6 $CODE/tools/ksp/train_ksp.py --worker --out /data/guanchenhao/ts_bpp/runs/ksp_smoke_K1_chain
```
(Launcher style as the R1 runs: `audit/chain_formal_launch_20261001/launch.py`.) Report from `ksp_train_log.rank*.jsonl`
and `progress.rank*.json`:
1. Finite loss through the hard phase.
2. `expected_keys` / `kept` ≈ `n_chunks` while λ = 0, then monotone decrease. Separate 300-step run with constant
   `--lambda-star 3e-3`: speed of the fall from the +4 init (report if < 10% drop in 1k steps of a full run; do not change it).
3. Pre-clip gradient norms per group (pretrained / scorer / ordinal table / belief_w) vs M0 (temporary logging only).
4. Warp statistics: warped chunk counts; `ksp_warp_attempts` > 1 and −1 fractions; 3 warped prompts saved as images.
5. Pose dropout ≈ 30% of prompts.
6. **Belief data**: `belief_modes` ≈ (0.40, 0.30, 0.15, 0.15); `belief_rules` histogram (segment/global/history) —
   report the share of 'global' (anchor-count mismatch) per suite; for a K1_hist smoke, 'history' must be 0.
7. **belief_w** values over steps (in a full run they must leave 0 within the first 1k steps — report).
8. **loss_act_flat_belief − loss_act** over steps (positive = the belief is used).
9. **belief_diag** offset histogram (q0 argmax rank − r[c*]) for A1 and K1.
10. Step time and peak memory K1 vs A1 vs M1 vs M0 (expected K1 overhead ≤ +10% in training; inference: 2 decoder passes).
11. M0 300 steps: val loss must not rise > 5% (else report; the LR decision is the user's).
12. Resume: stop after epoch 1 of a 2-epoch smoke, resume; `ksp_step` continues, schedules consistent.
13. Two-task rollout trace with the smoke K1 checkpoint (`--belief-mode filter`): belief argmax per call is monotone on
    clean runs; after a P3 injection it moves back within ≤ 3 control cycles (report even if the smoke model is weak);
    `belief_K == len(kept_indices)`, no `mapping_error`.

Commit `docs/collaboration/results/P2_smoke.md`.

### Phase 3 — Tier-1 fine-tuning matrix (≈ 5 h wall per variant for both suites at 6 GPUs)
Shared by all variants: data, split, warm start (author ckpt of the suite), epochs (Chain 3, Combination 6), LR (base
1e-5 → ×6), seed 0, shared-prompt batching without self-pairing, belief data stream (all variants receive it; only belief
models use it). Reported model = final-epoch EMA `checkpoints/latest.ckpt`, never test-selected.

1. **M0**, **M1** (both suites).
2. **A1** λ sweep on Chain: `--lambda-star` ∈ {1e-4, 3e-4, 1e-3, 3e-3} (+1e-2 if 3e-3 keeps > 60%). λ* = the largest λ
   with clean ≥ M1 − 1 and kept ≤ 35%; use λ* on Combination (2-value sweep if time).
3. **A1 kill check + belief GO gate 2** (STOP and report if any kill signal holds):
   - Kill: event recall < 0.6 (±1 s); MI(keep, index) ≫ MI(keep, event); prompt-sensitivity gap < 0.5 × M1;
     clean < M1 − 3; learned gate not ≥ best matched-K heuristic + 3 (after step 6 controls).
   - Offset diagnostic: from A1's `belief_diag` over the last 30% of training: if the offset histogram is unimodal with
     |median| ≤ 1.5 keys, use `--belief-center-offset <median>` (0 if |median| < 0.5) for K1/K1_hist/M1_belief; if it is
     bimodal or |median| ≥ 2 → STOP (belief kill signal).
   - Offline filter on A1 eval logs (`eval_analyze.py relocalize --sources readout offline_filter`): GO for K1 if
     post-injection (P1/P3) re-localization of the filter ≥ readout + 10 pt.
4. **Data scope (user decision 2026-10-11): ONLY the BPP-provided LIBERO-Gen data in this stage.** Do NOT generate or
   train on any EC / detour / feasibility data. Online prompt time-warp (B1) and the synthetic training beliefs are
   augmentations of the BPP data and stay on. Perturbations P1–P4 are used for EVALUATION only.
5. **Belief runs** (both suites, BPP data only, no `--generated-publications`): **K1**, **K1_hist**, **M1_belief**
   (chunk-space belief). Without EC data the "state overrides history" behaviour is learned only from the stale/ahead
   belief corruption — report this explicitly. Belief GO gate 3 (K1): on the evaluation-only injections, RSR ≥ A1 + 10
   or re-localization ≥ +20, and clean not below A1 − 1.
6. **Controls at A1's measured retention** (mean `kept / n_chunks` over the last 10% of A1's log, per suite,
   `--fixed-keep-fraction <value>`): `uniformK`, `randomK`, `gripperK`, `arclengthK`, `changepointK`. Ablations: `A1_absPE`,
   `A1_ratio`.
7. **Seeds**: M1, A1, K1 +2 seeds each (`--seed 1`, `--seed 2`).

After each run: `preparation.json`, `warm_start.json`, the final `ksp_train_log` tail (incl. belief_w, belief_diag,
loss_act_flat_belief) and the checkpoint SHA256 in `docs/collaboration/results/T1_<variant>_<suite>.md`; then Phase 4.

### Phase 4 — evaluations of each final EMA
1. Clean 50 inits × 10 held-out tasks; tempo/path 20 × 10 (0.25×, 4×, long pauses, many segments; BPP/M1 with
   `--overlength resample` + strict); prompt surgery (swap transit keeping keys; swap keys); R-D points (λ sweep +
   BPP-attention top-K through `set_keep_override` on A1/K1).
2. **Belief settings (training tasks only)**: on K1, grid eps ∈ {0, 0.05, 0.2} × kappa ∈ {0.5, 1, 2} with
   `--split train`, 10 inits × training tasks, clean + P1/P3; choose the best (eps, kappa) by success, then FREEZE it for
   all held-out evaluations. Report the grid.
3. **Crossover (Fig. 1)**, ≥ 500 paired episodes per suite per cell, conditions {clean, P1, P2, P3, P4 (Chain), aliasing
   subset}; columns: BPP R0, M1, A1, K1 `--belief-mode off` (state-only), K1_hist `--belief-param eps=0`
   (history-trusting), K1 (frozen eps, kappa), and K1 `--belief-mode history` (kappa = 0). Use
   `eval_analyze.py crossover` (Wilson CIs, wrong-stage rate, re-localization accuracy, time-to-relocalize, paired
   bootstrap vs the K1 column). M1_belief on the tempo sweep (key-space vs chunk-space belief, Fig. 2).
4. Seeds: report mean ± sd over the 3 seeds for M1, A1, K1 on clean and the crossover rows.

Commit tables with CIs, paired by init and prompt.

### Reporting format (every phase)
`docs/collaboration/results/<phase>.md`: exact commands; source commit, config and checkpoint SHA256; tables with n,
success, 95% CI and paired differences; wall time and GPU hours; deviations; open issues. Small JSON summaries under
`docs/collaboration/results/<phase>/`. Then STOP and report to the user with a 5-line summary.
