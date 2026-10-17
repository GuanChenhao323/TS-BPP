# K10 Phase 0 — tests, BPP regression, L3 smoke, config, eval plumbing: PASS

SSH executor, 2026-10-17 15:04–16:25 UTC (08:04–09:25 PDT), 0414 g4 / g5 (1 GPU each). Code `cvpr27-v10` 82efebd
(+ the docs commits since). Worktree `/home/guanchenhao/BPP_cvpr_k10`, clean apart from an untracked
`implementation/ksp10_train_log.rank0.jsonl` written by a server test.

## Result
| step | result |
|---|---|
| 1a `pytest ksp10/tests` (server, torch) | **53 passed** (7d049c1: 46 passed / 3 failed → 455a53f: 52 → 82efebd: 53) |
| 1b `pytest ksp9/tests` + shared eval tests | **153 passed** (with `--basetemp` on local disk; on the NAS tmp_path, 2 tests fail in pytest's own cleanup with `OSError: [Errno 39] Directory not empty` — environment) |
| 2 `k10_regression.py` vs BPP R1 Chain (3 batches × fp32 / bf16) | **passed: true** — max cond_rel_maxabs **0.0**, max loss_rel_diff **1.15e-7** (tol 1e-6 / 2e-2); strict load missing 0 / unexpected 0 |
| 3 `ksp10_L3_full` 5-step smoke (1 GPU, init v92c Chain Stage 0) | **ran to the end** (7 smoke epochs × 5 steps, 35 steps), loss finite 1.15 → 0.94; EMA / latest / training-state saved |
| 4 resolved-config checklist | matches the L3 definition (below) |
| 5 eval plumbing (1 task, 2 inits) | **rc 0**; trace keys present, one trace row per policy call |

## 3. L3 smoke details
`warm_start.json`: checkpoint `k9_s0v92c_chain/checkpoints/latest.ckpt` (sha256 b6d4e4e4…), `source_stage 0`,
`source_world_proj fixed`, **new_ksp10_keys 31**, `dropped_task_pe` = `obs_encoder.ksp9_pe.proj.{weight,bias}`,
**reshaped_reinitialised = 12 tensors, all `model.{down,mid,up}_modules.*.cond_encoder.1.weight`** (U-Net cond only),
unexpected 0, missing 43 = 31 new + 12 reshaped; world ViT = checkpoint content ViT (agentview_rgb) copied at load.

Train log (`ksp10_train_log.rank0.jsonl`, log_every 10):

| step | loss | M | n_events | n_dup_max | K | query_static_frac | p_t_mean | rho_t_mean |
|---|---|---|---|---|---|---|---|---|
| 11 | 0.994 | 23 | 2 | 1 | 3 | 0.18 | 1.00 | 0.25 |
| 21 | 0.965 | 20 | 2 | 1 | 3 | 0.36 | 0.86 | 0.34 |
| 31 | 0.942 | 20 | 2 | 1 | 3 | 0.36 | 1.09 | 0.37 |

M = 4 + n + K − 1 with K = 3 → n = 17 / 14 chunk entries; n_events = K − 1 = 2. n_dup_max = 1 (no static runs collapsed in
these batches; augmentation is p 0.5). Profile per step (batch 100, 1 GPU): t_fwd 0.44–0.53 s, t_bwd 0.26–0.39 s. The
smoke's `step_seconds` ≈ 49 s is dominated by the data loader cold start (t_data ≈ 241 s per log window, 8 workers,
epochs rebuilt every 5 steps) — not a step-time measurement; the ladder runs report the real one.

## 4. Resolved `obs_encoder.ksp10` (L3)
`mem_split paired, events on, u_pe on, dup_norm on, rope task, prompt_pe none, query_world_token on,
query_coord_token on, prompt_self_layers 0, bias off, pt_jitter 0.0, dup_pos_tol_m 0.001, prompt_proprio absolute,
world_proj fixed, world_vit frozen_copy, patch_space full, localizer_proj_dim 16, hsmm_trainable_stage1 off,
extractor plateau, localizer geometric, localizer_phase static_only, localizer_metric task_weighted, world_augment off,
distance continuous, world_image invisible` (full JSON: `audit/k10_p0/resolved_ksp10_L3.json`).

## 5. Eval plumbing
`eval_run.py --policy-kind ksp10`, `open_the_middle_drawer…_and_then_put_the_cream_cheese_on_the_stove`, 2 inits, seed 2,
`--log-attention`, canonical_256, mask flip vertical, world key `agentview_world_256`, exec horizon 12. Success 0 / 2
(a 35-step model; expected). Trial JSON has `ksp10_K` (3) and `ksp10_summary` (calls 46, static_frac 0.70, p_t path,
attention mass mean sink 0.173 / chunk 0.741 / event 0.086, per layer × 6); the npz has `ksp10_t / ksp10_p_t /
ksp10_static / ksp10_K` (46,) and `ksp10_attn_type` (46, 6, 3). 46 calls × 12 = 552 ≈ 550 env steps → **one row per
policy call**.

## Fixes
| commit | file | one line |
|---|---|---|
| 455a53f (Opus) | `ksp10/attention.py`, `ksp10/policy.py` | RoPE bypass for BPP's shape-only `output_shape` dummy pass (issue `K10_P0_issue_output_shape.md`) |
| 82efebd (Opus) | `ksp10/warmstart.py`, `ksp10/workspace.py` | warm start shape-compares only tensors (`_extra_training_split_info` dict) (issue `K10_P0_issue_warm_start.md`) |
| 891323a (executor) | `tools/ksp10/checks/k10_regression.py` | normalise with the on-device `native.normalizer` (the CPU normalizer moved prompt images to CPU → conv2d device mismatch) |

Operational, no code change: a failed smoke's frozen source snapshot `run_sources/k10_smoke_L3` blocked the re-prepare
(`FileExistsError`) → renamed `.fail1`; the executor's launcher logged `rc=$?` after a command substitution (always 0) →
fixed in the launcher.

## Needs Fable's review
None — no `# EXEC-FIX` lines.

## Next: Phase 1
Blocked on GPUs: no machine has 6 free GPUs (see `K10_P1_issue_fewer_gpus.md`, decision requested). A poller checks
0414 / 1012 / 1010 / A100 every 2 min; `ksp10_L3_full` launches on the first free 6-GPU set, then L4, L2, L1.
