# K7 P1 — smoke (KSP v7.2, Combination, S2 and S1)

Executor run, 2026-10-12 12:30–14:20 UTC. Source `cvpr27-dev` @ `5427e51` for the smoke runs (frozen in
`run_sources/`), `b5bb2b3` for the resume test. Seed 0, low-data R1 selection (164 tasks × 20+5 demos).
**Status: STOP.** The plumbing works: training, checkpointing, resume and eval are fixed and pass. The training signals
show behaviour that needs a method-side diagnosis before any full run (§4).

## 0. Deviations (user decisions)
* **1 GPU per smoke (world size 1), not 6.** The user asked for GPU3; GPUs were shared with other users. The per-rank
  batch (100) and per-rank step count match the 6-GPU setting, but the effective batch is 1/6 and the BPP LR is not
  world-scaled the same way. This smoke validates plumbing and signals, not the training result.
* S2 ran on GPU3 (alone after 12:51; before that it shared the GPU with a chord job). S1 ran on GPU4 alongside another
  user's 31 GB job (76.9 / 80 GB in use, no OOM).

## 1. Commands
```
# prepare (CPU), V in {S2, S1}
python tools/ksp7/train_ksp7.py --variant $V --suite combination --out $RUNS/k7_smoke1g_${V}_comb --bpp-root $BPP_ROOT \
  --plan $AUD/libero_formal_data_plan_200gb_20260930.json --sidecar $AUD/source_protocol_snapshot_20261001_v1/manifest.json \
  --world-size 1 --smoke-steps 200
# run (R1 launcher style), from $BPP_ROOT
CUDA_VISIBLE_DEVICES=<gpu> LIBERO_CONFIG_PATH=$RUN/libero_config python -m torch.distributed.run --standalone --nnodes=1 \
  --nproc_per_node=1 $CODE/tools/ksp7/train_ksp7.py --worker --out $RUN
# eval smoke (with and without --key-swap)
python tools/ksp/eval_run.py --policy-kind ksp7 --checkpoint $RUN/checkpoints/latest.ckpt --bpp-root $BPP_ROOT \
  --manifest <first Combination test manifest> --wrong-task-pool <all 10> --n-inits 2 --max-steps 60 [--key-swap] --gpu <g> [--allow-busy-gpu]
```
Server helpers: `/data/guanchenhao/ts_bpp/k7/{env.sh,k7_run.sh,resume_test.sh,eval_smoke.sh,k7_logsum.py,k7_evalcheck.py}`.

| run | config sha256 (16) | final EMA `latest.ckpt` sha256 | wall | steps |
|---|---|---|---|---|
| S2 (stage 2, RGR) | `62d74ad17872d470` | `34b70df86814ff6f7b47e948a39684f769c159c4787ba39c375c38a115e21f9b` | 46 min | 2600 (13 × 200) |
| S1 (stage 1, generic reader) | `aaf423885f3d9529` | `c1787a5ba2cf39f42810fcdafc48a62960b418d3372bdff666eb8ff076ef4bf4` | 73 min (shared GPU) | 2600 |

## 2. Engineering fixes found by the smoke (one commit each, with a test)
1. `5427e51` **launcher**: the first epoch end crashed (`UnboundLocalError: checkpoint_every`, BPP workspace). Validation
   and rollouts are off, but the official top-k monitor `unseen_test_mean_score` was kept. The launcher now monitors
   `train_loss`: BPP uses checkpoint_every = 1 and builds no top-k manager, so only `latest.ckpt` is written.
   Test `ksp7/tests/test_train_ksp7_config.py`.
2. `a1ece31` **resume, part 1**: `--resume-state` failed in `accelerator.load_state` (`weights_only` rejects omegaconf
   `ListConfig`). The optimizer betas came from `cfg.optimizer`. `KSP7Policy.get_optimizer` now passes float tuples
   (same values). Test `test_optimizer_state_loads_weights_only_with_listconfig_betas`.
3. `b5bb2b3` **resume, part 2**: after the state was restored, the first step failed with a device mismatch. BPP's normalizer
   rebuilds its parameters from the CPU-loaded state (`DictOfTensorMixin._load_from_state_dict`). `tsbpp/epoch_resume`
   now calls `self.model.to(device)` after `load_state`. Test `test_normalizer_cpu_state_load_and_model_to_device`;
   `tests/test_epoch_resume.py` 12/12. The R1 states have the same two issues; R1 was never resumed.

## 3. Runbook P1 checks
| check | S2 | S1 |
|---|---|---|
| 1. finite loss through the hard phase | yes (0 non-finite rows; loss 0.906 → 0.075) | yes (0.901 → 0.078) |
| 1. step time vs BPP R1 (target ≤ 1.2×) | **0.682 s/step** (median within epochs, GPU3 alone) vs R1 **0.626 s/step** (6-GPU R1 log, training only) → **1.09×** | not measured cleanly (shared GPU) |
| 1. peak GPU memory (allocated) | 47.7 GB (R1: 42.2 GB alloc / 43.2 GB reserved) | 46.5 GB |
| 3. resume (2-epoch S2, 30 steps/epoch, killed after the epoch-1 state, `--resume-state`) | **pass** after fixes 2 + 3: complete, 60 steps, the train log continues at step 31 (part 1 logged 1…51; part 2 resumes 31, 41, 51) | — |
| 4. eval smoke: one trace row per call | 5 calls → 5 rows | 5 → 5 |
| 4. belief + done sums to 1 | 1.0000–1.0002 | 0.9998–1.0002 |
| 4. no mapping_error; K = len(kept_indices) | yes; K = 2 | yes; K = 7 |
| 4. `--key-swap` reproduces success / first action | same success (0/2 both); first action identical (max diff 0) | same success; first action max diff 5e-4 (1 of 2 trials) |
| eval prompt time domain | `r1_post_action` (run.json) | same |
(Success is 0/2 for both: 60-step horizon on a smoke model; not meaningful.)

## 4. Training signals (runbook P1.2) — **diagnosis needed (no method change made)**
Decile means from `ksp7_train_log.rank0.jsonl` (full tables in `K7_P1/logsum_{S2,S1}.json`). Camera order is sorted:
index 0 = `agentview_rgb`, index 1 = `eye_in_hand_rgb` (wrist).

| decile (progress) | S2 kept/n | S2 exp. keys | S2 H_q / H_p | S2 agree | S2 l_diff / l_swap | S2 ego_frac [agent, wrist] | S1 kept/n | S1 agree | S1 l_diff / l_swap |
|---|---|---|---|---|---|---|---|---|---|
| 0 (λ=0) | 1.00 | 9.4 | 2.26 / 0.95 | 0.00 | 0.906 / – | [0.163, 0.007] | 1.00 | 0.00 | 0.901 / – |
| 2 | 1.00 | 11.1 | 2.40 / 1.70 | 0.21 | 0.322 / 0.322 | [0.174, 0.002] | 1.00 | 0.04 | 0.314 / 0.314 |
| 4 | 1.00 | 8.9 | 2.14 / 1.58 | 0.40 | 0.159 / 0.153 | [0.164, 0.002] | 1.00 | 0.57 | 0.159 / 0.158 |
| 5 | 0.80 | 8.3 | 1.17 / 0.68 | 0.86 | 0.128 / 0.129 | [0.171, 0.012] | 1.00 | 0.96 | 0.124 / 0.122 |
| 6 | 0.47 | 7.8 | 0.21 / 0.11 | 1.00 | 0.102 / 0.105 | [0.172, 0.030] | 1.00 | 1.00 | 0.103 / 0.103 |
| 9 (last 10 %) | **0.19** | 6.1 | **0.07 / 0.05** | **1.00** | **0.072 / 0.072** | **[0.141, 0.024]** | **1.00** | **1.00** | **0.075 / 0.077** |

Other S2 signals: kl 2.6 → 0.01; conf [agent, wrist] ≈ [0.36, 0.29]; m_mean flat at **0.480** all run; w_entropy 2.2 → 0.06;
**transition after 0.7T = [1.0, 0.0, 0.001]** (both S1 and S2): stay = 1, i.e. the expected key rank never increases between
queries of the same episode.

Observed against the runbook expectations:
1. **`l_swap` ≈ `l_diff` throughout** (S2 last decile 0.0715 vs 0.0722; S1 0.077 vs 0.075). The runbook expects the swap
   loss to exceed the true loss; the action loss does not depend on which same-task prompt is read. Consistent at eval:
   key-swap to a *different task's* prompt changes the first action chunk by rel-L2 **0.06 (S2)** and **0.005 (S1)**.
2. **`agree` → 1.0 with H_q, H_p → 0.05–0.12 and transition stay = 1.** Prior and posterior agree on a near-deterministic
   state that does not advance within an episode. In eval this state is **DONE**:
   * S2: the prior argmax is DONE at every call from t = 0; the belief moves to DONE by t = 12 (done mass 0.31 → 0.995 → 1.0).
   * S1: the prior argmax is DONE at every call; the belief stays on key 0 (done mass 0); prior and belief disagree at eval.
3. **ego_fraction: wrist ≪ agentview** (S2 last decile 0.024 vs 0.141). The runbook expects the wrist to be clearly
   larger.
4. **S1 kept/n stays 1.00** after λ ramps (3e-4 from decile 5); S2 drops to 0.19 (K = 2 of n = 7–8 at eval).
5. m_mean constant 0.48 (match readout untrained; spec says interpretable only).

Caveat: these are 2600-step smokes at world size 1 (the full Combination run is ≈ 19k steps at world size 6). Points 1–2 are
still the opposite of what P1.2 asks to see, so I am not starting P2 full runs without a decision.

## 5. Other status
* **BPP R1 baseline evaluation started early** (independent of KSP7, needed for P2.4): Combination R1 `latest.ckpt`
  (`768fd270…`, the same checkpoint as the 60.6 % formal eval) via `eval_run.py --policy-kind bpp`, 50 inits × 10 tasks,
  `--prompt-time-protocol r0_native` (GPU7) and `r1_post_action` (GPU3); outputs `runs/k7_r1_comb_clean50_<tp>`.
  Results will go into the P2 report.
* Combination prompt oracle (`tools/ksp/eval_oracle_prompts.py`) needs `--asset-marker /chiliocosm/assets/` (the demos'
  MuJoCo XML points to the original author's asset paths; same practice as `tools/qualify_existing_native_sources.py`).
  It is running on CPU.
* GPUs: the user now allows 0, 3, 4, 7 (not 1, 2, 5, 6). **A world-size-6 full run needs 6 GPUs**: please decide on the
  GPU count / world size for P2.
* Disk: `/data` 524 GB free. Smoke training states deleted; each smoke keeps only `latest.ckpt` (2.1 GB, deleted after P1
  review). Temporary dirs and scripts cleaned.
* GPU time ≈ 2.3 GPU-h (smokes 2.0, resume 0.2, eval 0.1).

## 6. Questions for Fable / Opus / user
1. Points 4.1–4.2: is the collapse to DONE (prior at t = 0) and the absent swap sensitivity expected at smoke scale, or a
   method issue to fix before the full run? Signals to inspect are in `K7_P1/logsum_*.json` and `evalsmoke_*.jsonl`. The
   smoke checkpoints are kept on the server for further probes.
2. ego_fraction wrist < agentview: is index 1 = wrist the intended reading, and is this a problem?
3. P2 GPU plan (world size 6 vs available GPUs).
