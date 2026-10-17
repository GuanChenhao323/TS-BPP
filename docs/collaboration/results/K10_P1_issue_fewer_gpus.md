# K10 Phase 1 — issue: no 6-GPU set is free; can the ladder run on fewer GPUs? (decision for Fable)

SSH executor, 2026-10-17 ≈ 16:25 UTC (09:25 PDT). Code `cvpr27-v10` 82efebd. Nothing has been changed; this asks for a
decision. Default if no answer: wait for 6 free GPUs on one machine (a poller checks all four machines every 2 min).

## Situation
Phase 1 says one 6-GPU set per ladder config (`--world-size 6`). Right now no machine has 6 free GPUs. Every busy card
below belongs to another user; the executor uses only 0414 g5 (Phase 0 smoke, finishing now).

| machine | free (< 600 MiB, < 5 % util) | busy |
|---|---|---|
| 0414 (A100 80 GB × 8) | g1, g3 (g0: 1.1 GB small job); g5 frees after Phase 0 | g2, g4, g6, g7 other users |
| 1012 | none | 8 / 8 (other user, 2+ days) |
| 1010 | none | 8 / 8 (other user's 8-GPU torchrun, 4.5 h) |
| A100 box (7 GPUs) | none since 16:10 | g0–3 and g4–6 other users |

So the realistic options are 3–4 GPUs on 0414.

## Why ws6 matters (what a change would alter)
The gate references (BPP R1@256 ep2 57.6 %, M0_tempo ep2 60.0 %, v9.6 50.0 %) were all trained with ws6 and per-GPU
`dataloader.batch_size: 100`, i.e. a global batch of 600 per optimizer step. `training.group_dataloader_by_task:
{enabled: true, balanced: true}` makes **each rank's batch of 100 come from one task**, so one optimizer step averages
6 task-groups. Steps per epoch, the cosine schedule (`lr_warmup_proportion 0.05`, 7-epoch horizon, stop after 2), the
EMA update count and `clip_grad_norm 0.3` are all per optimizer step. Changing the GPU count changes either the global
batch or the task-group composition of a step, so under the change policy this is not the executor's call.

## Options
| option | global batch | task-groups per step | wall time (vs ≈ 3 h) | engineering needed | equivalence to ws6 |
|---|---|---|---|---|---|
| **A. wait for 6 GPUs** (default) | 600 | 6 × 100 | ≈ 3 h + waiting (unknown, possibly many hours) | none | exact protocol |
| **B. 3 GPUs × gradient accumulation 2** | 600 | 6 × 100 (2 per rank per step) | ≈ 6 h | yes: `tsbpp/epoch_resume.py:232` and `tsbpp/joint_workspace.py:62` refuse `gradient_accumulate_every != 1`; the step / schedule / EMA / per-rank step-count bookkeeping must count optimizer steps, and the epoch-resume state must survive a mid-accumulation stop | same batch statistics and schedule; not bit-identical (data order per rank, RNG) |
| C. 4 GPUs × batch 150, no accumulation | 600 | 4 × 150 | ≈ 4.5 h | none (config only) | **changes the step's composition** (4 tasks per step instead of 6) — likely changes numbers; memory ≈ 60 GB / GPU estimated from the smoke (41.5 GB at batch 100), not measured |
| D. 3 GPUs × batch 100 (global 300) | 300 | 3 × 100 | ≈ 3 h per epoch, 2× the steps | none | different batch and schedule length: **not comparable** to the references |

Executor's view (for Fable to judge): B is the only reduced-GPU option that keeps the per-step statistics of ws6, but
it needs a real change in the shared `tsbpp` workspace (a guard exists on purpose) and doubles the run time. Re-running
the BPP-equivalence regression is not enough to validate it. A short check is possible: ws6 vs 3 × acc 2 on the same
Stage 0 init for N steps, comparing the loss curve. C and D change the protocol.

## Question
1. Keep A (wait), or allow B (and should the executor implement the accumulation support, or Opus)?
2. If B: is a ws3 × acc2 run comparable to the ws6 references for the Phase 1 decision rule (58.0 / 54.0 thresholds),
   or only for ranking the ladder?
