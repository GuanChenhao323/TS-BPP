# Fable code-vs-spec review of the KSP v4 implementation (2026-10-11) and resolutions

Verdict: implementation faithful to v4 (Compiler/Reader, gate, soft-rank PE, detail, bias schedules, loss, B1, data
integration, evaluation); BPP equivalence and cache consistency covered by tests; no self-referential signal found.
Fable verified upstream train_policy_workspace.py:570-598: top-k/latest checkpoints are saved after
ema_model.copy_to(...), so state_dicts['model'] in a BPP checkpoint IS the EMA weight set (warm start correct).

| id | severity | finding | resolution (Opus) |
|---|---|---|---|
| S1 | high | B1 warps could exceed 50 chunks (slow segments + pauses; Chain prompts up to 477 steps) -> `_compile` raises -> training crash within minutes | FIXED: `warped_pair_prompt` retries up to 8 warps while > max_sequence_length (1000 steps), else identity; metadata `ksp_warp_attempts`, `ksp_warp_n_steps` |
| S2 | high | out-of-range eval (0.25x) needs n > 50 for gated models | FIXED: gated/heuristic encoders accept n <= 4x50 (ranks <= K, ordinal PE clamped); `eval/libero_rollout.max_prompt_chunks` returns 4x for gated KSP; BPP/M1 report strict rate + not_applicable count |
| S3 | medium | slow-down quantized to 1/m (all s in [0.5,1) became 0.5x) | FIXED: unified fractional-coverage warp (step j covers [j s,(j+1) s); overlap-weighted positions, overlap-scaled rotations composed, gripper last) for all s; tests for 0.7x/1.3x |
| S4 | medium | hard-phase straight-through gave dropped chunks zero gradient (one-way ratchet) | FIXED: hard phase uses forward log z of the hard keep and backward through logsigmoid(log alpha) for every valid chunk |
| S5 | low | M0 already excludes self-pairing (R1 batching) unlike the v4 table | ACCEPTED as protocol: self-pairing exclusion applies to all variants incl. M0; written in runbook/CORE |
| S6 | low | heuristic controls need A1's measured retention | runbook: take mean kept/n over last 10% of A1 log per suite, pass --fixed-keep-fraction |
| S7 | low | fine-tuned BPP-attention-K control not implemented | ACCEPTED: attention-K is training-free (on R0 and on A1/B checkpoints); stated in CORE/runbook |
| S8 | low | pretrained LR 2x spec (6e-5 effective vs 3e-5) | kept 1e-5 base; smoke monitors M0 val loss for 300 steps, user decides on 5e-6 if > 5% rise |
| S9 | low | smoke runs never executed the schedule | FIXED: --smoke-steps also sets ksp_train.total_train_steps = smoke_steps x epochs (log_every 10) |

Learning-dynamics notes (to measure in smoke, runbook Phase 2): time constant for log alpha to fall from +4 into the
discriminative range under lambda (try lambda 3e-3 for 300 steps); the soft-rank path initially opposes closing (shifts
later PEs) and is overcome by lambda + warp; the learned set should first approach BPP-attention top-K, surplus comes from
actor re-adaptation, counterfactual data and ordinal time (paper argument with the training-free curves); detail tokens are
open on all chunks during 10–40% before the gate closes (re-adaptation expected); rotation convention must be asserted
against BPP's RotationTransformer on the server; at 2.5x speed-up 1 Hz candidates can be up to 2.5 s from an event
(inherent to keeping 1 Hz). Smoke checklist items 1–11 are folded into SSH_RUNBOOK_KSP_v4.md Phases 0 and 2.
