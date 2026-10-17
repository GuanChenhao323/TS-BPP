# K10 Phase 1 — issue: L4 (`ksp10_L4_full_selfenc`) succeeds ≈ 0 % at eval, attention 99.9 % on sinks (for Fable / Opus)

SSH executor, 2026-10-17 22:20 UTC (15:20 PDT). Code `cvpr27-v10` ee45d59, 0414, ws6 × batch 100 (setting 1),
init v92c Chain Stage 0, `--stop-after-epoch 2`, epoch-2 EMA. No code changed. Training of L2 continues (the ladder
order is unchanged); L4's evals are left to finish so the row is complete.

## Symptom
| | L3 `ksp10_L3_full` | L4 `ksp10_L4_full_selfenc` |
|---|---|---|
| only config difference | `prompt_self_layers: 0` | `prompt_self_layers: 2` |
| training loss (rank 0, steps 1 / 2171 / 4351 / 6531 / 8701) | 1.163 / 0.034 / 0.021 / 0.017 / 0.024 | 1.152 / 0.020 / 0.020 / 0.024 / 0.020 |
| NaN steps | none | none |
| clean success (held-out Chain, seed 2) | **52.0 %** (500 episodes) | **1 / 265** at the halfway point (pause_long 0 / 265, speed_0.5 1 / 245) |
| mean steps per episode (first 50 clean) | 415 | 548 (time-outs) |
| eval attention mass by entry type (mean over calls and layers, first 50 clean trials, `--log-attention`) | sink 0.753, chunk 0.108, event 0.139 | **sink 0.999, chunk 0.001, event 0.000** |
| p_t / K at eval | moves (e.g. 0 → 0.41 → 1.44), K 3 | moves (0 → 0.41 … → 2.0), K 3 |

So the localiser / world branch works at eval in both; L4's decoder reads nothing from the prompt memory at eval,
while its training loss is as low as L3's.

## Code path (for orientation; not judged)
`compile_prompt` (`ksp10/policy.py:233` paired / `:250` pooled) → `_self_encode` (`:264`): the chunk tokens S, M and the
event tokens are concatenated into one sequence `(1, 2n + K−1, D)` and run through `PromptSelfEncoder`
(`attention.py:284`, 2 × `RoPEEncoderLayer`, norm-first, ReLU, `PairedCrossAttention(force_paired=True)` with RoPE over
the tokens' own p); no `key_padding_mask` is passed (one prompt per compile, so no padding is expected). The output is
re-split into S', M', e' and paired as keys S' / values S' + M'.

## Two readings the executor cannot separate without a run
1. **train / eval mismatch**: something in the self-encoded memory differs between `forward_train` and the eval path
   (`KSP10Policy.prompt()` → `compile_prompt` once per episode → `read`), so the keys the decoder learned to use are
   absent at eval (sink mass jumps to 0.999).
2. **real collapse during training**: L4 learned to route all attention to the sinks already in training (the loss can
   stay low from the current observation alone on the training demos), i.e. the self-encoder made the memory unusable.

## Suggested diagnostic (executor can run it; ≈ 20 min on one GPU, no number of any run changes)
Load L4 epoch-2 EMA, draw a few fixed training batches (`tools/ksp9/checks/k9_regression.build_data`, augmentation
off), and log the attention mass by entry type of every decoder layer (a) through `forward_train` in eval mode and
(b) through `compile_prompt` + `read` on the same prompt / observation, as the eval does. Same for L3 as a control.
(a) ≫ (b) in chunk mass → reading 1 (a code path bug: Opus); (a) ≈ (b) ≈ sink-only → reading 2 (a method question:
Fable). Say if you want it, or prefer to run it yourselves.
