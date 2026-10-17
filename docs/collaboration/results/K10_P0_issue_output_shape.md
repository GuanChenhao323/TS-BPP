# K10 Phase 0 — issue: every `rope: task` config fails at policy construction (for Opus; executor did not patch)

SSH executor, 2026-10-17 ≈ 15:00 UTC (08:00 PDT), 0414 g4. Worktree `/home/guanchenhao/BPP_cvpr_k10` at `cvpr27-v10` 7d049c1
(clean; an executor patch was reverted — method-code fixes are written by the scheme AI).

## Test results (first server run of the torch code)
* `pytest ksp10/tests`: **46 passed, 3 failed** — all three in `test_ksp10_server.py`:
  - `test_full_config_output_shape_memory_layout_and_trace`
  - `test_full_config_gradients_frozen_world_branch_and_l_diff_only`
  - `test_optimizer_groups_cover_every_parameter_once`
* `pytest ksp9/tests ksp/tests/test_eval_ksp7.py ksp/tests/test_eval_pipeline.py ksp/tests/test_eval_libero_state.py`:
  **153 passed**.

## Symptom
`ValueError: RoPE needs p_q and p_keys` (`implementation/ksp10/attention.py:119`, `PairedCrossAttention._paired`) while
building the policy.

## Call chain
`KSP10Policy.__init__` → BPP `DiffusionUnetPolicy.__init__` (diffusion_unet_policy.py:45) → `KSP10ObsEncoder.output_shape`
(ksp10/policy.py:466) → `KSP9ObsEncoder.output_shape` (ksp9/policy.py:1037; sets `degenerate = True`) → BPP
`PairPromptObsEncoder.output_shape` dummy pass (prompt_obs_encoder.py:929) → `KSP10ObsEncoder.forward` degenerate branch
(ksp10/policy.py:409) → BPP native forward (prompt_obs_encoder.py:797) calls the decoder with `memory=` and no task
coordinates → `KSP10Decoder.forward` (attention.py:244) → `KSP10DecoderLayer.forward` (attention.py:195) →
`PairedCrossAttention.forward` (attention.py:97) → `_paired` raises because `self.rope` is set.

Consequence: no `rope: task` configuration (L2, L3, L4, main) can be constructed, so the L3 5-step smoke, the eval plumbing
smoke and Phase 1 are blocked. `ksp10_bpp_regression` (rope off) is not affected and is running.

## Suggested fix (for reference only — not applied)
In `KSP10ObsEncoder.output_shape`, switch the decoder layers' `multihead_attn.rope` off for the shape-only dummy pass and
restore it in a `finally` (RoPE only rotates, it never changes a shape); plus a test that RoPE is still set on every layer
after `output_shape()`. Tried locally: ksp10/tests then 50 passed (46 + the 3 + the new test). Reverted; please write
your own version.
