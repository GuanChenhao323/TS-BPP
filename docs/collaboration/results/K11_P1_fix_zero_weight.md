# K11 Phase 1 fix — slow-pathway deadlock: zero WEIGHTS instead of zero gates (Fable 2026-10-19, implemented by the SSH executor)

## Problem (`results/K11_P1_screen.md`)
After 2 epochs (and 1 more) of the main run `k11_chain`, |tanh a_1|, |tanh a_2| ≤ 0.004 and the candidate gate g was exactly
sigmoid(−2) = 0.1192 everywhere: the slow pathway never switched on.

## Cause (Fable)
The U-Net cond was `[L2 ; tanh(a_1)·Z ; tanh(a_2)·R]`, with the Z / R dims entering through NEW columns W_new of every U-Net
cond Linear (fresh random init). At init two zeros are chained:
1. tanh(a) = 0 → the Z / R part of the U-Net input is 0;
2. grad(W_new) = upstream × its input = 0 → W_new never leaves its random init;
3. every slow-pathway gradient carries the factor tanh(a) = 0 → the matcher, readout and gate MLP get no gradient (g stays at
   sigmoid(−2));
4. the only moving parameter is a, whose gradient = random W_new × untrained random Z: directionless noise (a reached 0.004
   after 11 k steps).
→ a does not open → W_new cannot learn → Z stays random → a has no reason to open: a closed loop; a larger LR only amplifies the
noise. (Flamingo's tanh gates work because their output feeds a pre-trained LM; here it feeds an untrained W_new that itself
gets no gradient.)

## Fix (ControlNet "zero convolution": zero-initialise the WEIGHT, not the input)
- **`gate_init: zero_weight`** (new value, the default in `ksp11.config`, set in every shipped config that had `zero`):
  gamma_1 = gamma_2 = 1 (constant buffers, no a_1 / a_2 parameters), the candidate gate g stays learnable, and the new U-Net
  cond columns W_new (the last slow + explicit = 14·D input columns of every `model.*.cond_encoder.1` Linear) are set to 0 at
  policy construction (`ksp11.policy.zero_new_cond_columns`; the Stage 0 warm start leaves the reshaped cond tensors at the
  constructor's initialisation, so the zeros survive it).
- Step 0: Z / R multiply zero weights → the U-Net output and the loss equal L2's (P7 still holds exactly); but W_new's input
  Z / R is now non-zero, so W_new gets a gradient at step 1; once W_new ≠ 0 the gradient flows back into Z, R, the matcher, the
  readout and the candidate gate.
- `gate_init: zero` (the old tanh gates) and `one` (constants 1, no candidate gate, no W_new zeroing: the `ksp11_gate_one`
  ablation) are kept unchanged for reproducibility.

## Checks changed
- `tools/ksp11/checks/k11_regression.py` (l2 check): for zero_weight, P7 = the new U-Net cond columns are exactly 0 at start
  (all cond Linear layers) + the cond's L2 dims equal L2's + the loss equals L2's (+ train-mode cond, RNG stream); the
  slow / explicit dims of the cond are only required to be finite (they are non-zero by design). The old assertion
  "slow + explicit dims exactly 0" remains for gate_init zero.
- Tests (`implementation/ksp11/tests`): the tanh-gate tests pin `gate_init='zero'`; new
  `test_zero_weight_p7_through_zero_unet_columns` (policy level: new columns 0, L2 dims equal, Z non-zero, loss and RNG equal)
  and `test_slow_pathway_gradient_after_one_update[zero_weight|zero]`: step 0 → the slow pathway gets no gradient in both
  modes; zero_weight → W_new gets a gradient, and after ONE update of W_new a second backward reaches the Perceiver queries,
  the tokenizer and the candidate gate's (zero-initialised) last layer; zero → W_new gets no gradient and the slow pathway
  still none after the same update (the deadlock, reproduced on CPU). `test_forward_train_reaches_every_parameter…` runs for
  both modes.

## Results of the fix's checks (0414, 2026-10-19 09:33–10:05 UTC)
- Tests (Phase 0 item 1 set): **345 passed, 1 skipped** (= 341 + the 4 new tests; the skip is the DINOv3 real-backbone test).
  (A first run with LIBERO / robomimic added to PYTHONPATH had 2 failures in `ksp/tests/test_eval_pipeline.py`; that file passes
  alone and the whole set passes with the Phase 0 PYTHONPATH - an environment difference, no code involved.)
- Regressions (`k11_regression.py --check both --batches 3 --tol-fp32 1e-5`, freshly prepared `k11_regression_zw`
  (`ksp11_dinov2`, resolved `gate_init: zero_weight`) vs `k11_regression_zw_twin` (`ksp10_L2_B_pooled`), and
  `k11_regression_bpp`; `$AUD/k11_p0/regression_zw`): **passed: true** for both.

| check | gates at start | new U-Net cond columns (max abs, 12 layers) | cond L2 dims rel max-abs | slow / explicit dims max abs | loss rel diff (max) | RNG stream | step-time ratio |
|---|---|---|---|---|---|---|---|
| l2 | 1.0, 1.0 | **0.0** | **0.0** (eval and train) | 2.0 / 2.53 (non-zero by design) | 1.2e-4 (bf16; fp32 rows within the 1e-5 tolerance) | equal | 1.47 |
| bpp | – | – | 0.0 | – | 1.1e-7 | – | – |

## Relaunch
The tanh-gate main run (`k11_chain`, 3 epochs, stopped 2026-10-19 09:11 UTC on Fable's instruction) is kept as
`runs/k11_chain_tanhgate` (EMA checkpoints of epochs 1–3; training_state removed); its epoch-2 EMA is the checkpoint of
`K11_P1_screen.md`. The 7-ep main run restarts from the v92c Chain Stage 0 with the fixed code: `k11_chain` (`ksp11_dinov2`,
gate_init zero_weight, ws8 × 100, 0414 g0–7), started 2026-10-19 09:58 UTC (code 7e7d53c; resolved
`gate_init: zero_weight`, `num_epochs` 7).
