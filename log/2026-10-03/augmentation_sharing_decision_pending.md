# Augmentation sharing decision: pending user review

The user requested a complete problem statement for another AI. No approval
has been given to change augmentation correlation. Long training remains
stopped. A bounded two-update engineering profile of the already implemented
prompt/frontier optimization is running separately on allocated GPU0.

## Verified conflict

The resolved full Chain configuration contains RandomCrop ratio 0.95 followed
by resize and ColorJitter brightness 0.3, contrast 0.4, saturation 0.5, hue 0.08.
The native TransformerObsEncoder.forward calls the training transform for each
camera on every call. NativeHistoryFeatures selects the last real image of
each historical observation pair and invokes that same native encoder. The
prompt tokenizer invokes the shared training transform separately.

The installed torchvision RandomCrop.forward draws crop parameters once per
call and applies them to the input tensor. ColorJitter.forward likewise draws
one operation order and parameter set per call. Batch images share those
parameters within a call; separate calls draw again. Consequently, one physical
frame can have different augmented inputs across U points, history/current and
comparison-reference branches, and microbatches.

For trainable vision F and physical image x, F(T_a(x)) and F(T_b(x)) cannot in
general be replaced by one shared feature while preserving the old function.
Sharing decoded source pixels is exact; sharing vision features across distinct
random augmentations is a training-rule change.

## Proposed rule, not implemented or approved

Keep every augmentation type and strength. Draw one query augmentation parameter
set per camera and logical optimizer batch, apply it consistently to all query
current/history/comparison-reference frames, and retain independent prompt
augmentation. New optimizer batches draw anew. Camera identities remain distinct.
Deduplicate physical source IDs only within the step and never cache trainable
features across optimizer updates. Preserve gradient contributions of every
consumer. Do not introduce labels, shorten U4/H8, remove losses or modify action
targets. A memory-bounded execution schedule is still needed; constructing one
giant retained vision graph is not a justified solution.

This resembles native BPP sharing augmentation within its batched query call,
but it extends correlation across TS temporal/evidence branches and cannot be
described as identical to the old TS training inputs. Potential benefits for
temporal consistency and speed are hypotheses. Reduced augmentation diversity
within a step and changed gradient variance are material risks.

## Required evidence after approval

Establish an explicit non-deduplicated reference using the approved shared
augmentation parameters. Compare exact source identities, augmented input values,
loss support and weights, loss values, all trainable parameter gradients and
optimizer updates against deduplicated execution. Check padding, repeated physical
IDs across microbatches, both cameras and history/current/reference consumers.
Check prompt independence, no future input, and cache destruction before the next
step. Report BF16 rounding separately from semantic deviations.

## Current engineering evidence and limits

- Existing structured-training and prompt-pair suites: 39 tests passed.
- Independent CPU gloo two-rank reference, two consecutive updates, 336 gradient
  tensors checked per rank: maximum absolute error 1.341104507446289e-7 on update
  0 and 9.685754776000977e-8 on update 1. Rank1 has zero action support; parameter
  values after SGD also match. This is typed-input FP32/gloo evidence, not raw
  BF16/NCCL proof.
- CPU BF16 whole versus original frozen microbatch global gradient relative L2:
  0.002077002013351714. Whole versus new frontier: 0.002072307097623243. Original
  microbatch versus frontier: 0.00013967388263712546. Tiny reference gradients can
  have large relative errors despite absolute errors around 4.53e-9. This is a
  reported rounding comparison, not bitwise equality or real GPU proof.
- Current/history grouped source reads and contiguous requested HDF5 hyperslabs
  matched exact complete batch and RNG hashes in two real 100-query batches;
  measured CPU assembly improved from 63.59/72.51 to 19.66/22.95 seconds. Comparison
  reference reads still require integration into the complete physical union.
- A one-CPU-thread probe was slower and changed batch hashes; rejected and not
  adopted. No equivalence claim is made for that trial.
- The frozen old TS measured step was 134.325 seconds, including 67.392 seconds
  of data assembly and 66.471 seconds of logical model forward/backward. The
  independently measured native BPP step mean was 0.6207 seconds with prefetched
  input, one GPU and no DDP; the conditions do not support a clean overall ratio.
- The completed native Chain run took 5h37m13s on six GPUs but had rollout_every=-1
  and checkpoint selection by val_loss. It is not the same evaluation/checkpoint
  protocol as the requested unseen_test_mean_score selection.

## Questions for methodological review

1. Is shared query augmentation across U/evidence/current/reference appropriate
   for this causal state/effect model, while prompt augmentation stays independent?
2. Should sharing be per physical frame, per trajectory, or per camera/logical
   batch? These choices have different joint augmentation distributions.
3. Does the fair BPP control require a corresponding temporal augmentation rule,
   or is unchanged native BPP sufficient with an explicit TS training disclosure?
4. Which numerical evidence is necessary for the new shared-augmentation reference
   versus deduplicated execution, without requiring impossible equality to the
   independently augmented old TS function?

Evidence paths:
- log/2026-10-03/P_I_chain_fullscale_resolved_config.yaml lines 8135-8143.
- implementation/tsbpp/history_features.py lines 53-68.
- implementation/tsbpp/prompt_tokenizer.py lines 139-146.
- /home/guanchenhao/BPP/behavior_prompting/train_network/model/vision/transformer_obs_encoder.py.
- /data/guanchenhao/envs/bpp-cu128/lib/python3.10/site-packages/torchvision/transforms/transforms.py
  RandomCrop.forward line 660 and ColorJitter.forward line 1260.
- log/2026-10-03/joint_gradient_execution.stdout.log.
- log/2026-10-03/BF16_original_microbatch_frontier_equivalence.json.

## Subsequent bounded profile completion

The GPU0 profile completed exactly two optimizer updates. Warmup: 69.7258 seconds
(CPU assembly 30.2486; logical model forward/backward 38.9622). Measured step:
58.7204 seconds (CPU assembly 21.3279; logical model forward/backward 36.9513;
H2D 0.3413). This uses U4/H8/batch100/BF16 and unchanged independent augmentation;
no vision-frame sharing has been implemented. The profile excludes DDP and
rollouts and has only one post-warmup observation, so no full-training ETA is
established. Raw report, summary and phase visualization are retained under
TS_prompt_frontier_step_profile_v1.*. The training-rule decision remains pending.
