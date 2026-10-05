# Why the current full Chain run projects to roughly ten days

This is a read-only analysis of the existing training job and completed timing
reports. The training process, model, configuration, and source were not changed
for this explanation. The projected duration describes current execution, not
an intrinsic requirement of the scientific method.

## Current observations

At 2026-10-03T13:37:52 UTC, all four v7 ranks had completed 74 optimizer updates.
Median durations over the latest 20 updates were 19.32-19.38 seconds; individual
durations were approximately 17.2-23.2 seconds. The job has 6,531 synchronized
updates per epoch and seven epochs, or 45,717 updates. At 19.3 seconds per update,
that is 245.1 hours / 10.21 days of training, before evaluation. The remaining
duration is an extrapolation, not a guaranteed completion time.

The completed selected-source BPP baseline was re-read live: six GPUs, seven
epochs, 30,478 gradient updates, total duration 5h37m13s. Its aggregate time per
update is 0.664 seconds including setup and validation. It used val_loss/min and
disabled rollouts; the current TS job uses the requested unseen task-score
selection with epoch rollouts. This evaluation difference is material to the
final comparison, but cannot explain the training-only ten-day projection.

## Work expansion and implementation overhead

Native BPP processes 100 query rows, two current frames and two cameras: 400
query camera-images per rank/update. TS also processes four query times, eight
observed history anchors per time, and an independent comparison reference.
Before validity masks and deduplication, that is approximately 8,200 query
camera-image references, plus the prompt. The measured real TS batch had 7,546
references and 3,750 unique augmented keys. Sharing removed about half the
references, but unique forward inputs remained about 9.4x BPP's 400 inputs.
The unroll also performs four action-prediction and evidence-scoring passes,
rather than one. Diffusion training still uses one sampled noise timestep per
prediction, not the full iterative inference sampler.

All temporal visual chunks currently use activation checkpointing. Unique
forward representations are shared, but backward can recompute their vision
forward operations. This preserves the approved gradient calculation and
trades runtime for memory. It does not prove the observed total slowdown is
unavoidable, and not every part of backward can be reduced to an exact factor2.

The strongest concrete batching issue is in evidence.py:
ExecutionEvidenceEncoder.forward loops over individual query sequences. Each
nonempty sequence runs one temporal Transformer and two readouts independently.
For 100 queries and four times, this creates up to 400 small temporal calls and
800 small readout calls instead of batched execution. The existing profile
records 2.600 seconds for the evidence forward event spans, versus 0.0048 for
the locator, 0.0425 for the verifier, and 0.0752 for stage lookup. These are
inclusive timings and are not additive attribution of the complete step.

Training also evaluates runtime bookkeeping per query in
structured_training._training_step_scores/append_runtime_history. The belief
locator transfers each predicted distribution to CPU, and surrounding row loops
read GPU scalars as Python values. Such device transfers create synchronization
points. Their exact duration has not yet been separately measured. Source
inspection establishes the execution pattern, not its percentage of runtime.

Temporal_visual.StepVisualBatch.encode partitions by episode/camera/view and
then by 64-frame chunks. The measured profile records 148 query backbone calls
including checkpoint recomputation. Per-occurrence feature views are collected
and later stacked, retaining many small graph operations. Episode-specific
augmentation is scientifically required, but episode-specific backbone call
boundaries are an implementation choice. No claim of achieved speedup from
changing those boundaries is made here.

Visual deduplication happens after raw image collation and device transfer.
The history reader currently materializes two RGB frames per historical anchor,
while NativeHistoryFeatures actually reads only the last RGB frame. A fully
populated batch's history RGB fields alone are approximately 7.18 GiB
(100 x 4 x 8 x 2 paired frames x 2 cameras x 3 x 224 x 224 x four-byte floats).
Current and reference RGB fields raise that to roughly 8.30 GiB, excluding
temporary copies and prompt fields. Native BPP current RGB is roughly 0.224
GiB. Source-frame read union does not prevent re-expansion into these logical
fields. Comparison references are additionally read in a per-query loop rather
than the main history union. These are concrete remaining data/transfer
redundancies, not necessary properties of an eight-anchor evidence model.

## What has and has not been timed

The latest isolated real TS profile measured data assembly19.889s, model
forward/backward15.462s, H2D0.339s, optimizer/clip/scheduler0.057s, EMA0.033s,
total35.784s. With concurrent readers the live distributed loop overlaps data
and model work; those isolated times must not be added again to19.3s. The phase
profile is a different single-GPU batch, not a decomposition of the current
four-GPU steady step.

The query backbone forward/checkpoint event spans total2.279s, evidence forward
spans2.600s, and four single-noise UNet forward spans0.216s in that profile.
Backbone backward, other representation backward, synchronization, graph
construction, and CPU supervision/runtime work are not all separately timed.
Therefore there is no validated percentage attribution, no evidence that all
19 seconds is CLIP compute, and no basis for blaming slow training entirely on
P labels, diffusion sampling, logging, communication, or the server hardware.
P physical labels are already offline; training does not replay the simulator
to generate them on every update.

Using four rather than six GPUs increases per-rank update count by1.5x. It
does not explain the approximately29x per-update difference from the completed
BPP aggregate. Even returning to six GPUs at the current speed would only
reduce the projection toward6.8 days, not a few hours. Four other GPUs were
occupied by unrelated jobs and remain excluded.

At the same45,717 update count, an eight-hour training target requires roughly
0.630 seconds per update; a24-hour target requires1.890 seconds. Compared with
19.3 seconds, those imply about30.6x and10.2x speedups respectively. These are
budget arithmetic, not promises. The remaining execution inefficiencies are
real, but their combined achievable improvement has not been established.

The direct engineering targets are batching the evidence computation, batching
runtime diagnostics/device transfers, avoiding unused/repeated raw RGB field
expansion, and improving same-camera backbone batch formation while preserving
episode-specific augmentation. No U/H reduction, module removal, frozen vision,
label replacement, or shortened epoch schedule is inferred from this analysis.

Evidence: BPP_native_step_profile.md and native completed progress; existing
TS_temporal_visual_step_profile_v2.report.json; aggregated event report
TS_runtime_cost_breakdown_existing_profile.json; live per-rank v7 update logs;
evidence.py, temporal_visual.py, structured_training.py, belief.py,
causal_history.py, canonical_joint_batch.py, and history_features.py.
