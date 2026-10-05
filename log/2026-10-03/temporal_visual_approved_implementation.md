# Approved temporal visual protocol and full Chain restart

## Approval and scientific scope

The user-approved attachment SHA256 is
`6f267985c250ddcd8d181039276dff606d317b0e217d23627939b7aeecb49e65`.
This supersedes the pending camera/logical-batch sharing proposal. Parameters
are sampled independently for each `(global_seed, optimizer_step, episode_UID,
camera, prompt_or_query_view)`. The complete query episode shares crop, all
ColorJitter factors, and ColorJitter operation order across current observations,
U=4 histories, and comparison references. Prompt frames share their own
parameters; prompt/query views, cameras, and episodes are independent. A new
optimizer step produces new parameters. Explicit local generators do not
consume the global Torch RNG or depend on data-loader worker execution order.

This is a disclosed training-protocol change from independent-call augmentation,
not strict numerical equivalence to the old TS implementation. Deduplicated
encoding is compared against repeated encoding under this same approved new
protocol. Original BPP baseline source and augmentation are unchanged.
Temporal consistency itself is not claimed as a novel research contribution.

U=4, H=8, current horizon=2, all declared model modules/losses, and the complete
311-task / 6,220 TRAIN / 1,555 VAL Chain selection are retained. P-I remains the
separate Instantaneous-condition P diagnostic. Native physical predicates enter
offline losses only, not deployed policy inputs. Unknown support stays masked;
this run does not establish the final W method or failed-grasp recovery training.
No qualified recovery trajectory or reviewed prompt pair is invented.

## Implementation

- `implementation/tsbpp/temporal_visual.py`: explicit parameter sample/apply,
  physical-key consistency checks, step-local shared visual feature nodes,
  repeated-reference mode, activation checkpointing, and physical-key reuse
  statistics. No trainable feature is cached across optimizer steps.
- `prompt_tokenizer.py`, `history_features.py`, `structured_obs_encoder.py`:
  consume the existing CLS/region projections through the shared visual graph;
  native modality ordering, proprioception, and executed-action evidence remain.
- `structured_training.py`: prepares current/history/reference tensors without
  re-running their camera backbones; stage/effect supervision and actor rules
  are unchanged by this optimization.
- `logical_batch_gradients.py`: accumulates query adjoints and propagates the
  complete shared prompt/visual/history adjoint once, then synchronizes full
  logical-batch gradients across ranks.
- `canonical_joint_batch.py`: carries actual reference and paired-prompt frame
  indices rather than inferred physical identities.
- `joint_workspace.py`, `joint_configuration.py`,
  `tools/train_ts_joint_fullscale.py`: explicit approved protocol configuration,
  source/approval receipts, native full training lifecycle, and loader settings.

Activation checkpoint recomputation during backward is allowed. The requirement
is one shared representation node per unique augmented physical frame within a
logical forward, not a prohibition on backward kernel recomputation.

## Numerical evidence and limitations

CPU temporal tests passed; GPU FP32/BF16 repeated-versus-deduplicated tests passed
for 345 gradient-bearing parameter tensors and an AdamW update. The separate
89-test structured-training, prompt-pair, causal-history, canonical-batch, and
workspace regression suite passed in 134.419 seconds. After the final reporting
and loader edits, 13 changed-area tests passed in 22.568 seconds.

An initial independent monolithic-versus-split NCCL comparison failed. The failure
was retained and isolated: cuDNN TF32 and BF16 kernel arithmetic depend on query
batch size. With TF32 disabled, the direct monolithic reference versus split-query
FP32 global gradient relative L2 error was 7.23e-7. BF16 split-one versus whole-two
was 0.008474; it is NOT certified as interchangeable execution. Keeping the same
whole query batch reduced first-update BF16 error to 7.36e-5.

The final two-rank NCCL tests passed two independent SGD updates, including a
rank with no valid action targets. All 345 gradient-bearing tensors and updated
parameters were checked without relaxing existing tolerances. FP32 split-query
maximum global relative L2 error was 1.103e-6; BF16 same-query-batch maximum across
the two updates was 0.004588 (0.459%, below the declared 0.5% cap). This BF16 result
applies to the selected complete per-rank query batch, not arbitrary microbatches.
Evidence: `temporal_visual_nccl_v2.stdout.log`.

These are engineering checks on controlled synthetic fixtures. They do not
establish task success, semantic identifiability, or learned recovery.

## Actual complete-query profiling

Each row below is one measured real 100-query batch after one warmup update;
all runs use a single GPU, U=4/H=8, and native BF16 optimization. Data preparation
was not overlapped with background workers in these measurements.

| Execution | Total seconds | Data seconds | Model forward/backward seconds | Peak allocated GiB |
|---|---:|---:|---:|---:|
| Frozen TS v5 | 134.33 | 67.39 | 66.47 | 66.83 |
| Shared prompt/frontier | 58.72 | 21.33 | 36.95 | 45.37 |
| Temporal visual, query microbatch 4, frame chunk 16 | 54.61 | 18.75 | 35.41 | 24.62 |
| Temporal visual, complete query batch 100, frame chunk 64 | 35.78 | 19.89 | 15.46 | 36.82 |

The final measured batch had 7,546 logical camera-frame references and 3,750
unique augmented physical keys, a 2.0123 reuse ratio. Branch counts were current
1,468/1,372, history 5,856/3,296, reference 200/198, and prompt 22/22
(references/unique within branch). Cross-branch duplicates mean within-branch
unique counts cannot be summed to obtain the global union. Cross-unroll and
cross-query-row union counters are now also emitted in live training records;
they are not retrospectively guessed from this profile.

The 3.75x total speedup combines data-read, prompt/frontier, visual-sharing, and
complete-query execution changes; it is not attributed to deduplication alone.
There is no measured four-GPU sustained throughput or final training ETA yet.
Inclusive module timers overlap and must not be summed. Query backbone timers
exclude the prompt's direct `forward_features/head` calls. All completed CUDA
hook events were accounted for. Figure: `TS_temporal_visual_step_profile_v2.png`.

## Background full training

Run: `/data/guanchenhao/ts_bpp/runs/ts_bpp_P_I_chain311_7epochs_seed0_20261003_v6`.
Frozen source: `/home/guanchenhao/TS_BPP/run_sources/ts_bpp_P_I_chain311_7epochs_seed0_20261003_v6`.
Launcher PID: 4041436; launch time: 2026-10-03T12:59:45 UTC.

Configuration: GPUs 0-3, world size 4, fresh seed 0, Chain 7 full epochs,
100 query rows per rank, internal query batch 100, visual frame chunk 64,
two background readers per rank, prefetch factor 1, four CPU resize threads per
reader, and maximum `unseen_test_mean_score` checkpoint selection. No train-step
cap or reduced data/model is used. Combination retains the separate native
13-epoch recipe and has not been launched by this entry point.

Moving randomized query/prompt draws into seeded workers changes the exact RNG
sequence compared with worker=0. Sampling distributions and native epoch task
quotas are retained; bitwise input/noise replay across worker counts is not
claimed. Augmentation parameters remain source/step deterministic.

GPUs 4-7 were occupied by unrelated processes and are excluded. The supplied
native full-scale P-I ontology is `instantaneous/manifest.json`, SHA256
`db124d34b67f8ba627facb3720bc28cb8e57e73b5aa591c83cd67a4e25d23683`.
An initial preparation call mistakenly named its parent physical-predicate
manifest; strict P-I schema validation rejected it before creating a run or
updating parameters. The corrected call binds the same previously approved P-I
ontology used by v5. No schema check was bypassed.

Status at document creation: v6 reached dataset initialization but completed zero
updates. Eight forked readers remained in thread synchronization waits and GPUs
had no first-batch computation. The own launcher session was stopped at
2026-10-03T13:06:14 UTC; `operational_stop.json` preserves zero per-rank counts.
The follow-up v7 freezes the same approved model/data/loss protocol with explicit
`multiprocessing_context='spawn'` for train and VAL. This prevents readers from
inheriting initialized CUDA/OpenMP state. It follows the documented multi-worker
NCCL start-method requirement in the [PyTorch DDP documentation](https://docs.pytorch.org/docs/2.14/generated/torch.nn.parallel.DistributedDataParallel.html).
Existing HDF5 pool serialization drops parent handles and reconstructs read-only
worker handles. No numerical tolerance or semantic rule was changed.

The v7 live run directory is
`/data/guanchenhao/ts_bpp/runs/ts_bpp_P_I_chain311_7epochs_seed0_20261003_v7`.
Its background launcher PID is 4075124, started at 2026-10-03T13:09:01 UTC.
Per-rank update records now serialize the actual temporal visual report, including
cross-unroll and cross-query-row counters. Launch and live update receipts are
separate evidence; live evidence will be appended after updates appear.

### Actual optimizer update acceptance

At 2026-10-03T13:14:57 UTC (21:14:57 China time), all four v7 ranks had completed
two optimizer updates in epoch 0. Their worker PIDs were 4075203-4075206. The
latest rank losses were 1.180762, 1.361103, 1.331846, and 1.344811. Losses and all
reported gradients were finite. After distributed averaging, current vision,
tokenizer, structure encoder, evidence encoder, locator, verifier, lookup,
history features, and action decoder all had nonzero gradients in every reported
trainable tensor of those groups. This establishes actual training participation,
not learned semantic correctness or task success.

Rank 0 had no supported auxiliary P-I labels in its latest task batch; its
locator/match/boundary denominators remained zero. Ranks 1-3 had respectively
361/352/332 locator support and 361/351/332 effect-match support. No unknown
label was filled to make the counters positive. Invariance remained inactive
because there was no reviewed prompt pair.

The latest four physical-frame reuse ratios were 2.0872, 1.6028, 2.0447, and
2.3558. Cross-unroll ratios were 1.3087, 1.1915, 1.2759, and 1.3293;
cross-query-row ratios were 1.4375, 1.2127, 1.4482, and 1.5981. Their exact
scope/counts are preserved in `live_training_acceptance.json` and per-rank update
logs. GPU 0-3 memory usage was approximately 54-58 GB in the accepted snapshot.

The native loop's second-update iteration durations were approximately 49-50
seconds per synchronized four-rank update. This differs from the single-GPU
35.78-second engineering profile, which must not be presented as distributed
throughput. Only two updates have been observed; neither a steady-state ETA nor
a claim of completing training in a few hours is justified. No full epoch,
unseen-task success score, or best checkpoint exists yet. The background job
continues with the full seven-epoch recipe and no imposed update cap.

Evidence: remote v7 `live_training_acceptance.json`, locally synchronized as
`TS_full_chain_v7.live_training_acceptance.json`, plus the preserved live
progress/update records. Code review cleared the final spawn and logging edits;
the focused workspace regression suite also passed after those changes.

At 2026-10-03T13:17:31 UTC, the background launcher was still alive and each rank
had reached ten actual optimizer updates. The initial two-update acceptance
snapshot is preserved; `TS_full_chain_v7.live_training_progress_snapshot.json`
contains the later early-training timing and finite-gradient observation.
The later 13-update observation at 2026-10-03T13:18:30 UTC gave a per-rank median
of 19.95-20.32 seconds after excluding the first two updates; all latest gradient
groups remained finite. At that early rate, the complete 6,531 updates/epoch times
7 epochs (45,717 synchronized updates) projects to approximately 10-11 days of
training alone, excluding calibration/validation/rollouts. This is an explicit
linear extrapolation from early batches, not a guaranteed ETA. The optimized job
has started, but the compute gap to native BPP's few-hour run remains material.

## Follow-up experiments

Keep the short independent-call versus temporally-consistent TS augmentation
ablation separate. It is not a prerequisite for this first complete training.
Same-supervision and action-budget controls, Combination training, closed-loop
success evaluation, and recovery evidence remain required for research claims.

Local and remote edited sources were verified by SHA256. Transfer archives were
removed after verification; only small experiment logs, reports, and figures
were synchronized. Existing datasets and distinct evidence were preserved.
