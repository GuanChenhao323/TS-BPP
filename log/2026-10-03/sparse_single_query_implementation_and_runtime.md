# TS-BPP sparse single-query implementation and runtime

Recorded: 2026-10-03 UTC. This is an implementation report, not a task-success or novelty claim. Source files and documentation are in English.

## 1. Actual run identities

- Formal Chain run: `/data/guanchenhao/ts_bpp/runs/ts_bpp_P_I_chain311_7epochs_seed0_20261003_v8_sparse`.
- Frozen formal source: `/home/guanchenhao/TS_BPP/run_sources/ts_bpp_P_I_chain311_7epochs_seed0_20261003_v8_sparse`.
- Background launcher PID: 423165; physical GPUs: 0, 1, 2, 3.
- Formal lifecycle: Chain 7 epochs, seed 0, batch 100 per rank, global query batch 400, BF16, AdamW, native scheduler/EMA/clipping, maximum `unseen_test_mean_score` checkpoint selection. No training-step cap.
- The launch receipt alone is not evidence of an optimizer update. Per-rank progress and actual update records provide that evidence.
- Completed timing: `/data/guanchenhao/ts_bpp/diagnostics/sparse_single_query_chain_20261003_v2/profile/report.json`, with a separate frozen source. All Adam state step counters are 100.
- Old v7 terminated with user authorization at 306 updates, before its first completed epoch, with no disk checkpoint. Its configuration, frozen source, logs and profiles remain intact. The earlier launcher-only pause did not stop the independently grouped workers; the stop receipt documents the increase from 230 to 306. Formal v8 starts a fresh model, not an invented resume.

## 2. What is being learned

The intended mechanism separates requirements represented by selected prompt evidence from a particular demonstrated execution path. A learned prompt-local state representation supports current-state localization. A separate observed-reference-to-current evidence representation supports checking whether a prompt-local transition has been realized. These predictions guide reading the prompt before native diffusion action prediction.

This run is specifically the approved **Instantaneous-condition P diagnostic (P-I)**. It uses extra offline simulator-derived predicate supervision over the original demonstration trajectories. It is not the final observation-only W experiment, a recovery-success experiment, or proof that the separation is identifiable from successful demonstrations alone.

No manual approach/grasp/pull skill-stage IDs were added. Predicted boundaries, states and transitions remain model outputs. Physical condition labels enter the losses after scoring; they do not select a history reference, choose a forward stage, or enter the action decoder.

## 3. One real optimizer update: input and computation

### 3.1 Native task/query sampling

`CanonicalJointBatchAdapter.build_batch` in `implementation/tsbpp/canonical_joint_batch.py` receives one complete prompt and 100 native sampled query starts belonging to the same task. Query and prompt sources are split/clock bound. The main recipe explicitly sets `unroll_steps=1`, `query_stride=1`, `history_size=8`, and `visual_history=sparse_reference_current`.

Each query retains the native current observation horizon of two frames and the native action target horizon of 16. The sparse reader test compares the exact action values, validity, source indices and reconstructed current pixels against the native-target path.

### 3.2 Causal history/reference selection

`sample_past_reference` in `implementation/tsbpp/training_reference.py` samples a real source observation strictly before the query, balanced between short and long elapsed intervals when available. The selection depends on source identity, actual clock and reset boundaries, not correct stage or physical condition labels.

`interval_plan` in `implementation/tsbpp/sparse_visual_data.py` retains up to eight low-dimensional anchors between the reference/native previous observation and the current observation. Native previous/current observations are included. Executed action observations are admitted only when their actual execution completion is causal and after the relevant reset. These are context inputs, separate from future imitation targets.

The eight anchors are not eight RGB images. The visual inputs are the causal reference plus the two native current frames. A missing valid past reference leaves directed effect-loss support unknown.

### 3.3 CPU physical-frame pool

`attach_sparse_frame_pool` deduplicates physical `(episode, frame)` identities before image decoding, expansion or device transfer. Every camera uses the same physical identity map. The batch contains a compact RGB pool and integer gather maps for current/reference consumers; raw history observations contain proprioception only.

For 100 queries and two cameras, the query-side upper bound is 600 unique camera images. Over the measured 99 post-warmup updates, the actual query pool was 542-592 images, median 572. Shared prompt images were 12-42, median 24. The median total physical forward inputs were therefore about 596, rather than the old approximately 3,750.

### 3.4 Shared augmentation and backbone

`StepVisualBatch.encode` in `implementation/tsbpp/temporal_visual.py` samples augmentation by `(seed, optimizer step, source episode, camera, prompt/query view)`. Different episodes keep independent parameters; a physical frame reused within the same query view keeps its augmentation. Prompt/query views remain independent. There is no activation cache across optimizer steps.

The v2 optimization transforms each episode with its own parameters, then concatenates transformed images across episodes for each camera/view. The deterministic trainable native ViT backbone runs in chunks of 64 images. Gather indices restore consumer order and keep a live gradient. No model was frozen or replaced.

Checkpointing recomputes backbone activations during backward. Hence a unique physical forward image is not a claim that its arithmetic executes only once in the entire forward/backward update. Query backbone hook calls fell from median 76 in sparse v1 to 20 in sparse v2, including recomputation.

### 3.5 Complete structured prompt encoder

`LocalPromptTokenizer` in `implementation/tsbpp/prompt_tokenizer.py` shares native BPP visual weights and preprocessing. Current queries retain CLS features. Prompt images retain CLS plus 4x4 mean spatial regions, with new modality/camera identities and action/proprio projections. A real terminal observation is an independent final chunk; no terminal frame is invented from padding.

`AlternatingChunkGlobalEncoder` in `implementation/tsbpp/selection.py` has two local payload layers and three chunk/global attention pairs, dimension 768 and eight heads. It reuses pinned VGGT Block code with LayerScale 0.01; no VGGT pretrained weights are loaded. Local payload and global contextual features remain separate. This is a block reuse, not the complete VGGT geometric model.

`ContextEvidenceSelector` uses hard-concrete gates on contextual features. `OrderedPromptStructureEncoder` in `implementation/tsbpp/prompt_structure.py` predicts boundary logits over actual action times, extracts model peaks, and pools selected local payload into state nodes `s_i` and eight interaction tokens per transition `g_i`. Context determines gates/boundaries; it is not substituted as the pooled value payload. State evidence uses reviewed `nearest_observed` windows with a one-second maximum source distance. Fixed actual endpoints do not suppress nearby predicted boundary candidates in peak separation.

The prompt is encoded once per logical query batch, with shared gradients. The final lookup memory has state/transition type and predicted-order embeddings. Localization/effect matching use the content representations before lookup-only embeddings.

### 3.6 State and effect inputs

`NativeHistoryFeatures` in `implementation/tsbpp/history_features.py` combines actual observed proprioception, executed actions, clock offsets and valid masks. Only native previous/current slots have query RGB features; the real comparison reference is inserted or reused with its actual clock.

`ExecutionEvidenceEncoder` in `implementation/tsbpp/evidence.py` uses a two-layer temporal Transformer, four effect queries and a separate state query. Histories are padded/masked and processed in batches, not with one Transformer call per query row. Empty/invalid evidence remains explicitly masked.

The **state readout reads native current horizon2 tokens only**, with the existing query positional embedding preserving previous/current order. It does not consume extra H=8 RGB or depend on the chosen comparison reference.

The **effect readout reads sparse causal visual evidence plus the low-dimensional/action interval**. The reference-role embedding marks the actual comparison reference only in this branch. The encoder has not been deleted.

### 3.7 Localization, effect checking, lookup and actor

`PromptStateLocator` compares the current state readout with prompt state prototypes and predicts probabilities over valid prompt-local states.

`PromptEffectVerifier` uses prompt interaction tokens to read the four effect evidence tokens and predicts a transition logit with explicit support validity. Its two-layer attention comparison is retained.

`JointStructuredDiffusionPolicy._soft_training_condition` uses the model's predicted nonterminal stage probabilities, renormalized over valid transitions, for training lookup. `StageAwarePromptLookup` in `implementation/tsbpp/stage_lookup.py` applies the resulting stage bias to the original BPP prompt/current decoder. Beta is stop-gradient. No correct stage is supplied.

Native current tokens and lookup tokens feed the original observation-condition integration and FiLM-conditioned diffusion UNet. There is one actor forward and one sampled diffusion timestep per query update, with native action horizon16, noise target, normalization and input perturbation retained. The old U=4 actor expansion is a named sequence/dense diagnostic, not the main update path.

## 4. Supervision and losses

`NativeInstantaneousConditionSupervision` in `implementation/tsbpp/native_instantaneous_conditions.py` reads the approved immutable P-I predicate records for TRAIN/VAL only. Its loss-only request contains source identities, actual query windows and the independent observed reference. No predicted feature or stage is passed to the provider.

`map_instantaneous_events` in `implementation/tsbpp/instantaneous_condition_events.py` maps physical condition/event support to the model's predicted states/transitions. State compatibility is native occupancy at an exact predicted source-time anchor. Event mapping requires a real before/after condition and the event bracket within a predicted transition, with real action support. Ambiguous/unsupported mappings remain masked; unknown is not a forced negative or a manually assigned stage.

For effect supervision, if the actual reference has the event's before condition, a current after condition is positive, a current before condition is negative, and another current condition is unknown. Persistence confirmation is recorded separately and does not redefine when a condition becomes available.

The objective weights are:

| Component | Weight | Role |
| --- | ---: | --- |
| Native action diffusion MSE | 1.0 | Imitation of native target actions |
| Locator | 0.1 | Supported physical-condition correspondence to predicted states |
| Match/effect | 0.1 | Supported realization since the actual reference |
| Boundary | 0.1 | Supported physical event/boundary constraints |
| Selection | 0.001 | Selection budget and evidence coverage |
| Invariance | 0.05 | Reviewed compatible paired-prompt objective |

Over the 100 measured engineering updates, the accumulated support denominators were action 154,097; locator 7,358; match 7,119; boundary 119; selection 100. Invariance support was **zero**: no qualified paired prompt was provided in this P-I run. Its implementation remains present, but this run does not train or validate that objective. Support varies by task; a single batch with zero auxiliary support does not describe the entire run.

The U=1 protocol retains supported loss definitions and weights, but changes sampled time coverage relative to dense U=4. The old support-weighted ratios are not automatically an unbiased average of four independent losses. Numerical equivalence is asserted for compact versus repeated execution **under the new protocol**, not between the old and new scientific inputs/objectives.

## 5. Gradients, distributed execution and remaining CPU work

`backward_joint_logical_batch` in `implementation/tsbpp/logical_batch_gradients.py` prepares the compact visual graph and prompt once, computes source-layout support, performs the query forward/loss backward, then injects accumulated representation adjoints into the original live shared graph. `PromptGradientFrontier` prevents repeated prompt backward while preserving gradients through the shared representation. The main microbatch is 100, so one query forward handles the entire local logical batch.

The support prepass is metadata/loss mapping, not a second neural query forward. Loss mapping is nevertheless called for planning and actual loss construction. It still incurs Python work and device synchronization for source/structure metadata and diagnostics.

The main training path no longer creates or steps a per-query Python belief runtime. However, not all `.cpu()`/scalar readbacks have been removed: boundary peak extraction, physical correspondence diagnostics, support mapping and training report construction still use them. Claiming a fully GPU-only hot path would be incorrect.

For four ranks, query and shared-representation gradients are completed locally and then mean-reduced in 32 MiB buckets. This synchronization does not overlap like ordinary DDP reduction during the entire backward. Its cost was not included in the single-device timing and must be measured from formal updates.

## 6. Inference and epoch evaluation

`online_step` in `implementation/tsbpp/structured_inference.py` uses current features once, predicts locator/effect scores, updates the persistent model-owned `StructuredRuntime`, and performs lookup/action sampling only for allowed rows. Deployment still uses calibrated confidence, completion/uncertainty and retry/budget logic; training uses its approved soft predicted stage rule.

`LiberoJointRunner` in `implementation/tsbpp/libero_joint_runner.py` collects actual native observations and executed actions. Sparse online history begins at the model's actual attempt reference, includes low-dimensional interval anchors, gathers the shared two-current-frame RGB features and retains an older real reference when needed. Reset/model/prompt changes require proper runtime reset. Blocked rows receive no fabricated action row. Native execution prefix, task success and budgets remain runner responsibilities.

`LiberoEpochEvaluation` in `implementation/tsbpp/libero_epoch_evaluation.py` retains VAL threshold fitting and actual native LIBERO task-score hooks for the evaluated EMA weights. Unsupported calibration stays undefined. The selected checkpoint monitor is maximum `unseen_test_mean_score`. No task success has yet been established for this new run.

The normal-data P-I run has not trained recovery from dropped objects. A synthetic control-protocol test validates wiring, not simulator recovery. The dense W provider route remains separate; an actual sparse W quality/label study is not established by this P-I run.

## 7. Measured runtime

The v2 report contains 100 real optimizer updates; update0 is warmup and the remaining99 are timed. It covers88 distinct tasks.

| Measurement | Median seconds | Mean seconds |
| --- | ---: | ---: |
| Whole update | 2.355946 | 2.437663 |
| Wait for prefetched data | 0.000243 | 0.083557 |
| Host-to-device transfer | 0.019309 | 0.018958 |
| Logical forward and complete backward | 2.153706 | 2.252380 |
| Clip, optimizer, scheduler, zero-grad | 0.047554 | 0.047938 |
| EMA | 0.033737 | 0.034360 |

Whole-update p10/p90 were1.958177/3.070016 seconds; minimum/maximum were1.662422/3.687803 seconds. Allocated memory median/max were16.62/18.08 GiB; reserved memory was24.67 GiB. Data workers perform assembly in the background; a tiny foreground wait is not zero assembly cost.

The backward callback alone measured0.078375 seconds median. **That excludes deferred direct representation VJP** and must not be presented as the complete model backward cost.

Inclusive CUDA hook measurements, not an additive breakdown:

| Hooked module | Median seconds | Calls |
| --- | ---: | ---: |
| Query backbone, including checkpoint recomputation | 0.330435 | 20 |
| Prompt structural encoder | 0.331836 | 1 |
| Prompt local tokenizer | 0.020153 | 1 |
| History features | 0.009076 | 2 |
| Execution evidence | 0.008484 | 1 |
| State locator | 0.000967 | 1 |
| Effect verifier | 0.010633 | 1 |
| Stage-aware lookup | 0.015923 | 1 |
| Native diffusion UNet | 0.015258 | 1 |

Prompt backbone uses direct feature/head calls outside the query-backbone hook. These hook numbers omit ordinary parameter-gradient work and cannot explain the entire2.15-second logical block by summation. Approximately0.7 seconds of listed hook work does **not** prove the remaining1.4 seconds is all CPU or all one network. More granular direct-VJP/CPU profiling is required for that attribution.

The native BPP single-device reference is0.620668 seconds for one post-warmup measured batch. The new TS median divided by that reference is3.7958. The original completed BPP run used6 GPUs and30478 updates in5h37m; this TS run uses4 GPUs and a different update count. Neither comparison is a task-matched100-batch experiment. A precise total-duration or speedup claim must not be inferred from this ratio alone.

Sparse v1 measured3.572281 seconds median. Keeping independent episode augmentations but pooling the deterministic backbone reduced it to2.355946, about34% lower. Query-backbone hook time fell from1.088778 to0.330435 seconds. This demonstrates a real implementation bottleneck in small episode-group backbone calls; it is not evidence that all remaining implementation overhead has been eliminated.

Compared with BPP, remaining actual work includes approximately1.43x query images, trainable visual checkpoint recomputation, a large structured prompt with spatial/action tokens and alternating attention, extra supervision mapping, representation-adjoint backward, and new evidence heads. The unchanged actor UNet forward is about15 ms and is not the main source of the multi-second cost. The compact evidence network forward is about8.5 ms, not seconds.

Both100-step processes wrote complete reports with Adam step100, then printed `terminate called without an active exception` during interpreter teardown. The reports preserve this limitation. This is an abnormal diagnostic-process shutdown, not a clean process exit or a missing optimizer update. The bounded profiler saves no model checkpoint.

## 8. Verification and unresolved claims

- Eight targeted sparse/online checks passed: native target/source preservation, current-state/history independence, previous/current ordering, one actor forward without training runtime, compact/repeated FP32 loss/all-gradients/one-update equivalence, supervised-head gradient support, sparse closed-loop control fixture, and reference-policy-aligned runtime parity.
-95 CPU changed-path regression tests passed. An earlier invocation incorrectly hid GPUs for two NCCL-only tests; those errors were an invalid test environment, not counted as passes.
- One CUDA BF16 repeated/deduplicated gradient/update test passed:345 gradient tensors checked; global relative gradient L2 error0.0001084.
- Source review found and resolved a transient loss/support mask mismatch. Frozen formal source includes the reviewed fix.
- No new checkpoint, trained mechanism accuracy, unseen success rate, recovery success, qualified invariance support, matched-world-size BPP control, or complete sparse W supervision result is claimed here.
- Formal per-rank updates and multi-GPU wall time are recorded separately as they become available. Existing frozen sources and diagnostic outputs are not modified to hide previous results.

## 9. Actual four-GPU acceptance snapshot

At2026-10-03T15:43:41 UTC, all four ranks had completed143 real optimizer updates in epoch0. The exact snapshot is `TS_full_chain_v8_sparse.live_training_acceptance.json` locally and `live_training_acceptance.json` in the remote formal run directory.

Per-rank median native batch-time metrics after excluding the first ten updates were2.8540,2.8473,2.8456 and2.8457 seconds. These are actual multi-GPU update measurements; the2.3559-second result above is the earlier single-device diagnostic. This is approximately400 query rows per synchronized update, not four independent100-query optimizer updates.

All143 recorded updates had finite gradients and nonzero gradient coverage in the current visual encoder, prompt tokenizer, prompt structure encoder, execution evidence encoder, locator, verifier, lookup, history features and diffusion UNet on all four ranks after synchronization. No recorded action target lacked lookup. Invariance support remained zero.

There are6531 synchronized updates per epoch and7 epochs. Extrapolating the early2.85-second metric gives approximately36 hours of training updates alone, excluding initialization, VAL calibration, actual task rollouts, checkpointing and speed drift. This is an estimate, not a guaranteed completion time. The run remains active in the background; no epoch or new checkpoint was complete at this snapshot.
