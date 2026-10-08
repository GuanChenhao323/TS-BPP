# Drawer prompt, wine-bottle behavior, and false completion

Evidence collected on 2026-10-08. This report describes an observed failure of the completed TS-BPP Chain D run. It does not establish the root cause and does not authorize a method change. No training, model, threshold, or running evaluator was changed while collecting this evidence.

## The question to resolve

The requested task is `open_the_middle_drawer_of_the_cabinet`. The recorded failure shows the gripper interacting with and apparently grasping the wine bottle rather than accomplishing the requested drawer opening. The user described this as taking a wine glass; the visible object and relevant dataset task names indicate a wine bottle. Object contact/grasp has not been independently certified from simulator contact predicates in this audit.

The immediate questions are:

1. Was a different task's prompt or action target accidentally supplied?
2. Was wine-bottle manipulation included in training?
3. If the supplied prompt is correctly bound, where does task-specific information stop controlling the action: prompt content, structure encoding, stage lookup, or diffusion actor?
4. Why does the runtime subsequently declare completion even though LIBERO reports failure?

The last two questions must be separated. A false completion at the end does not, by itself, explain the earlier choice of the wrong object.

## Watch these actual recorded trajectories

| Example | Video | Native result | Purpose |
| --- | --- | --- | --- |
| `test_0000` | [Drawer prompt, bottle interaction, false completion](videos/test_0000_model_completed.mp4) | Failure, reward 0 | Primary failure to analyze |
| `train_0000` | [Same drawer prompt, blocked execution](videos/train_0000_blocked.mp4) | Failure, reward 0 | A different runtime failure outcome |
| `train_0008` | [Actual drawer-opening success](videos/train_0008_native_success.mp4) | Success, reward 1 | Successful example for contrast |

GitHub may offer an MP4 download instead of inline playback. Use the video's **Raw** or **Download** action if necessary. These files are ordinary tracked MP4 files, not Git LFS pointers or links requiring access to the GPU server.

![Primary failure: actual current views and the supplied prompt](videos/test_0000_model_completed.png)

![Native success for contrast](videos/train_0008_native_success.png)

The videos contain the actual recorded agent and wrist RGB above the sparse prompt frames. The sidebar reports predicted state, committed state, active requirement, effect support, threshold, action permission, and native task outcome. Cyan indicates a representative source frame for a predicted state, not pixel attention. Orange indicates the predicted active requirement interval. Predicted `s/g` are not manually annotated physical skills.

The renderer did not repeat the policy rollout. It recomputed only prompt metadata using the same final EMA and required equality with the prompt-encoding hash originally saved by the rollout. See [visualization receipts](videos/visualization_receipt.json).

Trial prefixes `train_` and `test_` refer to the evaluator's initial-state groups. All three examples are evaluation rollouts; a `train_` prefix does not mean a training update was performed. The common result field `role: test` is the evaluator's role and should not replace the initial-state grouping from the trial plan.

## What was actually trained

This is one shared policy trained across the frozen 311-task Chain selection, rather than a drawer-only policy.

| Item | Verified setting or count |
| --- | --- |
| Selected training tasks | 311 |
| Training demonstrations | 20 per task, 6,220 total |
| Validation demonstrations | 1,555, as recorded in preparation |
| Task names containing `wine_bottle` | 164 |
| Task names containing `drawer` | 22 |
| Task names containing `glass`, `cup`, or `mug` | 0 |
| Training scale | Six GPUs, per-rank batch 100, seven complete epochs |
| Initialization contract | Fresh full model; no legacy TS optimizer or EMA |
| Formal candidate | Native reference plus two Verifier interface LayerNorms |
| Supervision | W-CRPA; no privileged training targets |
| Recovery training | False; zero recovery query episodes in preparation |
| Evaluation weights | Fixed final complete-model EMA, checkpoint epoch field 6 |

The task-name groups overlap: a task can mention both the drawer and the wine bottle. A wine-containing chain is not a wine-grasp action at every time step. Zero cup/glass task names does not prove that such objects never occur in camera images. The count does establish that the policy was trained on many wine-bottle manipulation tasks.

Examples in the actual selection include `put_the_wine_bottle_in_front_of_the_stove`, `put_the_wine_bottle_in_the_bowl`, and `put_the_wine_bottle_on_the_cream_cheese`. The complete 311-task list and verified per-task training counts are in [training_and_trial_audit.json](training_and_trial_audit.json).

The intended supervised action relation is:

- Drawer prompt from demonstration A, current observation/history from a different drawer demonstration B, target future actions from B.
- Wine-bottle prompt from demonstration C, current observation/history from a different same-task demonstration D, target future actions from D.

All tasks share model parameters. Therefore, task-specific prompt information must meaningfully influence the action distribution. Training on wine-bottle tasks is normal for this multitask setup and is not sufficient evidence that their presence caused the failure. No class-imbalance causal experiment has been performed here.

The frozen configuration uses two current RGB observations per camera (`agentview_rgb`, `eye_in_hand_rgb`), robot proprioception, executed history, and a behavior demonstration. `task_language` and `goal_image` are ignored by the policy/prompt configuration. The task-name string shown in the video is a label for the human viewer, not a language instruction supplied to the actor.

Action learning retains the native diffusion recipe: 16-action target horizon, 10-dimensional internal action representation, epsilon prediction, 50 diffusion training timesteps and 16 inference steps. The internal action contains position 3, rotation 6, and gripper 1 components. Production execution converts it to the environment's native action representation.

The TS auxiliary loss coefficients recorded in the frozen model configuration are progress 0.1, effect match 0.1, boundary 0.1, locator 0.1, selection 0.001, action invariance 0.05, and requirement consistency 0.05. The main diffusion action loss is computed from the query demonstration's valid future actions. The configuration uses BF16, gradient clipping at 0.3, cosine scheduling and 5% warmup. [optimizer_recipe.json](optimizer_recipe.json) contains the configured optimizer/EMA recipe; its LR is the configuration value, not a measurement of the world-size-scaled effective LR at a particular update.

Training reads prompts using the model's own soft stage probabilities so that deployment admission cannot erase valid offline action supervision. Deployment uses the frozen discrete state/effect control rules. That difference is part of the accepted method; its possible effect on this failure has not been isolated.

## What was checked about pairing and prompt identity

The actual frozen implementation was inspected:

- `canonical_joint_batch.py`, `CanonicalJointBatchAdapter._allowed`, lines 245-280: query and prompt must be distinct episodes of the same permitted task and role.
- `CanonicalJointBatchAdapter.build_batch`, lines 381-426: target action chunks come from each actual query episode through `_actions`; the prompt is loaded separately from `prompt_uid`.
- The third-prompt path, lines 469-506, checks same-task eligibility and distinct sources.
- `structured_training.py`, `JointStructuredDiffusionPolicy.compute_loss`, lines 835-907 in the frozen file: native current observations and predicted soft lookup produce the actor condition; `step.action` supplies normalized diffusion targets under `action_valid & query_valid`.
- `prompt_pair_supervision.py`, `_equivalent_pair_weights`, around lines 438-479: pair roles, actual source identities/hashes, task, role and authorization are checked.

The bounded source excerpts are embedded with original line numbers in [training_and_trial_audit.json](training_and_trial_audit.json). Consult the exact frozen snapshot for the full training function.

All 15,550 equivalent-prompt manifest records were checked by comparing both episode UID task prefixes with the declared task UID. There were zero identity-string mismatches. Of these records, 12,440 are TRAIN and 3,110 are VAL. The manifest's current SHA256 equals the preparation receipt:

`e3c2e176b1952b402652b19399a77919fa5a477f14786480e7e02beb3c97c6fe`.

This is a manifest and caller-source audit, not proof that every batch executed with correct physical contents. It does not rule out mislabeled HDF5 contents, an incorrect action/observation clock mapping, or a later conditioning defect. The raw successful demonstrations have not all been replayed in this audit.

For the primary failure, the actual prompt UID is:

`austinpatel/libero_gen_goal_chain_hdf5::demonstration_data/libero_goal_chain_firststep_view/open_the_middle_drawer_of_the_cabinet_demo.hdf5::demo_0`.

Its source SHA256 is `25a449c4b04d57b454b428db2df92e019d8f8e5e42a11a9a2b22ceb8dc3510ba`.

Its rollout prompt-encoding SHA256 is `d1106d4347af2217cd10e3f30f0250da8e2b271e1121d65fc5462e67f5414942`, exactly reproduced for visualization. Thus no different task UID or different encoded prompt was found in this recorded rollout. The prompt thumbnails make its visual content available for inspection; filename/hash agreement alone is not a semantic correctness certificate.

The blocked example uses the same `demo_0` and encoding hash. The successful example uses drawer `demo_29`, with encoding SHA256 `2cd68e4590486e4d08c01bc921164cdf81aab708f90cd8eedad53d6a549da100`. Different prompts and initial states mean these three examples are illustrative comparisons, not a controlled prompt-swap experiment.

## Primary failure: the recorded decision chain

The primary trial issued and acknowledged 192 environment actions: 12 settling actions and 180 policy actions. LIBERO's maximum reward remained zero. These values come from [the original result](raw/test_0000/result.json).

| Observation index | Locator probability for final state `s1` | Effect support | Committed state | Recorded runtime outcome |
| --- | --- | --- | --- | --- |
| 12 | 0.000277 | 0.129145, ineligible initially | 0 | Active, action allowed |
| 48 | 0.700171 | 0.279301 | 0 | Active |
| 60 | 0.821441 | 0.363248 | 0 | Active |
| 144 | 0.197737 | 0.389770 | 0 | Active |
| 180 | 0.911484 | 0.323382 | 0 | Awaiting progress confirmation |
| 192 | 0.996198 | 0.303882 | 1 | Completed, action disabled |

The fixed completion threshold is 0.2598256171. The complete primary timeline contains 16 decisions, including intermediate reversals of locator preference. All original decision masks, beliefs, history indices, pending counts and action acknowledgments remain in [raw/test_0000/events.jsonl](raw/test_0000/events.jsonl); the compact timeline is also in the audit JSON.

At observation 192, the completion log commits transition 0 with support 0.303882. The runtime status becomes `completed`, active transition becomes null, and further action is disabled. The terminal result is `model_completed` with `native_success: false`. This is a directly observed false completion, rather than an inference from training loss.

The prompt encoder predicts two states and one transition for this drawer prompt, with boundary times approximately 0.30 and 7.15 seconds. Two states for a one-step task do not by themselves establish structural collapse or identify the wrong-action cause. Likewise, locator confidence 0.996 is confidence in the model's learned state representation, not certified physical drawer completion.

The success example is also informative: LIBERO reports actual success after 145 total actions, but its last recorded decision remains committed to state 0 with effect support 0.175728, below the same threshold. Native reward terminates that rollout. This illustrates disagreement in the opposite direction at the last recorded decision; it is not a matched-prompt counterexample or a measured verifier false-negative rate.

## The whole first task, rather than selected videos alone

The retained first task comprises 60 actual trials: 10 TRAIN initial states and 50 TEST initial states.

| Terminal outcome | Count |
| --- | --- |
| Native success | 1 |
| Model completed without native success | 46 |
| Blocked without native success | 12 |
| Budget exhausted without native success | 1 |

Native success was 1/10 on TRAIN initial states and 0/50 on TEST initial states. The full retained [task summary](../parallel_eval/first_task_summary.json) documents these results. This is one task's result, not the overall 321-task evaluation or a recovery-success claim. The bottle behavior has been examined in a selected example; this audit does not count how many of the other 59 trials exhibit the same wrong-object behavior.

## Calibration evidence and its limits

[VAL_runtime_calibration.json](VAL_runtime_calibration.json) is the original frozen receipt, bound to the same final EMA. It uses learned CRPA VAL soft targets, not simulator task predicates or TEST success.

- Effect rows: 943, including 202 positive and 741 negative under the calibration labeling rule.
- Selected effect support threshold: 0.2598256171.
- Weighted effect precision: 0.34414; positive recall: 0.92508; false-positive rate: 0.48460, all against those weak targets.
- Locator admission: minimum probability 0 and maximum normalized entropy 0.5568707585.
- Completion confirmation steps: 2. Retry budget: 0.

The receipt's `deployable` field means the implemented weighted-Youden discrimination criterion passed. It does not mean physically reliable task completion or safe recovery was established. These weak-target statistics must not be relabeled as physical precision/recall. No threshold has been changed to make this example look successful.

The raw calibration arrays remain on the server beside the receipt as `VAL_runtime_calibration_rows.json`, SHA256 `121f7dfdf5121888467bb0ae766c0fe127b5838c3f6b8c96ac2f9bd7d82c0d40`. They are not included in this focused video package.

## Important: analyze the actual frozen source, not a different revision

The run's authoritative source root is:

`/home/guanchenhao/TS_BPP/formal_sources/refscale_v2_4eb3547/run_sources/ts_bpp_W_CRPA_refscaleD_chain311_7epochs_seed0_20261007_6gpu`.

The review branch HEAD before this report was `607e4851351d75c1e307448c7a9cabd63b47fdd6`. An inventory of frozen `implementation/tsbpp/*.py` files found nine differing or absent files compared with that HEAD. These include the adopted native-reference and Verifier-normalization changes. This mismatch does not show the server trained the wrong candidate; preparation and frozen configuration explicitly describe D. It does mean that diagnosing only the current review-tree training source can analyze an older implementation.

Exact, unmodified snapshots of all nine differing files are included under [frozen_source/tsbpp](frozen_source/tsbpp), using `.py.txt` extensions to mark them as evidence rather than executable changes:

- `evidence.py.txt`
- `history_features.py.txt`
- `joint_configuration.py.txt`
- `refscale_diagnostics.py.txt`
- `refscale_protocol.py.txt`
- `structured_factory.py.txt`
- `structured_training.py.txt`
- `training_reference.py.txt`
- `training_support.py.txt`

[frozen_source_inventory.json](frozen_source_inventory.json) records the full inventory, file sizes, frozen hashes and review-HEAD hashes. Other inventoried Python files match that exact review HEAD. When reviewing unchanged files, use the pinned `607e485` revision rather than assuming a later branch version is identical. No snapshot was applied to the implementation tree or the running evaluator.

The remaining key unchanged call sites are `StructuredObsEncoder.encode_prompt`, `score_context`, and `condition_from_scores` in `implementation/tsbpp/structured_obs_encoder.py`; `StageAwarePromptLookup.forward` in `stage_lookup.py`; and the native BPP action decoder called by the structured encoder. Physical source-content and action-clock checks must examine the actual canonical HDF5/manifest, not only task-name strings.

## Hypotheses to investigate; none is established as the initial cause

| Candidate explanation | Current evidence | Missing discriminating check |
| --- | --- | --- |
| Source demo content, task labeling, or causal action indexing is wrong | UID/hash checks and same-task guards pass | Inspect actual source RGB/actions and indexed targets for the drawer demonstrations |
| Structured prompt encoding loses the task/object distinction | A correctly bound drawer prompt accompanies the wrong behavior | Compare correct drawer and real wine-bottle prompt representations under controlled inputs |
| Locator/lookup provides the wrong task information to the actor | High-confidence final-state predictions and false completion are recorded | Trace actual selected tokens, attention bias and actor condition before the first wrong-object motion |
| Diffusion actor relies mainly on the current scene and weakly uses the prompt | Shared scenes and wine-bottle manipulation are present in multitask training | Fix current observation/history and diffusion noise, change only a real same-scene prompt, and compare action distributions |
| Weak effect supervision is not physically task-specific | Native failure can pass completion; weak-target effect precision is low | Evaluate effect discrimination against held-out physical task outcomes without changing training supervision |
| Original BPP shares part of the same difficulty | BPP also performs multitask prompt conditioning | Run the available trained native BPP on matched task, initial state and prompt; no result is claimed here |

Attention weights or an action change under prompt swapping alone do not prove the task is understood. A controlled diagnostic must check whether the direction and outcome become appropriate for each supplied prompt. Also distinguish a policy that ignores the prompt from one that uses an incorrect or lossy prompt representation.

Suggested analysis order is source-content/clock verification, exact prompt-to-action conditioning trace, controlled prompt comparison, then matched native BPP comparison. These are proposed next diagnostics, not experiments already completed by this report. Do not infer that wine-task removal, a new teacher, threshold tuning, extra epochs, or loss reweighting is the required fix before the cause is established.

## Exact artifact locations and provenance

Run directory:

`/data/guanchenhao/ts_bpp/runs/ts_bpp_W_CRPA_refscaleD_chain311_7epochs_seed0_20261007_6gpu`.

Retained task directory:

`<run>/final_evaluation/evaluation/epoch_000006/rank0/seen/fabfffe62f27dbb0`.

The original `trace.hdf5`, `events.jsonl`, `result.json` and task `plan.json` remain there. Only the small original events/results needed for these three examples were copied into this package; camera HDF5 files, datasets and checkpoints were not downloaded. Trace paths, sizes and hashes are recorded in the audit JSON.

Identity receipts:

- Resolved config SHA256: `d6269c1f93ef6b2f2406b53423e3682ac6aaf7eeeae1355e8b471f670d44738d`.
- Final checkpoint SHA256: `455fff6ac21320505d6b31fa275a510d601de8c2e412699c88e740b86562af06`.
- Evaluated complete-model EMA tensor SHA256: `6fa06a7f3c3eee7f42ccfe6d427f20590a25175918c9694db01e29431393d472`.
- Frozen calibration SHA256: `1e3eff5ff919f1a6d8e4755bb35a2f21899acb5f6b984e9ef6ea3b9352f370cf`.

These model/checkpoint identities are carried from the existing verified final-evaluation receipts; this collection rechecks the small config, manifest, source, video and event artifacts rather than loading or hashing the large checkpoint again.

[artifact_manifest.json](artifact_manifest.json) lists package bytes and hashes. [package_verification.json](package_verification.json) records the actual hash comparisons performed before publication.

## Requested response from the reviewing AI

Please separate directly established defects from plausible hypotheses. Use the video and original event timeline to locate the earliest wrong-object behavior, then identify which exact source path could cause it. Treat false completion as a separate demonstrated failure. State whether any proposed change is an engineering correction or a change to the learned target, architecture, or runtime method. If the available artifacts cannot distinguish hypotheses, specify the smallest controlled check and its expected contrasting outcomes instead of declaring a root cause from dataset counts or low training loss.
