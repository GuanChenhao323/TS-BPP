# TS-BPP takeover: implementation audit and research decision memo

Date: 2026-10-02. Scope: LIBERO / LIBERO-Gen only.
Author: Codex takeover audit. Evidence status: source inspection, existing experiment receipts, and a new remote CPU test run. No model code, dataset, checkpoint, scientific configuration, or training job was changed.

## 1. Decision

The handover contains substantial engineering implementation, but it does not contain a completed, trained, evaluated TS-BPP method. Most architectural modules exist. The principal blockers are trustworthy semantic supervision, online quality/current-condition checks, compatible requirement/effect sampling, joint training orchestration, and a real LIBERO structured runner.

The present real-data joint smoke check is deliberately an unknown-supervision check. It cannot establish that the proposed evidence, locator, verifier, history, or stage lookup learn their intended functions. Starting formal TS training from this state would measure a different, incomplete method.

The research objective is to learn necessary requirements separately from incidental execution paths, then use observed effects to locate progress and restore currently missing conditions. Final task success is the primary outcome. Better fitting loss, correct tensor shapes, or successful expert replay are not task-performance evidence.

## 2. Version and evidence anchors

| Item | Verified identity / location |
|---|---|
| TS source root | /home/guanchenhao/TS_BPP; not a Git checkout |
| BPP root and commit | /home/guanchenhao/BPP; ec29e62dde999ac3423df7d99a773c1dd28b480e |
| BPP working-tree differences | behavior_prompting/train_network/workspace/train_policy_workspace.py modified; environment.cuda128.yml untracked. Resume hooks are real changes; do not describe the checkout as byte-identical upstream. Completed runs preserve frozen run_sources. |
| VGGT reference | /home/guanchenhao/TS_BPP/references/vggt; recorded pin a288dd0f14786c93483e45524328726ab7b1b4ce, source snapshot without .git |
| Method document | /home/guanchenhao/log/references/TS_BPP_Method_Theory_Implementation.md; SHA256 06555de12c15c361c3baa1342dd31713d6771fc437ac5bd52f72994a836115ce |
| Experiment document | /home/guanchenhao/log/references/TS_BPP_Experiment_Execution_Playbook.md; SHA256 d0ccaaaaee1ae68bb3a2fcd82a69954bac31302d2f45f7f6efc853fe9081e98a |
| Latest handover | /home/guanchenhao/log/2026-10-02/TAKEOVER.md; /home/guanchenhao/log/2026-10-02/1327_final_handoff.md; /home/guanchenhao/log/2026-10-02/1317_handoff_progress.md |
| Runtime | /data/guanchenhao/envs/bpp-cu128/bin/python; Python 3.10.20, Torch 2.8.0+cu128; existing A100 smoke receipts |
| Data/output | /data/guanchenhao/ts_bpp; inherited ceiling 200,000,000,000 bytes and at most six physical GPUs |
| New takeover plan | /home/guanchenhao/log/2026-10-02/133723_codex_takeover_plan.md |

The canonical handover covers 495 task files: 475 training-domain tasks with 20 train and 5 val demonstrations per task, plus 20 TEST tasks with 50 demonstrations each. This means 9,500 train, 2,375 val, and 1,000 test demonstrations. Older 442/446-task snapshots are earlier acquisition snapshots, not the final current inventory.

Reading scope: the two design documents and TS core prompt, evidence, runtime, training, supervision, dataset, clock, and runner integration paths were inspected. Native BPP encoder/policy/workspace/sampling/runner interfaces and relevant generation predicates were checked. This is not a claim that every line of all upstream BPP/VGGT dependencies has been read or that third-party simulator behavior has been independently validated.

## 3. What official BPP does, and what W would add

[BPP, Section 3.3](https://arxiv.org/html/2606.30457v1) trains a policy using one demonstration as the prompt and query actions from other demonstrations of the same task. The supervision is demonstrated actions through behavior cloning; it does not require dense prompt/query stage correspondence or per-window effect-completion labels.

The [official repository](https://github.com/real-stanford/behavior_prompting) uses simulator state and scripted checks in procedural data generation. That is a source of successful demonstrations. It does not make dense generator phase, contact state, or success predicates an input to the deployed BPP policy. The generation and policy-supervision contracts must be kept separate.

Concrete local anchors:

- /home/guanchenhao/BPP/behavior_prompting/train_network/policy/diffusion_unet_policy.py: native noisy-action prediction and original noise target.
- /home/guanchenhao/BPP/behavior_prompting/train_network/env_runner/libero_image_runner.py:703-716: predict_action, 10-D policy action to 7-D simulator conversion, execute the first 12 actions, then collect the next observations.
- /home/guanchenhao/BPP/behavior_prompting/train_network/scripts/libero/generate_demonstrations.py:255 stage_to_predicate; :495 check_object_grasped; :775 check_predicate_success. These are privileged generation checks, not observational completion labels.
- Method document M17.3, lines 1044-1046: Chain ordering comes from independent task configuration; final BDDL predicates alone do not encode the process order.

W means extra training targets inferred from observations rather than privileged simulator state. It is a proposed TS supervision route, not a mandatory component inherited from BPP. Image-window correspondence, observed state change, and satisfaction of a particular requirement are different facts. A similarity matcher cannot automatically supply all three.

Method M0.4 A03 explicitly keeps privileged supervision as a separately identified diagnostic unless the user approves a mainline change. This audit does not change that decision or rename simulator labels as weak observations.

## 4. Implemented correctly within the inspected engineering contract

These judgments concern implementation mechanics. They are not claims of learned semantic correctness.

| Requirement | Source and symbol | Finding / limit |
|---|---|---|
| Shared native visual backbone; local multimodal prompt tokens | /home/guanchenhao/TS_BPP/implementation/tsbpp/prompt_tokenizer.py:55 LocalPromptTokenizer; :129-161 regional visual extraction | Native visual parameters are shared; 4x4 regions plus CLS for each camera; action/proprio and explicit modality/time/source identity. Actual invalid tokens are removed. Independent terminal observation has no invented action. |
| Local content separate from global selection context | /home/guanchenhao/TS_BPP/implementation/tsbpp/selection.py:13 AlternatingChunkGlobalEncoder; :39-54 payload path | Two local blocks and three chunk/global pairs. Global context controls selection rather than replacing local content values. Learned selection quality remains untested. |
| VGGT component reuse | /home/guanchenhao/TS_BPP/implementation/tsbpp/selection.py:26-29; /home/guanchenhao/TS_BPP/references/vggt | Uses official-style Block/Attention/MLP/LayerScale/DropPath with LayerScale initialization 0.01. This is architecture reuse, not pretrained geometry inference. No requirement to load the entire VGGT geometry model. |
| Explicit selection | /home/guanchenhao/TS_BPP/implementation/tsbpp/selection.py:57 hard_concrete; :74 ContextEvidenceSelector; :90 selection_loss | Hard-concrete gates, expected L0 penalty, modality balancing and coverage terms exist. Unsupported/all-off evidence remains invalid. |
| Predicted, prompt-local ordered structure | /home/guanchenhao/TS_BPP/implementation/tsbpp/prompt_structure.py:35 predicted_boundaries; :80 OrderedPromptStructureEncoder | Variable local structure and ordered interaction queries; same learned boundary rule in train/inference; no global stage-ID lookup table. Discrete boundary extraction is detached, so boundary supervision is essential. |
| Causal execution features, state and effect heads | /home/guanchenhao/TS_BPP/implementation/tsbpp/history_features.py:12 NativeHistoryFeatures; /home/guanchenhao/TS_BPP/implementation/tsbpp/evidence.py:36 ExecutionEvidenceEncoder; :82 PromptStateLocator; :103 PromptEffectVerifier | Executed action/proprio/current visual features, two history layers, four evidence queries, separate state readout, prompt-local locator and requirement-conditioned effect comparison are present. |
| Mixed precision verifier correction | /home/guanchenhao/TS_BPP/implementation/tsbpp/evidence.py:136 | Values are explicitly cast to the scatter target dtype. Existing CUDA v1 failed; v2 passed after this fix. Do not report the old failure as still unfixed. |
| Stage-aware native decoder lookup | /home/guanchenhao/TS_BPP/implementation/tsbpp/stage_lookup.py:20 build_stage_bias; :69 StageAwarePromptLookup | B*heads attention mask, log-beta bias on interaction tokens, neutral states/sinks, padding exclusion, actor stop-gradient on beta, and zero lookup on blocked rows. Synthetic CPU and existing CUDA numerical checks support this contract. |
| Completion, state belief and next interaction kept separate | /home/guanchenhao/TS_BPP/implementation/tsbpp/belief.py:48-72; /home/guanchenhao/TS_BPP/implementation/tsbpp/structured_runtime.py | Independent per-environment state, two fresh confirmations, consumed-window bookkeeping, attempt ownership, uncertainty and retry budgets, and rollback guards exist. Actual online producers for those guards are still missing. |
| Native action decoder preserved | /home/guanchenhao/TS_BPP/implementation/tsbpp/structured_obs_encoder.py:413 StructuredDiffusionPolicy; /home/guanchenhao/TS_BPP/implementation/tsbpp/structured_training.py:143 diffusion_prediction | Original UNet/scheduler path and noise target; LIBERO condition width 15360, horizon 16, execution horizon 12, action dimension 10. Native perturbation convention preserved. |
| Explicit masks and loss-only supervision | /home/guanchenhao/TS_BPP/implementation/tsbpp/losses.py; /home/guanchenhao/TS_BPP/implementation/tsbpp/structured_supervision.py:38 TrustedWindowSupervision; :171 _provenance; :279 map_supervision | Unknown labels receive zero weight; labels/provenance are not forward inputs; dynamic predicted nodes map to temporal windows rather than oracle stage numbers. Zero-confidence/future/mismatched source cases are guarded. |
| Real HDF5 and causal data plumbing | /home/guanchenhao/TS_BPP/implementation/tsbpp/hdf5_replay.py:231 Hdf5ReplayView; /home/guanchenhao/TS_BPP/implementation/tsbpp/canonical_libero_dataset.py; /home/guanchenhao/TS_BPP/implementation/tsbpp/causal_replay.py; /home/guanchenhao/TS_BPP/implementation/tsbpp/causal_history.py | Lazy bounded HDF5 handles, native preprocessing, distinct prompt/query episodes, train-only normalization, explicit reviewed post-action clock adaptation, future exclusion and reset-aware masks. Macroscopic source-time assumptions are not per-frame semantic validation. |
| Actual native action chunks in U=4 batches | /home/guanchenhao/TS_BPP/implementation/tsbpp/structured_batching.py:163 collate_causal_unroll; /home/guanchenhao/TS_BPP/implementation/tsbpp/canonical_joint_batch.py:87 CanonicalJointBatchAdapter | Full action chunks, explicit raw source indices, distinct episode ownership, genuine endpoint and separated execution/imitation validity. |
| TEST source role separation | /home/guanchenhao/TS_BPP/implementation/tsbpp/causal_eval_replay.py | Separate eval-only contracts, source checks and forbidden training use. No evidence that TEST labels were inserted into the new policy. |
| Native epoch resume mechanics | /home/guanchenhao/TS_BPP/implementation/tsbpp/epoch_resume.py | Optimizer/scheduler/EMA/RNG and immutable epoch identity checks are implemented for completed native runs. This does not validate a TS joint workspace that does not yet exist. |

## 5. Partially implemented

| Item | Exact evidence | What remains |
|---|---|---|
| Weak observation correspondence | /home/guanchenhao/TS_BPP/implementation/tsbpp/weak_alignment.py:269 align_pair; :326 bootstrap_group | Frozen before/change/after features, monotone one-to-one matching with drops and third-realization filtering exist. No validated observation-only boundary/state/effect label production. |
| Trusted sidecar consumption | /home/guanchenhao/TS_BPP/implementation/tsbpp/structured_supervision.py:279 map_supervision | Loss consumer and provenance registry exist. Producer, source qualification, semantic approval and task-wide quality measurements are missing. |
| Joint losses | /home/guanchenhao/TS_BPP/implementation/tsbpp/structured_training.py:294 compute_loss; :377-407 | Action, match, boundary, locator and selection loss plumbing exists. Current real batch has no trusted auxiliary labels. |
| Path consistency | /home/guanchenhao/TS_BPP/implementation/tsbpp/structured_training.py:175 invariance_loss | Shared query/noise/timestep helper exists. compute_loss:404-405 explicitly sets invariance to zero; reviewed compatible-pair batch integration is absent. It is optional in the design, but cannot be claimed as an executed feature. |
| Structured inference entry | /home/guanchenhao/TS_BPP/implementation/tsbpp/structured_inference.py:43 online_step | Score/update/lookup/actor entry exists. No real vector-environment runner calls it. |
| Observation quality | /home/guanchenhao/TS_BPP/implementation/tsbpp/canonical_joint_batch.py:54 CausalQualityInput; :64 ReviewedQueryQuality; :288 default unknown output | Typed provider interface exists. The real semantic quality/observability provider does not. |
| Sparse state evidence | /home/guanchenhao/TS_BPP/implementation/tsbpp/state_evidence_windows.py; /home/guanchenhao/TS_BPP/implementation/tsbpp/prompt_structure.py | Fixed-window and nearest-observed alternatives exist. The nearest alternative changes support and cannot prove that each fine interaction is visible at native 1Hz. |
| Recovery collection | /home/guanchenhao/TS_BPP/tools/collect_libero_recovery.py:398-419; :645-656 audit callback | Continuous failure/retry recording and physical audit predicates exist. A successful continuous recovery demonstration has not been delivered. |
| Logging and visual materials | /data/guanchenhao/ts_bpp/audit; /home/guanchenhao/log/2026-10-02 | Strong provenance/engineering/failure records exist. Full training/evaluation logging for a deployed TS policy does not. |

## 6. Missing

1. An observational event proposal and sustained-state qualification pipeline producing boundary targets, soft state correspondence, completed/not-completed requirement labels, compatibility labels and explicit unknown masks. Generic CLIP window descriptors alone are insufficient evidence.
2. The two required verifier sampling directions: fixed requirement with different valid paths versus genuinely incomplete effects; fixed observed effect with compatible versus incompatible requirements. Cross-task identity alone must not label all pairs negative.
3. Positive/negative confidence normalization and balanced sampling in a real semantic dataset, including partial completion, wrong object/destination/order, and failed attempts.
4. A real online current-condition check for rollback, recoverability, and observability. online_step:166 defaults missing condition support to false; :168 defaults recoverable to true. Runtime tests passing with supplied booleans do not implement their production.
5. A TS joint workspace/config/launcher with the full model target, adapter, approved sidecars, real quality checks, optimizer/EMA/checkpoint/reload validation and fixed input/budget protocol.
6. A LIBERO structured environment runner handling per-environment histories, reset/done masks, action conversion/execution, uncertainty behavior, prompts, reinitialization and supported recovery. Native runner invokes predict_action directly; no real caller of online_step was found in tools.
7. Calibration data and fixed thresholds for locator/effect/unknown/current-condition decisions; the real smoke is explicitly uncalibrated.
8. Full E5 quality validation: at least 30 training-domain LIBERO tasks, at least 100 directed pairs per specified class, >=95% high-confidence correspondence precision, >=95% positive-completion precision, >=50% coverage, and task-family coverage. No receipt passes these gates.
9. Successful failure -> correction -> success continuous trajectories with imitation-valid correction masks and the same correction data available to matched BPP controls.
10. Formal TS results, three-seed uncertainty, stage/localization/effect/recovery/order metrics, task-diversity curves, and ablations of the actual trained method.
11. The remote test helper /home/guanchenhao/TS_BPP/implementation/tests/test_structured_obs_encoder.py. Two delivered test modules import it, but it is absent from the entire TS source tree.

## 7. Incorrect, deviating, or liable to misrepresentation

### 7.1 Training wiring uses a prohibited global monkey patch

/home/guanchenhao/TS_BPP/implementation/tsbpp/cross_episode_workspace.py:23-36 replaces native_workspace.BatchedByTaskDataset and restores it afterward. A lock does not turn this into a clean explicit dependency interface. It conflicts with the user's prohibition on compatibility/patch implementation.

The file calls the native workspace unmodified, while /home/guanchenhao/BPP/behavior_prompting/train_network/workspace/train_policy_workspace.py actually contains resume hooks. This is a provenance-description deviation. Completed native results should retain their frozen source receipts; a future workspace should use an explicit batching interface.

### 7.2 Drop-DTW terminology must be precise

weak_alignment.py:133 monotone_match is a monotone one-to-one matcher with drops. Re-solving cost.T in align_pair:271-273 is a consistency check using the same evidence, not an independent semantic confirmation. [Drop-DTW](https://papers.nips.cc/paper/2021/hash/729c68884bd359ade15d5f163166738a-Abstract.html) supports alignment with different matching semantics, including one-to-many matching. The current code is a candidate inspired by dropping; it should not be represented as an exact implementation or as proof of effect truth.

### 7.3 Passing a loss computation cannot mean the new modules are learning

structured_training.py:349-363 intentionally retains valid offline BC targets when online lookup is blocked; this matches method M11.1. Removing those valid targets would also be wrong. However, treating that total loss as a full-method training acceptance criterion would be incorrect. The real report demonstrates exactly this distinction.

### 7.4 Labels and source-time contracts have narrower evidence than their names might suggest

source_stratum_contract.py explicitly generalizes a reviewed ordering assumption across a source stratum. That is not per-UID RGB time validation, success verification, event localization, or semantic label review. Similarly, success qualification of a full demonstration does not certify that every local change is necessary.

### 7.5 Earlier test pass receipts are not current remote reproducibility

Some older receipts refer to another machine's checkout, including /home/suat_wxb/Desktop/umi. A new remote discovery run actually fails on missing imports. Neither issue should be concealed by reporting only the passing subset.

## 8. Risky or untested

- Sparse observability: native prompt images are 1Hz while boundary proposals operate on 20Hz actions. Default fixed +/-0.1-second state windows can be unsupported. Nearest-observed support is limited and can reuse frames; it must remain explicit. The existing ten-prompt random-weight structural check produced zero internal boundaries, so it provides no intermediate-stage granularity evidence.
- Query cadence: CanonicalJointBatchAdapter defaults query_stride=1, or 0.05 seconds at 20Hz. Native execution replans after 12 actions, or approximately 0.6 seconds. No formal TS protocol has resolved this difference. Match actual inference cadence in the joint unroll, or explicitly preregister and match a different control cadence in every comparator.
- Effective training budget: U=4 supplies multiple query chunks per update. Equal epochs alone do not equal equal action targets, updates, or compute. Record all three and keep the scientific comparisons separate.
- Attempt freshness: the runtime ledger rejects stale/duplicate windows, but the evidence encoder can still see a short history and attempt reference. Whether old attempt content influences a new completion score remains a required physical counterexample test; this audit does not establish a currently observed failure.
- Selectivity: low gate cost does not establish removal of incidental path information. Selected positions/context can still carry task information. Evaluate functional positives and wrong-requirement negatives rather than attention pictures alone.
- Bootstrap diversity: three UIDs/scales do not establish three independent realizations. Motion fingerprints/source diversity and third-source support need measurement.
- Short effects, occlusion and wrong object roles: generic CLS and coarse regional features can miss small stove transitions or confuse state-compatible appearances. Exact feature-model upgrades must be chosen after a fixed semantic pilot, not from advertised model rankings.
- Runtime prompt binding and cache invalidation: encoder cache keys include normalization/model/token-budget identity, while the runtime binding is narrower. Explicit prompt/model/normalizer changes and environment resets need an end-to-end invalidation test.
- Maximum-resource assumptions: 2x4 short-prompt forward/backward memory cannot be extrapolated to original full training batches/longest prompts/optimizer/EMA. Full model has 636,009,634 parameters.
- Parameter accounting and resume: registration looks correct in source; actual full optimizer steps, EMA updates, structured checkpoint round trip, DDP ownership and resumed equivalence are not established.
- Process compliance: endpoint success alone does not prove Chain order. Do not silently repair wrong-order tasks into same-task positives.
- Recovery controls: simulator predicates used to collect or evaluate correction data can be legitimate privileged references, but passing them into the live model would change the input setting.

## 9. Exact experiment evidence

### 9.1 Native controls

| Run | Evidence | Result |
|---|---|---|
| Native BPP R1 Combination, 164 training tasks, seed0, 13 epochs | /data/guanchenhao/ts_bpp/runs/bpp_r1_combination164_13epochs_seed0_20261001; /data/guanchenhao/ts_bpp/audit/formal_combination_eval_20261001_v1/result.json | 303/500 = 60.6%; selected zero-based epoch12 by fixed validation |
| Native BPP R1 Chain, 311 training tasks, seed0, 7 epochs | /data/guanchenhao/ts_bpp/runs/bpp_r1_chain311_7epochs_seed0_20261001; /data/guanchenhao/ts_bpp/audit/formal_chain_eval_20261002_v1/result.json | 380/500 = 76.0%; selected zero-based epoch5 by fixed validation; all seven epochs completed |
| Author checkpoint references | /data/guanchenhao/ts_bpp/models/author_libero_gen | Different seed/budget/protocol. Existing reference rates are not a controlled TS comparison. |

Both formal native eval reports say completed_evaluation, preserve the normalizer, and contain strict load/config/source receipts. They do not contain a trained TS policy.

### 9.2 Full-size TS engineering check

/data/guanchenhao/ts_bpp/audit/joint_real_batch_cuda_20261002_v1/report.json preserves the original scatter dtype failure.
/data/guanchenhao/ts_bpp/audit/joint_real_batch_cuda_20261002_v2/report.json says passed_unknown_supervision_engineering_batch, optimizer_steps=0, epochs_run=0, formal_ready=false and trained_actor_weights_loaded=false.

The batch is B=2, U=4, history=8, horizon=16, condition_dim=15360, 78 prompt actions, four prompt observation chunks and independent terminal observation. It loads only a baseline normalizer; the actor/new heads are not a trained TS checkpoint.

Loss: action 1.0959088802337646, selection 0.87890625, total 1.0967878103256226; match/boundary/locator/invariance are zero. All 128 valid BC targets have inactive prompt lookup.

Gradient evidence:

| Group | Nonzero gradient tensors |
|---|---:|
| Current encoder | 308/308 |
| Tokenizer | 18/18 |
| Structure encoder | 118/165 |
| UNet | 148/148 |
| Execution evidence encoder | 0/43 |
| Locator | 0/6 |
| Verifier | 0/40 |
| History projection | 0/9 |
| Stage lookup | 0/108; no gradients allocated |
| Query positions and attention sinks | no gradients allocated |

This is expected for its explicitly unknown/blocked setting, but it fails full-method acceptance. Existing /data/guanchenhao/ts_bpp/audit/stage_cuda_dtype_probe_20261002_v1.json supports active synthetic stage-lookup numerical behavior only.

### 9.3 Observation features and recovery

- /data/guanchenhao/ts_bpp/audit/weak_stove_three_demo_features_cpu_20261001 and /data/guanchenhao/ts_bpp/audit/weak_stove_three_demo_patchgrid_cpu_20261001 contain finite features from three selected stove demonstrations. Visibility/qualification is unreviewed, success evidence absent, no trustworthy effect labels generated. The one-demo three-scale smoke is not three realizations.
- /home/guanchenhao/TS_BPP/research/weak_supervision_next_evidence_20261001.md already documents the distinction between correspondence and completion and the missing source-review interface.
- /data/guanchenhao/ts_bpp/audit/recovery_transport_drop_trial_20261001T110620Z/trial_004/manifest.json, audit.hdf5 and events.jsonl preserve a genuine continuous transport-drop trial: 453 actions/454 observations, retry_grasp_controller_failed, stable goal false, no approved weak labels.
- /data/guanchenhao/ts_bpp/audit/recovery_transport_drop_trial_20261001T110620Z/postflight_independent_20261001T112608Z/validation.json provides an independent continuity/time check. Existing contact_goal_curves.png and camera reviews visualize failure; they do not show successful recovery.

### 9.4 New remote CPU verification

The current remote Python ran unittest discovery over /home/guanchenhao/TS_BPP/implementation/tests with GPUs hidden and bytecode disabled. Result: 207 discovery entries, 205 passing tests and two import errors, 13.782 seconds, exit1.

The failed modules are test_structured_training.py:22 and test_structured_inference.py:12. Both raise ModuleNotFoundError for test_structured_obs_encoder. No substitute helper was fabricated, no import exception wrapper added, and no dependency package installed.

The captured test output is stored alongside this memo as 1358_codex_remote_test_discovery.log. Its displayed capture was truncated in the middle; the summary and both failure traces were retained. This is a failed full-suite run, not a 207-test pass.

## 10. Research insight and novelty boundary

### 10.1 The insight to test

An execution path is incidental only relative to a specified requirement and the current feasibility conditions. The method should be invariant to a different successful realization of that requirement while remaining sensitive to a missing effect, wrong object role, wrong destination, or violated required order.

This is conditional invariance, not indiscriminate prompt compression. A demonstration's grasp/path information can remain useful for action generation. Requirement/path separation does not justify deleting every pose, contact, or approach detail.

Three quantities must be distinguishable:

1. An event happened: grasp was achieved during this attempt.
2. A condition holds now: the object is still held.
3. The required process remains: which obligations are still unsatisfied, with order preserved.

A drop makes item2 false without rewriting the history of item1. Restoring holding should not erase an unrelated earlier process achievement. Conversely, an earlier grasp event cannot authorize placement when the object is currently on the table.

The proposed shared interaction representation must serve both action selection and effect checking. Otherwise a generic progress monitor can look good while the actor still imitates incidental paths. Its success must be demonstrated by changing paths and changing requirements independently.

### 10.2 Identifiability limit

A single successful demonstration does not uniquely reveal which of its details are necessary. If two requirements produce indistinguishable available observations/history, no observation-only verifier can reliably distinguish them. If training contains only one approach and no contrasting conditions, path independence is underdetermined.

Therefore, the data design is part of the method:

- Same requirement, varied successful path: the verifier should accept both, and the policy on the same current query should preserve the requirement.
- Similar motion but effect absent: reject completion.
- Same observed effect, changed requirement/object role/order: accept only the compatible requirement.
- Same event history, changed current condition: select the appropriate restoration behavior.
- Similar terminal scene, changed mandatory process: retain the process difference.

These are matched causal tests, not extra module names. They must avoid changing several factors at once and must remain observable from the declared model inputs.

### 10.3 What prior work already occupies

| Primary source | Established mechanism relevant here | Consequence for our claim |
|---|---|---|
| [BPP](https://arxiv.org/html/2606.30457v1) | Cross-demonstration prompt-conditioned action learning | Cannot claim that cross-demo sampling or basic path generalization is new. Explicit consistency is an optional strengthening, not the principal novelty. |
| [IMOP](https://arxiv.org/html/2405.13178v1), ICRA 2024-era work | Invariant region matching, correspondence-based pose transfer and a state-routing network; training uses segmentation/keyframe assumptions | Neither invariant matching nor demonstration state routing is new by itself. Our proposed distinction concerns prompt-specific effect satisfaction and condition restoration with the native BPP input/decoder setting. |
| [RHyME](https://arxiv.org/pdf/2409.06615), ICRA 2025 | Handles execution mismatch through sequence-level retrieval, optimal transport and hybrid imitation | Avoid claiming the first ability to depart from a demonstrated execution path. Need tests beyond alignment/retrieval quality. |
| [Sentinel](https://proceedings.mlr.press/v270/agia25a.html), CoRL 2024 | Runtime failure monitoring combining different failure signals | Failure monitoring alone is occupied. Our actor must actually use requirement/effect evidence and improve task execution. |
| [CARE](https://arxiv.org/html/2609.24118v1), September 2026 preprint | Stage-based monitoring and corrective data, with task decomposition/geometric monitoring and oracle corrections | Recovery, stage checks, and corrective-data augmentation alone are occupied. Compare supervision, inference information, data, and correction budgets explicitly. |
| [Towards Neuro-Symbolic Procedural Reasoning](https://arxiv.org/html/2609.05369v1), September 2026 preprint | Explicit task graph, preconditions, append-only event memory and visual transitions; full pipeline remains future evaluation in that paper | Event memory versus current preconditions is a useful distinction, but is not itself new. Candidate novelty must involve learning prompt-local requirements/effects and controlled transfer into action selection. |
| [Foresight](https://arxiv.org/html/2606.23085v1), June 2026 preprint | Predictive latent failure monitoring with final-success supervision | Prediction/monitoring and prompt-conditioned effect verification have different supervision contracts. Need a fair matched-information diagnostic. |
| [TeV](https://arxiv.org/html/2609.39038v1), September 2026 preprint | Temporal candidate-action verification and action guidance | A verifier head alone is insufficient novelty; verification of an action candidate is not automatically verification of a demonstrated requirement's observed effect. |

This is a primary-source overlap assessment, not an exhaustive novelty certificate or a promise of CVPR acceptance. Recent preprints are not automatically established best methods. RoboMonitor was screened from its abstract, not audited to the same depth. A CVPR2024 activity-progress alignment paper could not be fully retrieved and is not represented here as fully read.

The defensible candidate contribution is a learned, prompt-local requirement representation shared by execution and effect checking, with conditional path invariance, explicit current-condition restoration, and controlled causal evidence that this combination improves task success and task-diversity efficiency. Each clause still needs experimental support.

## 11. Execution sequence and failure decisions

### Phase A: Source/data handover acceptance

Freeze a small manifest of the inspected source/doc/config/receipt hashes. Resolve the missing test helper from its real provenance; do not invent an equivalent fixture and call it the delivered test. Keep native baseline receipts immutable. Replace the global workspace symbol injection through an explicit interface when implementation begins.

Acceptance: imports succeed; current remote checks reproducible; no hidden new data/input/teacher; baseline results attributable to their original source snapshots.

### Phase B: Fixed semantic feasibility pilot

Start with existing three TRAIN stove demos and the retained transport-drop trial, then extend to plate, cream-cheese and Combination families with the same preregistered rules. Use observation-only before/change/after evidence with explicit object/role and visibility qualifications. Independent human or simulator references evaluate quality; they are not quietly promoted to W training labels.

Visual deliverables: paired camera windows with raw source times, before/change/after evidence, accepted/rejected/unknown matches, and separate event-history/current-condition curves. Preserve counterexamples and difficult tasks.

Acceptance: establish whether the chosen observed features can distinguish effect occurrence and condition loss at all. Then complete the full E5 30-task/pair-count/precision/coverage gates. Three easy demos do not replace E5.

If the requirements are unobservable, record the failure and keep the task. Do not set unknown quality to one, change thresholds using TEST, introduce privileged input, or delete hard tasks. A different supervision route would be a separate scientific decision requiring the user's review under M0.4 A03.

### Phase C: Full training and control-chain integration

Complete compatible-pair sampling, auxiliary sidecar generation, the joint workspace, real quality/current-condition providers, and the LIBERO structured runner. Preserve all specified modules, full model capacity, the native diffusion decoder and actual clock/role masks.

Inspect valid-label counts and nonzero gradients per required branch. Validate nonzero optimizer updates, EMA change, strict checkpoint/reload, causal U=4 decisions, per-environment reset isolation and maximum real prompt/batch resource use. Do not force the stage gate open merely to make gradients pass.

Visual deliverables: effective supervision and unknown rates per task, each loss and module gradient, selected evidence/support windows, predicted stages versus independent reference, and two-camera synchronized closed-loop traces.

If auxiliary labels are valid but lookup remains blocked, diagnose calibration/observability and demonstrate the fix on the same preregistered inputs. Lower total BC loss alone does not pass this phase.

### Phase D: Falsifiable mechanism experiments

Run four controlled comparisons before the large performance table:

1. Requirement-equivalent prompt changes on the same current query, with feasible alternative paths.
2. Wrong-requirement/object/order negatives with similar motion or endpoint.
3. Grasp-event versus holding-condition loss, with actual continuous drop and restoration.
4. Equal endpoint with required process/order differences.

Use native BPP, BPP with identical added correction data, and BPP with identical extra history/terminal observations as appropriate controls. Ablate learned structure/selection, verifier/state feedback, and optional invariance separately; keep these as declared experiments rather than unannounced reduced methods.

Visual deliverables: effect calibration/reliability, false advance versus recall, state localization timeline, action outcomes and restoration latency. A detector improvement without improved downstream decisions limits the claim to perception.

### Phase E: Formal LIBERO results

Retain Combination13 / Chain7 full epochs where required, but also match effective action targets, updates, training data and compute; U=4 cannot be ignored. Use three seeds, fixed validation checkpoint selection, independent TEST rollouts, task-family breakdown, bootstrap uncertainty and task-diversity learning curves. Report false advance, unknown/reject, required-order compliance, recovery success/latency, compute/memory and wall-time.

If the full method does not beat matched controls, publish the actual negative result in the log and identify whether the limiting factor is supervision, perception, control integration or the hypothesis itself. Do not change the benchmark, quietly remove modules, or replace the method with a fallback and keep the original claim.

## 12. Cleanup receipt and preserved artifacts

Executed cleanup: twelve verified regenerable cache files under /data/guanchenhao/ts_bpp/tmp, totaling 1,258,628 bytes. The directory was checked empty afterward.

Receipt: /home/guanchenhao/log/2026-10-02/1355_codex_cache_cleanup_receipt.json. It records every absolute path, byte count, SHA256, removal reason and verified final state. The targets were confined to that explicitly checked root.

Retained:

- All canonical datasets and published source manifests.
- Unique author, native-control and smoke checkpoints. The 6,913,800,526-byte engineering-smoke checkpoint is a unique artifact, not a proven duplicate; it has not been silently deleted.
- Full native training state and frozen source/config receipts.
- Continuous failed recovery trials and their audit/visual evidence.
- /home/guanchenhao/TS_BPP/source_protocol_staging_20261001, because its files are referenced by provenance despite the staging name.
- Watcher stop markers; the stopped watcher was not restarted.
- Failed test/CUDA receipts and independent evaluations.

No model/source edits, formal GPU experiments, dependency installation, dataset/model downloads, or bulk remote-to-local copies were performed. This memo is a small authored handover artifact, with a local copy for user review.

## 13. Configuration anchors for the next implementation

Existing native evaluation configs:
- /data/guanchenhao/ts_bpp/audit/formal_combination_eval_20261001_v1/checkpoint_config.yaml
- /data/guanchenhao/ts_bpp/audit/formal_chain_eval_20261002_v1/checkpoint_config.yaml

Existing run configs and source snapshots live inside the corresponding /data/guanchenhao/ts_bpp/runs/bpp_r1_* directories. They are controls, not TS joint configs. No TS formal configs directory or deployed full joint-training launcher was found.

Method defaults to preserve and explicitly record:
- Local/core embedding 768; eight heads; two local blocks and three chunk/global pairs; LayerScale 0.01.
- Two-camera regional tokens plus CLS, 20Hz action tokens, native 1Hz prompt image sampling, genuine independent endpoint.
- Eight ordered interaction queries; two interaction cross-attention layers.
- Causal recent history of up to eight frames / two seconds plus an attempt reference; two evidence layers and four evidence queries.
- Loss weights: action1, match0.1, boundary0.1, locator0.1, selection0.001, optional invariance0.05. Current invariance helper is not integrated.
- Native UNet down dimensions 256/512/1024, diffusion step embedding128, groups8, kernel5, native FiLM condition15360.
- Action horizon16; execute12; training diffusion schedule50; inference16; input perturbation0.1 with the original noise target.
- Runtime thresholds must be calibrated from permitted data. The v2 engineering runtime settings (quality1, locator probability1, entropy0, completion1, retry0) deliberately block uncertain rows and are not trained deployment calibration.
- Normalization must remain train-only, source/version identified, and applied once. LR world-size scaling must occur exactly once.
- Variable prompt/state/interaction lengths and supported evidence must remain actual lengths; no oracle node count or stage-ID table.

The independent-terminal and extra-history information available to TS must be disclosed and matched in input-control experiments. Native baseline reports explicitly do not add the terminal to the native prompt.
