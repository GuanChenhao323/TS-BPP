# Independent review request: TS-BPP(P-I) effect learning and runtime failure

Evidence cutoff: 2026-10-05 09:38 Asia/Shanghai. This is an issue statement for independent scientific and implementation review, not an approved method change. No training/model/runtime code has been changed in this inspection.

## Intended method and experiment

Only LIBERO is in scope. The intended contribution is separation of necessary task requirements from the demonstrated path, together with effect-driven stage localization and recovery. The model should recognize which requirements currently hold, whether an attempted requirement transition was achieved since an actually observed reference, and select an appropriate action prompt without copying a fixed demonstration schedule.

The current experiment is the explicitly approved Instantaneous-condition P diagnostic, TS-BPP(P-I), over existing BPP demonstrations. Offline native simulator predicates are used only as loss supervision. They do not enter inference inputs, do not choose a ground-truth stage/reference for the model, and do not introduce manually annotated approach/grasp/pull skills. This is not a final W-only result or trained recovery result.

Current execution uses one query per training item, eight causal history entries, sparse real reference/current visual observations, the trainable native visual encoder, predicted structured prompt states/transitions, a locator, effect verifier, stage-aware lookup and native diffusion action model. Training reads action prompts using predicted soft stage probabilities; inference uses the structured confidence/effect state machine. That train/inference distinction was previously approved to avoid action supervision being blocked at initialization.

Chain has 311 selected training tasks, 6,220 TRAIN and 1,555 VAL episodes. Six GPUs 0-5, seven epochs, nominal batch 100 per rank/global 600, native scaled peak LR 0.0003, bf16 and EMA are used. The optimizer config contains base LR 0.00005 before native world-size scaling. The highest unseen_test_mean_score selects the task-performance checkpoint. The native action macrostep executes 12 actions. Auxiliary loss weights: locator 0.1, match 0.1, boundary 0.1, selection 0.001, invariance 0.05; action weight 1. No reviewed invariant pair is active, so that objective is zero and invariance is not claimed learned.

## Observed status and results

The workers remain alive. Six training epochs have completed parameter updates (26,124 per rank); five completed evaluations were available at this cutoff. The sixth evaluation is active. Recent optimizer speed is approximately 2.47 s/update and recent losses/gradient groups are finite. A complete pre-evaluation training state exists. This is a deployment/learning failure, not a reported process crash or GPU fault.

| Human epoch | Seen train mean score | Seen test mean score | Unseen test mean score | Native successes / all trials |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.04 | 0.05 | 0 | 9 / 300 |
| 2 | 0 | 0 | 0 | 0 / 300 |
| 3 | 0 | 0 | 0 | 0 / 300 |
| 4 | 0 | 0 | 0 | 0 / 300 |
| 5 | 0 | 0 | 0 | 0 / 300 |

All trials in epochs 2-5 ended blocked. Epoch 5 reasons: locator_verifier_conflict 274, initial_state_unknown 14, insufficient_or_unrecoverable_state_evidence 11, rollback_condition_not_supported 1. The sixth epoch had 180 recorded trials at the earlier 09:33 sample, all without native success; that partial result is not a final score.

## Confirmed calibration/gate interaction

The effect probability is a sigmoid score in [0,1]. Its calibration is fit on admitted VAL labels for the exact evaluated EMA policy. The grid is [0, 0.1, 0.25, 0.5, 0.7, 0.85, 0.95, 1]. Each threshold accepts probability >= threshold. The selected operating point maximizes weighted Youden (TPR minus FPR), with ties resolved by recall then precision. Candidates must have nonzero accepted support. A defined result currently requires both label classes and a selected grid point, but does not require useful discrimination.

Epochs 2-6 selected completion threshold zero, all with Youden zero and FPR one on admitted calibration labels. This means all eligible effect probabilities are classified complete, even though the calibration point provides no positive separation. The calibration status being defined/complete must not be mistaken for predictive quality.

The runtime declares a locator/verifier conflict when effect evidence is eligible, its probability meets the completion threshold, and the locator still selects the current active state. With a zero threshold, any eligible nonnegative score conflicts with a still-current locator. For example, a hypothetical score 0.02 would satisfy completion at threshold zero; this numeric example illustrates the rule and is not an observed probability from the trace.

Actual epoch 5 unseen trace: task put_the_cream_cheese_on_the_plate_and_then_put_the_bowl_on_the_cream_cheese, initial state 0. It issued 12 policy actions after 12 native settling actions. The next decision has belief [1, approximately 9e-30], eligible effect evidence, reason locator_verifier_conflict, action disallowed and zero diffusion rows. Native reward remains zero. The trace currently records effect eligibility but not the raw effect support, so the actual score cannot be quoted.

This interaction is confirmed. It does not prove that changing the threshold alone restores success or that the locator/effect architecture and supervision are otherwise correct. Epoch 1 used the unchanged completion threshold 1 because no effect rows were admitted, and still had zero unseen score.

## Supervision admission and potential learning collapse

Each calibration pass scores 982 query rows with 664 source-supported physical effect pairs. Actual mapped effect pair counts for epochs 1-6 are 0, 20, 161, 50, 50 and 114, respectively. Admitted positive/negative counts in epochs 2-5 are 5/15, 61/100, 14/36 and 14/36. These are calibration observations, not whole-epoch training coverage statistics.

P-I labels describe exact native predicate occupancy at observed frames, raw physical flip brackets, and instantaneous realization since a sampled earlier observation. For an event's before/after condition sets, a query gets a positive effect label if the reference equals the before condition and the current observation equals the after condition; it gets a negative if both remain before; other cases are masked.

After prompt forward, state/condition compatibility is established only at exact predicted anchors that have actual physical source rows. A transition is eligible for an event label when its endpoint conditions match before/after and its time span contains that event's flip bracket. The event must have one candidate predicted transition, and a predicted transition must not receive different event labels. Otherwise the effect label is masked. No ground-truth stage is inserted into forward.

These rules may preserve label semantics while greatly reducing training coverage when learned segmentation does not represent physical condition changes. A selected calibration subset may then omit hard/deployed cases. This needs auditing; a statement that any nonzero loss or gradient proves effect learning is insufficient.

In the last logged update of the sixth training epoch, supervised ranks have action losses around 0.015-0.019 while match losses are approximately 0.60-0.68. The verifier gradient-group report lists 40 trainable parameter tensors, only one with a nonzero gradient in that batch. That is a warning sign, not proof of a persistent disconnected graph: parameter identities, gradients across supported batches, activations and output distributions have not yet been inspected. Do not conflate action fitting with effect discrimination.

The illustrated runtime prompt has two valid states and one transition. The distribution of predicted state/transition counts across tasks, occupancy of intermediate condition sets, boundary quality and rejected mapping reasons needs measurement before declaring a global segmentation collapse.

## Runtime/runner mismatch to review

BeliefUpdater changes a first conflict to uncertain and increments uncertain_updates. Runtime configuration includes max_uncertain_steps=10 and confirmation_steps=2. However, LiberoJointRunner immediately ends a trial whenever the policy returns no action rows, labeling it blocked unless the state is completed. The actual example ends with uncertain_updates=1, not after exhausting ten uncertain observations.

This is a confirmed interaction between a temporary uncertain state and the evaluator's termination rule. It may be intentional under the currently approved stop semantics, so it should not be silently changed. If waiting for new observations is proposed, specify how observations advance under native timing without fabricating actions, replaying the same evidence or exceeding the BPP action budget. Do not bypass gates or inject oracle stages as a remedy.

## Unresolved questions for independent review

1. Is the zero-threshold choice a defective calibration contract, or primarily a symptom of effect prediction collapse? Does a best grid Youden of zero justify deployable completion detection? How should an uninformative or one-class detector be represented without arbitrary fallback thresholds?
2. Does P-I effect realization since an arbitrary real past reference match the meaning of the same verifier score used with an online model-chosen attempt reference? Are required preconditions and task-relevant negative cases represented consistently?
3. Do exact-anchor compatibility and unique event/transition admission recreate a segmentation-before-supervision dependency? What minimal change, if any, provides semantically valid learning support without manual skill labels or oracle-conditioned inference?
4. Is locator condition compatibility a sufficient proxy for stage localization correctness? If several latent states share one native condition set, does near-zero locator loss only learn coarse occupancy and fail the runtime's stage requirements?
5. Why does the verifier currently show only one nonzero gradient tensor on the sampled supported batch? Distinguish label masking, collapsed features, activation issues, optimizer grouping, EMA evaluation, dtype/numerics and logging from an actual graph defect.
6. Should locator/effect disagreement always terminate execution, represent recoverable uncertainty, or trigger a specific observation/re-localization action? State the scientific semantics and a realizable native action-budget policy before modifying the runner.
7. Which controlled inference tests on one frozen checkpoint can separate actor quality, locator quality, verifier quality and runtime failure? A temporary gate-bypassed/alternative-threshold run, if approved, is only a diagnostic control and cannot replace the full-method headline result. Thresholds and design must not be selected to maximize unseen test success.
8. Which problems require retraining, and which are confined to calibration/evaluation? Specify a short evidence-driven sequence and falsifiable pass/fail criteria, while preserving the native BPP training settings and all proposed new modules.

## Tentative investigation direction, not approved changes

First inspect one fixed checkpoint's admitted VAL effect probabilities, class distributions, fine-score ROC/PR, mapping retention/rejection reasons, segmentation counts and parameter-level gradients on supported examples. A zero best score on this coarse grid does not prove the continuous score has no discriminative information, so finer analysis is needed before choosing a statistical contract.

In parallel within the analysis, trace raw locator/effect outputs and runtime events on the same causally observed rollout. Then distinguish scientific semantics and label-mapping defects from deployment decision defects. Propose the minimum coherent correction with supervision, inference inputs, uncertainty behavior and the unchanged action budget explicitly defined. Recalibration-only corrections can be evaluated on a frozen checkpoint; changed training targets/features require new training with controls. Do not fix the outcome by hardcoding threshold 0.5, discarding modules, hand-labeling skill stages, or making the actor ignore the intended method.

## Exact evidence and implementation locations

Run root: `/data/guanchenhao/ts_bpp/runs/ts_bpp_P_I_chain311_7epochs_seed0_20261004_v11_6gpu`.

Frozen source root: `/home/guanchenhao/TS_BPP/run_sources/ts_bpp_P_I_chain311_7epochs_seed0_20261004_v11_6gpu/implementation/tsbpp`. Local copies at `D:/000/college/robot/idea/TS_BPP/implementation/tsbpp` were hash-checked to match the inspected frozen files.

- runtime_calibration.py::fit_effect_threshold and fit_runtime_thresholds.
- belief.py::BeliefUpdater._update_located and _uncertain (conflict decision around lines 267-276).
- libero_joint_runner.py::LiberoJointRunner (decision logging and immediate blocked termination around lines 467-479).
- instantaneous_condition_events.py::instantaneous_realization, anchor_condition_compatibility, containing_event_crossings, map_instantaneous_events.
- native_instantaneous_conditions.py::NativeInstantaneousConditionSupervision.__call__.
- condition_event_supervision.py::_map_condition_events and condition_event_losses.
- evidence.py::PromptEffectVerifier.forward.
- structured_training.py::JointStructuredDiffusionPolicy._soft_training_condition, map_training_supervision and compute_loss.
- resolved_config.yaml and preparation.json in the run root.
- evaluation/epoch_000000 through epoch_000004/metrics_rank0.json; each completed epoch also has the other five rank files.
- evaluation/epoch_000000 through epoch_000005/VAL_runtime_calibration.json.
- evaluation/epoch_000004/rank5/unseen/b31baadec4600f2c/test_0000/events.jsonl and result.json.
- joint_updates_rank0.jsonl through joint_updates_rank5.jsonl.
- Local/remote log/2026-10-05/chain_training_status_0934.json and chain_training_status.png.

Please explicitly separate proven implementation defects, scientific identifiability/supervision limitations, plausible hypotheses, and proposed changes requiring user approval. Provide reasoning and a short validation plan rather than an arbitrary threshold patch.
