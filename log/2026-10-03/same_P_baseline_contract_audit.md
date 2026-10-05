# Ordinary BPP same-P auxiliary baseline contract audit

Date: 2026-10-03

Status: read-only source and completed-label artifact audit. No training, GPU job,
code/configuration edit, label mutation or new scientific assignment rule was
performed. This independent control audit is not a gate for TS-BPP(P-I) full
training.

## Finding

The existing separately named `bpp_history_matched` control supplies the native
BPP actor with complete observed prompt information and sampled causal history.
It is not yet a same-P auxiliary baseline. It currently does not consume the
independently sampled comparison reference, native P-I labels or any auxiliary
prediction loss. Integrated success-based epoch checkpoint selection is missing.

All source paths below are absolute Windows paths. Line numbers refer to the
current local source read during this audit.

## Existing reusable actor and input interfaces

- `D:/000/college/robot/idea/TS_BPP/implementation/bpp_controls/factory.py`,
  `build_history_matched_policy`, lines 9-18: instantiate the declared native BPP
  backbone, noise scheduler and diffusion actor, with ordinary history encoder
  plumbing.
- `D:/000/college/robot/idea/TS_BPP/implementation/bpp_controls/history_encoder.py`,
  `HistoryMatchedObsEncoder.encode_prompt`, lines 63-125: complete observed prompt
  RGB/proprio/action chunks, explicit validity, physical clocks and independent
  actionless terminal observation. Native chunk pooling, positions, optional
  prompt transformer, attention sinks and unbiased prompt decoder are retained.
- The same encoder's `encode_history`, lines 127-139, reads RGB/proprio pairs,
  actually completed executed actions, observation/action completion offsets and
  masks. Its `forward`, lines 151-182, enriches current queries using ordinary
  temporal history attention and invokes native unbiased prompt lookup. No
  latent state/transition, belief, stage gate or stage-aware lookup is present.
- `D:/000/college/robot/idea/TS_BPP/implementation/bpp_controls/history_policy.py`,
  `HistoryMatchedDiffusionPolicy.compute_loss`, lines 64-126: native diffusion
  scheduling, perturbation, UNet prediction and support-masked BC.
  `predict_history_action`, lines 142-153: native sampling and normalization.
- `D:/000/college/robot/idea/TS_BPP/implementation/bpp_controls/workspace.py`,
  `HistoryMatchedWorkspace` and `ResumableHistoryMatchedWorkspace`, lines 30-144:
  native optimizer/scheduler/EMA lifecycle, canonical task batching and epoch
  resume machinery.
- `D:/000/college/robot/idea/TS_BPP/implementation/bpp_controls/libero_runner.py`,
  `LiberoHistoryControlRunner._run_trial`, lines 182-255: baseline-owned native
  dispatch, settling, executed-history recording and evaluator reward accounting.
  At lines 211-213 the policy receives only current observations, sampled past
  history and prompt version.

This is not an unchanged published BPP reproduction. The terminal observation,
physical clocks and ordinary history attention add input/architecture access.
Its native decoder and training recipe are reusable for a separately named
control; those facts do not establish a completed fair comparison.

## Missing comparison-reference access

`D:/000/college/robot/idea/TS_BPP/implementation/tsbpp/canonical_joint_batch.py`,
`CanonicalJointBatchAdapter._comparison_reference`, lines 318-354, already
constructs a real independently sampled past observation/history, raw index,
clock, validity and source UID. `build_batch`, lines 379-381, attaches it as
`comparison_reference`.

The control does not read that field:

- `bpp_controls/logical_batch.py::slice_control_batch`, lines 20-26, drops it.
- `bpp_controls/history_policy.py::normalized_history`, lines 46-55, selects
  recent-history fields only. `compute_loss` never reads the comparison field.
- `predict_history_action` has no comparison-reference argument.
- The baseline runner has no independent comparison/attempt reference retention
  or encoding route.

Thus sharing a canonical adapter does not prove equal effective input access.
The existing tests prove current/history/prompt contracts, not comparison access.
`D:/000/college/robot/idea/TS_BPP/implementation/tests/test_history_matched_bpp.py`,
`test_label_target_quality_pair_isolation_and_invalid_history_padding`, lines
154-164, verifies semantic payloads cannot alter the existing actor condition.

An observation-only reference route would not intrinsically require TS states,
transitions, belief or structured lookup. Such a route is absent today; choosing
its architecture or online retention semantics is outside this read-only audit.

## Completed P-I source and exact supervision information

Authoritative completed ontology:

`/data/guanchenhao/ts_bpp/labels_privileged_diagnostic/native_chain_fullscale_P_I_20261003_v2/instantaneous/manifest.json`

Ontology SHA256:
`db124d34b67f8ba627facb3720bc28cb8e57e73b5aa591c83cd67a4e25d23683`

Raw predicate manifest SHA256:
`2bee1cf150e4610b63a51177da71319efdb44d2d29510673f958df6bc5a17cab`

The bounded local copies examined were:

- `D:/000/college/robot/idea/TS_BPP/log/2026-10-03/P_I_full_chain_ontology_manifest.json`
- `D:/000/college/robot/idea/TS_BPP/log/2026-10-03/P_I_full_chain_source_summary.json`
- `D:/000/college/robot/idea/TS_BPP/log/2026-10-03/P_I_full_chain_label_production.md`,
  lines 61-85.

Coverage in those completed artifacts:

| Quantity | TRAIN | VAL | Total |
| --- | ---: | ---: | ---: |
| Episodes | 6220 | 1555 | 7775 |
| Compiler-supported episodes | 5044 | 1262 | 6306 |
| Nonmonotone-masked episodes | 1176 | 293 | 1469 |
| Supported one-event episodes | 3071 | 774 | 3845 |
| Supported two-event episodes | 1973 | 488 | 2461 |

There are 311 tasks: 171 with one native goal atom and 140 with two. The completed
corpus has no supported zero-event episode. There are 1804291 available physical
rows. All 7775 unsupported terminal images remain unknown. Coverage does not prove
visual observability, model admission, policy success or recovery.

`D:/000/college/robot/idea/TS_BPP/implementation/tsbpp/native_instantaneous_conditions.py`,
`NativeInstantaneousConditionSupervision`, lines 15-88, validates the exact
approved ontology and exposes:

- `.source.records` and `.source.arrays`: native atoms, source hashes, actual
  boolean occupancy vectors and physical observation indices/clocks.
- Chronological condition patterns and exact-row condition IDs.
- False-to-true native event brackets, first-true anchors and changed-atom masks.
- Query condition compatibility masks/weights.
- Exact instantaneous realization targets/weights since the actual comparison
  reference, with source-role/clock/provenance binding.
- Separate persistence confirmation/delay diagnostics. Persistence does not
  define P-I physical availability.

The returned typed fields are defined in
`D:/000/college/robot/idea/TS_BPP/implementation/tsbpp/condition_event_supervision.py`,
`PredicateConditionEventSupervisionV2`, lines 15-31, and extended by
`instantaneous_condition_events.py::InstantaneousConditionEventSupervision`,
lines 16-19. The compiler assigns condition/event identities chronologically at
`condition_event_supervision.py::compile_predicate_condition_events_v2`, lines
53-84. Current supported traces therefore have at most three condition patterns
and two native events. These are physical conditions/events, not latent stages.

`instantaneous_condition_events.py::instantaneous_realization`, lines 44-53,
admits an effect label only when the sampled reference equals that event's exact
before-pattern and the current occupancy equals its before- or after-pattern.
Other comparisons remain masked. This is not an any-completion target.

## BDDL column permutation and identifiability

`D:/000/college/robot/idea/TS_BPP/tools/prepare_native_predicate_supervision.py`,
`goal_atoms`, lines 25-40, flattens positive native conjunctions in BDDL traversal
order. `prepare_task`, lines 107-126, preserves that order in physical arrays and
episode receipts. No behavior-prompt correspondence for this arbitrary column
order is established by that producer.

The control prompt API contains RGB/proprio/actions/clocks only:
`bpp_controls/history_encoder.py:64-77`; native tokenizer metadata is empty at
line 102. Native atom names and task IDs are not model inputs.

Consequently, two fixed output slots indexed by native atom column order are not
demonstrably identifiable from the behavior prompt. Permuting two children of a
logical conjunction can change the target from `[1,0]` to `[0,1]` while leaving
the physical trajectory and its RGB/actions unchanged. Training two fixed BCE
slots on those columns would introduce an unverified label/input association.

The existing chronological condition/event identities avoid that particular
arbitrary-column problem: applying the same column permutation to all occupancy
patterns preserves pattern equality, chronological event order and comparison
realization targets. Those identities are available in the approved P-I source.
This observation does not select a new flat-head architecture, assignment rule
or scientific loss. No such choice was implemented here.

Reducing P-I to any-completed or all-completed scalars discards which of two
requirements changed. It must not be described as an equivalent same-P control.

## Missing loss-only and evaluation wiring

Current absence is explicit:

- `bpp_controls/workspace.py::_adapter`, lines 62-69, sets all semantic providers
  to `None`.
- `bpp_controls/logical_batch.py::slice_control_batch`, lines 20-26, forwards no
  auxiliary payload.
- `bpp_controls/history_policy.py:123-125` reports `semantic_labels_consumed=0`.

The generic adapter provider API is insufficient for P-I effects:
`tsbpp/canonical_joint_batch.py:479-482` passes no comparison reference, while
lines 483-486 require `TrustedWindowSupervision`. P-I returns a separately typed
condition-event object. It must not be passed through this interface as an alias
or mapped to nonexistent baseline TS states/transitions.

Necessary future interfaces, stated as unmet contract requirements rather than
approved design proposals:

1. Observation-only access to the same real comparison reference and causal
   source identity, without P or correct-stage inputs.
2. A loss-only request after ordinary prompt/current/history/reference forward,
   bound to exact episode role, UID, physical clock/index and sampled reference.
3. Explicit P-I type/provenance validation without TS predicted-state/transition
   mapping.
4. Auxiliary outputs/loss masks preserving admitted condition/event information
   and unknown/nonmonotone masking. Output identity must have an observable
   prompt correspondence rather than assume native BDDL column semantics.
5. Logical microbatch aggregation with separate auxiliary support denominators;
   current aggregation weights only BC support.
6. Auxiliary parameter optimizer/EMA/checkpoint/resume inclusion, coverage logs
   and label/reference isolation tests.
7. Integrated native success evaluation and highest
   `unseen_test_mean_score` checkpoint selection.

For the last item,
`bpp_controls/workspace.py::HistoryMatchedWorkspace.run`, lines 47-50, refuses
success-based checkpoint selection when rollout evaluation is disabled.
`bpp_controls/configuration.py:43-48` disables rollout/sample hooks while retaining
the native success monitor. The existing
`D:/000/college/robot/idea/TS_BPP/tools/check_history_control_configuration.py`
is a constructor audit using `NEVER_RUN`, not a complete training entrypoint.
The callable baseline runner alone does not wire epoch evaluation or top-k model
selection.

## Scope boundary

The historical history-control log records older blockers and engineering tests.
Current source, rather than historical descriptions, determines this audit's
findings. No full same-P training, real LIBERO success evaluation, effective
reference-input equivalence or atom-slot identifiability is claimed.

TS-BPP(P-I) full training can continue independently. This report identifies the
remaining ordinary-BPP control work needed for a scientifically interpretable
comparison; it introduces no new TS training gate.

## Follow-up: online retained references and observation-only reuse

This follow-up is also read-only and does not introduce an inference reference
rule. It examines the actual inference call chain rather than infer behavior
from the generic runtime history helper.

### Storage is already shared and independent of predicted stages

`D:/000/college/robot/idea/TS_BPP/implementation/tsbpp/libero_joint_runner.py`,
`_ObservedHistory`, lines 183-253, stores every actually returned raw RGB/proprio
observation and its strictly increasing physical clock. `append_action`, lines
201-206, records only acknowledged executed actions with actual completion
clocks. These lists are per trial, contain no predicates/rewards/stages and are
available independently of the learned TS controller.

`_ObservedHistory.tensors`, lines 208-253, selects recent physical anchors using
the actual clock, limits them to the declared recent window/anchor count, builds
real two-observation pairs, includes only completed causal actions, and returns
native current/history tensors and source-index receipts. The source lists
retain older observations even though this tensor view exposes only recent
anchors.

The ordinary baseline already reuses exactly that implementation:
`D:/000/college/robot/idea/TS_BPP/implementation/bpp_controls/libero_runner.py`,
line 21, imports `_ObservedHistory` and `_Trace`; `_run_trial`, lines 183 and
200-213, stores its own trajectory and calls the same recent tensor selector.
Thus raw storage, native preprocessing, causal availability and recent-history
selection can be shared without TS belief or stages. The resulting trajectories
need not be identical because each policy executes its own actions.

### The additional TS reference identity is controller-dependent

There is no `runtime_registry.py` file in the inspected package. The actual
registry is `StructuredRuntime.registry = BeliefUpdater(config)` in
`D:/000/college/robot/idea/TS_BPP/implementation/tsbpp/structured_runtime.py:132`.

The actual TS online sequence is:

1. `libero_joint_runner.py::_run_trial`, lines 416-439, obtains recent native
   history, performs observation-integrity checks, encodes history tokens and
   calls `structured_inference.py::online_step`.
2. `structured_inference.py:147-155` binds the predicted prompt structure, then
   invokes `policy.append_runtime_history` before scoring location/effect.
3. `structured_training.py::append_runtime_history`, lines 311-366, retrieves
   `runtime.attempt_reference`. If its actual frame is already in the supplied
   recent history, it marks that slot. Otherwise it appends the cached observed
   token/validity/physical offset as an additional slot, even outside two seconds.
   It then records the real current query anchor in the runtime.
4. `structured_inference.py:155-168` scores the resulting context and submits
   locator/effect outputs, history/quality evidence and the current actual clock
   to `StructuredRuntime.step`.
5. `structured_runtime.py:361-363` replaces `env.reference` with the current real
   query frame only when a committed state first becomes available or the
   accepted `active_attempt_id` changes. The newly stored reference is used at a
   subsequent inference call; it was not retroactively part of the just-scored
   context.

These updates depend on TS predictions and controller rules:

- `belief.py::initialize`, lines 118-147, and `_set_location`, lines 152-166,
  accept a predicted committed state using locator/quality/history eligibility.
- `_update_located`, lines 225-245, increments the attempt on an accepted
  rollback after confirmation and retry checks.
- The same function, lines 254-320, requires current-attempt effect evidence,
  locator consistency, candidate mass and repeated completion confirmation
  before advancing and incrementing the attempt.

The additional reference therefore is a real observation, but its *selection
identity* is not model-independent. It is not simply the first episode frame,
the last policy-call frame or an arbitrary older camera frame.

`StructuredRuntime.history`, lines 215-236, also merges recent cached query
tokens with a retained reference. However, the inspected full TS runner does not
call this method to build actor context: it uses `_ObservedHistory.tensors`
followed by `append_runtime_history`. Copying the generic helper alone would not
reproduce the actual deployed input chain.

### What can and cannot be reused under an auxiliary-only control

Reusable without a new stage/controller mechanism:

- The existing per-trial raw observation/action storage and physical clocks.
- Native RGB/proprio/action preprocessing and the recent causal tensor selector.
- Source identity, reset and validity checks for an already selected real frame.
- Native feature extraction from a supplied observation-only reference, provided
  a separately specified reference API exists. That API is currently missing in
  the ordinary baseline.
- The approved offline training reference sampler,
  `tsbpp/training_reference.py::sample_past_reference`, lines 17-36. It selects
  strictly past short/long candidates using UID/index/clocks/reset information,
  without labels, future observations or model predictions. Its reproducible
  offline behavior does not establish an approved online selection policy.

Not reusable wholesale without importing TS mechanisms:

- `StructuredRuntime`: construction owns a belief registry; binding requires
  state/transition masks, and `step` consumes location/effect probabilities and
  applies confirmation, rollback, stopping, active-transition and belief rules.
- TS attempt-reference selection: its update events depend on those mechanisms.
- A reference index selected by running TS inside or alongside the baseline.
  That would transfer TS controller information to the control and is not an
  independent ordinary-BPP auxiliary baseline.

Storage availability, selected actor inputs and explicit reference designation
are distinct contracts. Both policies can have the same causal raw observation
availability while selecting different effective context. Giving the baseline
all old frames would change its attention input and memory budget; selecting one
old frame by a new fixed or predicted rule changes its memory/reference policy.
Neither establishes literal equality to TS's adaptive reference selection by
itself. This audit does not choose among those rules.

### Complete existing observation-only native actor path

The current deployable actor data flow, excluding the missing epoch integration,
is:

`ReviewedControlPrompt.inputs`
-> `HistoryMatchedDiffusionPolicy.prompt_canonical`
-> normalized full observed prompt and terminal
-> `HistoryMatchedObsEncoder.encode_prompt`
-> ordinary native pooled prompt memory.

Per policy call:

actual returned RGB/proprio + acknowledged executed actions/physical clocks
-> `_ObservedHistory.tensors`
-> `predict_history_action(current, past)`
-> `normalized_history` and native current normalization
-> native current encoder plus ordinary history temporal attention
-> unbiased native full-prompt decoder
-> unchanged current/retrieved FiLM condition width
-> native diffusion `conditional_sample`
-> native action unnormalization/conversion
-> native environment action dispatch
-> append the newly acknowledged observation/action.

References, flat P predictions, P labels, native predicates, task identity and
TS decisions do not enter this current path. A loss-only flat auxiliary branch
can update shared learned representations during training without making its
correct targets inference inputs; no such branch is implemented today.

### Remaining scientific choice and uncertainty

For a strictly auxiliary-only control whose auxiliary predictions never alter
the actor/controller, training/VAL comparison references can be used by the
auxiliary loss while deployment can retain the ordinary actor path. This would
not demonstrate identical extra-reference access to TS at inference.

If the intended baseline must expose an additional retained comparison frame to
its actor at deployment, a complete independent causal selection/retention rule
is required. A rule driven by predicted condition/effect changes could alter
which frame conditions actions even without a named belief module; that is more
than merely adding an auxiliary training head. The existing code and A05
auxiliary-only description do not resolve this choice.

The raw buffer can be reused now as observation-only infrastructure. Exact
online reference selection equivalence cannot be claimed or silently implemented
from the current APIs. The root should resolve the intended comparison contract
before implementing that independent baseline; TS full training remains live
and independent of this unresolved control design.
