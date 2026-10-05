# P diagnostic training interface and attempt-reference routing audit

Recorded by Codex /root on 2026-10-02, 17:27 Asia/Shanghai. Full TS-BPP goal remains active. This is an engineering milestone and a serious method issue for user discussion, not a trained-model result.

## Same-data experiment alignment

The primary comparison should reuse the original BPP demonstrations, action targets, task splits and evaluation protocol. New modules must have justified learning signals. "Same underlying trajectories" is different from "same supervision information." The user authorized P only as a separately reported diagnostic (A03-user-20261002-P-diagnostic); W remains available. P is not a prerequisite that silently replaces the main experiment. No label/privileged source is allowed in deployment inputs. Original successful demonstrations do not by themselves establish recovery action supervision.

The baseline audit distinguishes R0 author-checkpoint results from R1 controlled retraining; use the matched R1 time/split/prompt protocol for architectural comparisons. TS currently has an independent prompt endpoint and additional causal history, so those information differences require explicit matched controls rather than a blanket "identical input" claim.

## Implemented and verified: explicit P diagnostic interface

- `implementation/tsbpp/structured_supervision.py::WindowSupervisionProvenance` (line 25) defines shared provenance. `WeakObservationProvenance` (39) remains the W type. `PrivilegedObservationProvenance` (44) requires physical-reference and annotation-protocol SHA256 plus a diagnostic ID.
- `_provenance` (189) and `map_supervision` (308) enforce an explicit W or P diagnostic mode; cross-mode types, TEST labels, unapproved or incomplete provenance are refused. Unknown targets remain masked.
- `implementation/tsbpp/structured_training.py::JointStructuredDiffusionPolicy` explicitly declares supervision mode, default W. Targets are mapped after model scores, runtime decisions and action conditioning; they enter losses only.
- Four source/test files were changed for this interface. Exact hashes are in the execution receipt. The native diffusion objective, normalizer, optimizer/EMA interfaces and deployment sensor inputs were not replaced.
- Focused tests: 35 passed in 4.531 s. Full implementation discovery: 273 passed in 41.434 s. CPU/offline, zero formal epochs. Tests use synthetic supervision fixtures and native small-model paths; they prove interface gradient/isolation behavior, not that the actual P references are semantically qualified training labels.

The real-data physical pilot remains one TRAIN demonstration with 212 checked saved-state references. It is not yet a registered prompt/query training batch and does not cover all LIBERO tasks. No formal TS policy training was launched.

## Incorrect/deviating: attempt identity does not reach evidence scoring

The method requires causal history and the model's own task-state record (M7.1), a current-attempt reference (M7.2), and attempt-specific effect consumption (M10.3-M10.4).

Actual production path:

1. `structured_runtime.py::StructuredRuntime.history` (207) returns a reference mask (226-228) along with real observed features and offsets.
2. `structured_training.py::append_runtime_history` (254-296) appends a missing reference, but if its timestamp/mask already occurs in recent history it returns the context without carrying the reference role.
3. `structured_obs_encoder.py::StructuredContext` (42) has no attempt-reference role. `score_context` (194) passes only history tokens, offsets and modality validity to the evidence encoder.
4. `evidence.py::ExecutionEvidenceEncoder` (36) and `PromptEffectVerifier` (103) therefore do not receive the current attempt's start/reference identity. Runtime effect-window validation happens after scoring.

Corrected, chronological public-API probe:

- Both cases have observed frames 0..4. Case A initializes the model's attempt at frame 0; case B initializes at frame 2.
- Runtime masks differ: [1,0,0,0,0] versus [0,0,1,0,0]. Runtime effect windows differ: [0,4] versus [2,4].
- Actual evidence-network tokens, relative offsets and validity masks are identical. Evidence and verifier logits are exactly identical; maximum absolute logit difference 0.
- Probe uses actual runtime, bridge and neural modules, evaluation mode, Torch 2.8.0+cu128, seed 51, two CPU threads. Both cases are independent initializations, not claimed physical drop/retry rollouts.
- This establishes an attempt-reference input collision. It does not establish measured robot failure or different required physical targets. Learned weights cannot reconstruct an omitted role from exactly identical inputs, but the relevance and error rate still need controlled physical cases.

Evidence: [report](../../audit/attempt_reference_visibility_20261002_v2/report.json), [visualization](../../audit/attempt_reference_visibility_20261002_v2/attempt_reference_collision.png). Remote authoritative directory: `/data/guanchenhao/ts_bpp/audit/attempt_reference_visibility_20261002_v2/`.

The first probe initialized at a historical index after appending later frames. Reviewer identified this weaker construction. The corrected probe initializes immediately when each reference frame arrives. Full v1 report and hashes are preserved in the execution receipt; only v2 is authoritative chronological evidence. The corrected tool passed reviewer inspection.

## Partial, missing and risky items retained in the full goal

- **Partial:** P loss interface and raw physical references exist; real prompt/query correspondence, attempt-scoped targets, semantic qualification, coverage and full training batches remain incomplete.
- **Missing:** independent current-condition observation producer. `structured_inference.py::online_step` (166-167) defaults omitted rollback support to false. A stored past grasp event cannot substitute for "still holding now." No deployment shortcut with simulator targets is permitted.
- **Missing:** reviewed compatible prompt pairs in the joint batch. `structured_training.py` reports `no_reviewed_pair_supplied` and a zero invariance component. A callable loss primitive is not completed invariance learning.
- **Untested:** full formal TS Chain/Combination training and evaluation, learned stage/effect accuracy, real failure recovery, required-object/order sensitivity, valid-path invariance, timing/compute overhead and fair matched baselines. Unit-test success is not evidence for these outcomes.

## Pending user discussion, no production architecture change

The user asked that serious problems be discussed before an independent redesign. Proposed direction: explicitly deliver the model's own current-attempt reference to effect scoring, preserving causal history, the original BPP action-learning framework and allowed deployment observations. This is a method-compliance repair proposal, not an approved architecture or proven remedy. An asynchronous question is pending. Do not start the repair or claim its success before the user responds.

Exact commands, versions, test completions, code hashes, probe data, review and cleanup candidates: [execution receipt](1727_P_interface_attempt_routing_evidence.json).

