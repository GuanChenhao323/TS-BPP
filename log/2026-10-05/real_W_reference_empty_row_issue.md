Historical pre-approval issue report. Approved repair and actual results are now in optional_reference_validation.md (ENG-20261005-REFERENCE-07).

# Real W missing comparison-reference row contract

Status: implementation correction proposed, NOT applied; user approval required.
Observed in bounded batch100 validation after one completed optimizer and EMA
update. Update 2 stopped before its optimizer step. No final checkpoint or
closed-loop evaluation was produced by this engineering profile.

## Evidence

Run: `/data/guanchenhao/ts_bpp/runs/ts_bpp_W_CRPA_contract_zero_20261005_boundaryfp32`.
Failure: `/data/guanchenhao/ts_bpp/audit/contract_fix_W_CRPA_20261005/boundary_fp32_short_validation.log`.
Report: `boundary_fp32_short_validation/report.json` in the same audit directory.
First update: 13.098966 seconds total (warmup), 9.027246 seconds logical
forward/backward, 3.919988 seconds data assembly; peak allocated
19,107,530,752 bytes. Loss 3.232441; actual completed optimizer/EMA updates: 1.
There is no steady-state update time because update 2 failed. Existing profile
uses one physical GPU and world4 optimizer LR scaling; no DDP comparison claim.

## Confirmed call-chain mismatch

`canonical_joint_batch.py::CanonicalJointBatchAdapter._comparison_reference`
explicitly permits no causal historical reference: identity=None, validity
false and masked history, without substituting a fake observation.
`structured_training.py::JointStructuredDiffusionPolicy._weak_progress_auxiliary`
constructs row validity from identities but then encodes ALL reference rows
before `weak_progress_targets` applies that validity to effect weights.
`structured_obs_encoder.py::encode_current_progress` converts token validity
to padding; `progress_alignment.py::ProgressStateEncoder._pool` rejects an
all-padding row, raising `Each progress row needs at least one real token`.
The actual traceback is on reference encoding, not prompt/current encoding or
interval BCE. At least one reference row in update 2 has no real token. The
failed profile did not save its query IDs/per-row identity/token masks, so
the specific row and whether its identity is None or its tokens are
inconsistently masked are NOT established. Do not invent that evidence.

## Proposed bounded correction (not implemented)

First distinguish legitimately absent references from corrupted valid ones.
Require reference identity presence and real observation-token support to
agree; an identity claiming validity with zero real tokens must still fail.
Encode only rows having an actual valid reference; map results back by their
original row indices. Rows genuinely lacking a reference remain excluded
from effect targets/weights/calibration, without creating fake observations.
Their valid current-state locator and action supervision remain available.
If every row lacks a reference, do not call reference progress encoding and
produce zero effect support through the existing validity semantics.
Keep the progress encoder all-padding rejection, causal-reference sampler,
query selection, CRPA formula, masks, loss coefficients and training protocol.
Do not drop the batch, force validity, reuse the current image as historical
reference or change supervision to simulator labels.

Regression should cover mixed present/absent rows, all absent rows, and a
claimed valid identity with empty tokens. Verify effect denominator includes
only real references, absent rows have no reference gradient, current locator
and action remain supervised, and valid-row output/loss/gradient are unchanged.
Then repeat the same bounded batch100 path and record its actual source rows.
The numerical FP32 repair, CUDA 4/4, CPU alignment 13/13 and real TRAIN/VAL
receipt checks remain passed within their stated scope. No unrelated repair
is authorized by this report.


Follow-up: the user approved the bounded correction. Old-source reproduction confirmed row29 is a legal absent reference, not an identity/token contradiction. See optional_reference_validation.md and ENG-20261005-REFERENCE-07 for current status.
