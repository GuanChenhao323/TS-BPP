# Boundary interval FP32 execution validation

Base: 449efbee39f63f424b41bc03debfbb9018b96304.
Revision: ENG-20261005-BOUNDARY-FP32-06.

Approved scope: local FP32 aggregation/BCE/reduction; original interval
objective, targets, weights, masks, clamp and gradient paths unchanged.
Code review passed. Actual CUDA regression 4/4, no skips. Existing alignment
CPU regression 13/13. Logs: `/data/guanchenhao/ts_bpp/audit/contract_fix_W_CRPA_20261005/boundary_fp32_cuda_regression.log` and `boundary_fp32_progress_regression.log`.

An initial prepare invocation omitted LIBERO_CONFIG_PATH and exited before
creating the run. The explicit existing catalogue environment was restored;
preparation succeeded without source/config changes. Its failure log is retained.

Real TRAIN/VAL check: background PID 856028, physical GPU 0, zero optimizer
updates, frozen source `/home/guanchenhao/TS_BPP/run_sources/ts_bpp_W_CRPA_contract_zero_20261005_boundaryfp32`.
Run: `/data/guanchenhao/ts_bpp/runs/ts_bpp_W_CRPA_contract_zero_20261005_boundaryfp32`.
No success, learned-effect or final-experiment claim follows from these checks.


### Actual real TRAIN and VAL execution

The frozen repaired source completed the same real TRAIN selection as the
previous failed probe: A=demo_0, B=demo_31, C=demo_34, Q=demo_18, query_start=72,
for `open_the_middle_drawer_of_the_cabinet_demo.hdf5` (firststep view).
Production TRAIN forward/backward: 6.202 seconds, peak allocation 8,665,933,312
bytes, joint loss 3.006988. All trainable gradient groups were finite and
received nonzero gradients, including progress encoder, locator, verifier,
lookup and actor. This does not isolate the contribution of boundary loss
from other losses; saturated interval clamps may legitimately yield zero
boundary gradients. The focused CUDA tests separately verify that an
unsaturated supervised interval preserves its expected gradient.

VAL execution: 1.236 seconds. Stored raw rows and complete source reports
matched their producers. The initialized single-batch calibration remains
`not_deployable`: locator has 0 compatible/1 incompatible rows, effect has
0 positive/19 negative rows. No thresholds or rollout success are claimed.
This is an expected undefined-class result, not a failed recording contract.
Optimizer updates in this check: zero.

The existing bounded profile is now running two complete batch100 updates
with EMA on physical GPU 0. It retains its declared engineering optimizer
world-size4 LR scaling on one physical device; it is not formal six-GPU
DDP timing, final training, or a matched BPP performance comparison.


### Bounded short validation stopped on a separate reference-row contract

The existing engineering profile completed one batch100 optimizer/EMA update
on GPU 0: 13.099 seconds including warmup/data assembly, 9.027 seconds logical
forward/backward, peak allocated 19.108 GB. Update 2 failed before its optimizer
step because reference progress encoding received an all-padding row. There
is no steady-state timing or completed two-update acceptance. No final
checkpoint, DDP or task-success claim. The legitimately absent-reference mask
is currently applied only after an encoder requiring nonempty rows. Specific
failed-row identity/mask provenance was not saved and remains to be checked.
No reference-validity or method change has been made. Scope and a proposed
valid-row-only correction are recorded in
`log/2026-10-05/real_W_reference_empty_row_issue.md`; approval is pending.
The completed FP32 numerical and real zero-update TRAIN/VAL checks remain valid.
