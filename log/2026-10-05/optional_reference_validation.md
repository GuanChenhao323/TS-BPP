# Optional reference row validation

Base commit: 653e658f4c1fb2c240d59e5f58543cdb8149e1c2.
Revision: ENG-20261005-REFERENCE-07.


## ENG-20261005-REFERENCE-07: optional observed-reference row interface

The user approved a bounded engineering interface correction. Reference
identity presence must agree exactly with real observation-token mask support.
Both contradiction directions raise an error containing row, source index,
clock, identity and mask. Tokens are not classified by numerical values;
padding/action/query tokens are not admitted as observed reference support.
The context's existing strictly-past checks and the progress encoder's
all-padding rejection remain unchanged.

The weak auxiliary caller keeps current-state locator targets for every
eligible query, encodes only legal reference rows, and computes the original
CRPA crossing targets on that subset. Detached results are mapped back to
original row indices; missing rows occupy shape-only storage with zero effect
weight. They are excluded from effect means and calibration. An all-missing
batch (or absent reference object) never calls the reference encoder and
has zero directed-effect support. Current locator/action/evidence training
retains its own masks and gradient paths. No fake history, supervision
change, query sampling change, CRPA formula, coefficient, triplet or final-EMA
protocol change is included.

### Original failure provenance

The original frozen source was rerun from initialization with diagnostic
receipt collection only; this is a separate reproduction, not a resumed run.
Update 1 completed. Update 2 reproduced the same all-padding reference error.
Its row 29 was an eligible query at source index 0, time 0.30000000000000016,
UID `austinpatel/libero_gen_goal_chain_hdf5::demonstration_data/libero_goal_chain_secondstep_view/put_the_wine_bottle_on_the_plate_6_demo.hdf5::demo_1`.
Reference identity was None and all five actual observation token masks
were false. In the second batch 99 references were present, one legitimately
missing, and zero identity/token contradictions were found.
Actual source receipts: `/data/guanchenhao/ts_bpp/audit/contract_fix_W_CRPA_20261005/optional_reference_old_reproduction/reference_rows.update1.json`.

Initial focused optional-reference regression: seven tests passed, including
actual CUDA BF16 complete small native triplet forward/backward (not a LIBERO
rollout). The all-valid loss, denominators and locator/effect logit gradients
match the original legal formula exactly. Mixed shuffled row targets match
the unchanged per-valid-row formula; absent rows are excluded from statistics,
calibration and reference gradients. Existing regression results and actual
batch100 rerun are recorded separately; no learned-effect or success claim.


### Final regression and real batch100 results

The final strict-interface source passed 49 focused regressions with zero
skips: 10 optional-reference tests, 6 existing weak auxiliary contracts,
29 structured training integration tests and 4 actual CUDA boundary tests.
Five tests exercised actual CUDA, including the complete small native mixed
reference policy under BF16. Target-side detach and execution-branch gradients
were preserved. Four controlled raw-entry contradictions are rejected before
metadata can mask the actual observed payload.

Expanded reference regression also exposed two pre-existing expectation
failures: `test_absent_or_padded_reference_cannot_supervise_directed_effect`
expects a padded query's retained identity to become None, while the existing
context retains it and masks its validity;
`test_existing_reference_is_replaced_without_duplicate_tokens` expects no
extra storage slot, while the existing context appends a fully masked empty
slot even when the reference matches. Both fail identically on the original
653e658 frozen source, with the same assertions. Those assertions and source
behaviors were not changed by this repair. Therefore the focused suite passes,
but the entire repository is NOT claimed test-clean. Actual baseline and
expanded failure logs are retained separately.

The final frozen source completed five fresh full batch100 optimizer/EMA
engineering updates. Optimizer state counters confirm step 5. All actual
second-batch source rows match the original failing reproduction exactly.
500 queries: 498 present references, 2 legitimate missing references, zero
identity/token contradictions. Per-update counts: 100/0, 99/1, 100/0, 99/1,
100/0 (present/missing). These updates are fresh initialization, not resume
from the discarded diagnostic parameters, and do not produce a final model.

Total update seconds: 13.231 (warmup), 8.946, 11.764, 8.891, 8.381.
Non-warmup mean: 9.495 seconds; range: 8.381--11.764 seconds. This includes
actual data assembly, source receipt synchronization/I/O and profiling hooks.
The existing profile has physical world1 and optimizer-world4 LR scaling,
so these are bounded engineering measurements, not six-GPU throughput,
matched BPP timing, convergence, effect truth or task-success evidence.

Receipt: `log/2026-10-05/optional_reference_validation_receipt.json`.
Visualization: `log/2026-10-05/optional_reference_short_validation_diagnostics.png`.
Full remote output: `/data/guanchenhao/ts_bpp/audit/contract_fix_W_CRPA_20261005/optional_reference_v2_short_validation/`.

### Continuation under existing background training authorization

Normal-data W-CRPA Chain7 was dispatched as a new six-process background run
on physical GPUs 0--5. No diagnostic model parameters were resumed; no
recovery queries or P labels were added. Complete native per-process batch100,
BF16, seed0 and fixed final full EMA remain configured. Loader workers0 and
query microbatch100 are execution choices; the existing native learning-rate
world-size scaling is used by the actual workspace, unlike the diagnostic
profile's world4 scaling. Startup/update status is recorded separately and
must be verified before claiming optimizer training has started.

Run: `/data/guanchenhao/ts_bpp/runs/ts_bpp_W_CRPA_chain311_7epochs_seed0_20261005_contract07_6gpu`.
Frozen source: `/home/guanchenhao/TS_BPP/run_sources/ts_bpp_W_CRPA_chain311_7epochs_seed0_20261005_contract07_6gpu`.
Launcher PID at dispatch: 1024241. This normal-data run does not establish
recovery-training coverage or publication-ready comparative results.


### Verified six-rank training startup

Actual receipt: `log/2026-10-05/optional_reference_full_training_start_receipt.json`.
All six ranks on physical GPUs 0--5 reached `optimizer_training` and each
completed seven optimizer updates at the recorded snapshot. Epoch remains
zero (the first of seven); losses are finite. This establishes actual DDP
optimizer execution, not only launcher/model initialization. The latest
reported iteration rates were 0.0465--0.0468 per second (about 21.4--21.5
seconds per early distributed update), distinct from the single-device
bounded profile and including native pipeline/DDP overhead. No completed
epoch, final checkpoint, calibration reliability or closed-loop success
is claimed at this stage. Training remains in the background.
