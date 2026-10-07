# Chain D formal training start

## Decision and run identity

The contract-affected six-rank run was stopped after preserving its newest complete
epoch boundary. Its partial seventh epoch is not resumed and is not part of the
refscale-v2 result. The retained boundary is `epoch_000006`, which contains the
raw model, full-model EMA, optimizer, scheduler, six rank-specific RNG states,
resolved configuration, and a complete hash receipt.

The replacement run is a fresh Chain seven-epoch training job:

- Run: `/data/guanchenhao/ts_bpp/runs/ts_bpp_W_CRPA_refscaleD_chain311_7epochs_seed0_20261007_6gpu`
- Candidate: D, native reference plus memory-input and score-input LayerNorm
- Reviewed source: `4eb3547461e5f52117c707c5d7a1a21dd0d58780`
- GPUs: physical 0--5, six ranks
- Per-rank batch: 100; global batch: 600
- Initialization: fresh common pretrained visual weights and configured random initialization
- Optimizer, scheduler, EMA, and RNG: new; no state from the superseded run or bounded D diagnostics
- Visual execution: retained activations, no visual activation recomputation
- Endpoint: seven complete epochs and the final full-model EMA

The source was frozen into a new run-specific directory. Eighteen changed
implementation/configuration files were compared against the reviewed local
commit before preparation, with zero mismatches.

## Startup acceptance in the formal run

At the acceptance snapshot, every rank had completed 81 real optimizer updates.
All recorded losses and gradients were finite. The first rank-0 loss was
`3.15453` and the latest was `1.02717`; this decrease is only a training-health
observation, not a task-success claim.

The stable timing window excludes the first 20 updates and includes 366 rank-step
measurements. Median time was `2.953 s/update`, mean `3.004 s/update`, and P90
`3.387 s/update`. This is the formal six-rank path without the bounded diagnostic
hooks.

The latest inspected update had positive support for action, progress, boundary,
locator, match, requirement-consistency, and invariance objectives. All 44
trainable Verifier tensors, all 19 progress-encoder tensors, and all 148 native
actor tensors with expected training paths had nonzero gradients. The visual
receipt reported retained activation storage, disabled activation checkpointing,
and deduplicated real frames.

All inspected updates reached the configured global `0.3` clipping value. The
pre-clipping norm ranged from `3.124` to `13.028`. The maximum Verifier gradient
L2 was `0.387`, and the latest inspected rank-0 value was `0.092`; therefore the
old Verifier-dominated failure did not recur in this startup window. Persistent
global clipping remains a monitored training risk and is not reinterpreted as a
method success.

## Evidence boundary

This evidence establishes a correct fresh launch, source/configuration identity,
six-rank synchronization, active D supervision, finite backward paths, registered
Verifier parameters, retained visual activations, and acceptable startup
throughput. It does not establish convergence, probability calibration, physical
effect truth, recovery behavior, or LIBERO task success. The same run continues
without changing the learning rate, loss coefficients, clipping threshold,
prompt rules, boundary objective, or control rules.

Machine-readable records are `formal_launch.json`, `startup_validation.json`, and
`old_run_archive.json` in this directory.
