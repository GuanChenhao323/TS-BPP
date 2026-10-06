# PERF15 server engineering validation, 2026-10-06

Approved source: `5eb08d662ee1f290de36b56471ad280c24ae5e58`.

## Actual results

- All 18 source regressions passed on CUDA (the formerly skipped test executed).
- One real TRAIN triplet batch100 at epoch-one raw state passed original-tolerance loss, denominator, augmentation/RNG, raw/clipped gradients, AdamW and EMA comparisons against locked parent blobs. Actual backbone forward_features count was 8 with no backward replay.
- The longest production-reachable native prompt triplet was selected using logical lengths and the exact deterministic independent-source chooser. Among 16 native query samples its maximum observed visual count was 730 (295 query and 70 prompt frames per camera). This does not exhaust all possible query combinations. All same-batch comparisons passed; peak allocated/reserved memory was 59.621/61.512 GiB.
- Two A100 GPUs6/7, local batch100/global200, complete native optimizer/scheduler/EMA, 100 updates with60 warmup and40 measured: mean3.007735 seconds, median2.959891, P90=3.500083, maximum3.928873. Peak allocated across ranks68.785 GiB. These are two-rank engineering results, not six-rank continuation speed or a paired full-run speedup claim. The formal six-rank run was concurrently active.
- Cache checks passed inference-to-training tensor reuse, concrete/current CUDA device keys and distinct CUDA stream keys on physical GPU6. No multi-device cache acceptance is claimed.
- A separate immutable epoch-one full-state execution migration passed strict native resume preflight. Raw model, AdamW, scheduler, complete EMA, all rank RNG and progress payloads remained byte-identical. This is not actual six-rank restoration.

## Current-run status and user steering

The original PERF12 frozen training continued into epoch2. It was not killed, paused or rewound. A proposed boundary helper exited before any signals: TorchElastic uses separate rank process groups, whereas the helper required one shared group. Its guard correctly prevented an incomplete group-level stop. This helper has not been deployed or represented as a working migration. The failure receipt is preserved separately.

The user accepted PERF15 for subsequent training, then requested priority focus on the supplied epoch-one gradient audit. No background automatic switch is pending. Gradient diagnosis is zero-update and separate from both performance acceptance and a prospective correction of W reference representation.

## Evidence

See server/epoch1_batch100_acceptance.json, epoch1_longest_batch100_acceptance.json, two_gpu_100_update_summary.json, cuda_regression.log, cuda_cache_checks.json, epoch1_execution_migration.json, migration_tests.log and steady_step_times.png.

The large Chrome profiler trace stays on the server. Profiling is a separate instrumented run and its intervals are excluded from the normal throughput figures.
