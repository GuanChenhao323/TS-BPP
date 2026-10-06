# PERF10 independent evidence pooling: execution validation

The server remains reachable using the configured project credentials. This
record supersedes the mistaken access-failure report; no password is recorded.

Equal-token-count state/transition windows now share only the independent MHA
batch axis. Selected evidence, order, positional keys, gated values, log bias,
empty-support semantics and gradients are retained. No CRPA formula, supervision,
threshold, loss coefficient, data sampling, epoch or final-EMA protocol changes.

The server passed 20 focused tests (17 existing prompt contracts and three
independent serial-reference comparisons, including actual CUDA BF16). The
original formula computes gate logarithms in FP32, so the CPU double gate-gradient
test alone uses 8*FP32 epsilon scaled by reference gradient magnitude. All other
double checks remain at 1e-10; production update tolerances are unchanged.
The first test-assumption failure remains in perf10_pool_regression_v1.log.

A real LIBERO TRAIN batch100 passed the complete model direct-joint-versus-fast
loss/support, raw/clipped gradient, AdamW and production EMA acceptance. Maximum
parameter/EMA difference was 5.953258369117975e-5; no coordinates failed.

Six actual NCCL ranks on GPUs 0-5 completed 100 optimizer/scheduler/EMA updates
each, per-rank batch 100 (global 600). After 60 excluded warmup updates, the
40 maximum-rank update intervals had median 4.405754365492612 s, mean
4.451631197787355 s and P90 4.730127791874111 s. The range was
4.022844391409308-4.91952515905723 s. PERF09 under the same measurement protocol
had median 4.544788047438487 s and P90 4.93464287603274 s. These are bounded
training-update benchmarks, not complete epochs or rollout success evidence.

The 3.5 s/update upper limit remains unmet. Formal long training is stopped.
A separate six-rank 75-update phase diagnostic is running with explicit CUDA
fences; it is not a fair normal-throughput measurement. Its communication phase
includes packing and waiting for other ranks; batch-ready time includes callback
tail, loader waiting, pinning and H2D. Compare aligned whole-step timelines, not
the sum of unrelated per-phase rank maxima.

Receipts: real_batch100_perf10_pool_acceptance.json,
six_gpu_perf10_pool_benchmark100_summary.json and perf10_pool_regression_v2.log.
Visualization: perf10_timing100.png. Candidate source and full remote evidence
are under /home/guanchenhao/TS_BPP_perf08_review and
/data/guanchenhao/ts_bpp/audit/perf08_20261006 respectively.
