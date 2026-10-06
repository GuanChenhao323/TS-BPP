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
A separate six-rank 75-update phase diagnostic completed with explicit CUDA
fences; it is not a fair normal-throughput measurement. Its communication phase
includes packing and waiting for other ranks; batch-ready time includes callback
tail, loader waiting, pinning and H2D. Compare aligned whole-step timelines, not
the sum of unrelated per-phase rank maxima.

For updates 61-75, select each maximum whole-step rank and preserve that rank's
phase timeline. The resulting mean phase seconds are 0.13819 batch-ready/H2D,
3.87344 forward/backward before gradient mean, 0.31166 gradient mean/rank wait,
0.16502 gradient diagnostics and 0.07038 optimizer/scheduler/EMA. Individual
phase means add to the mean selected timeline; they do not add to its median.
Thus remaining normal-throughput overhead cannot be attributed primarily to
exposed data waiting or NCCL on the basis of these measurements. The forward/
backward span still includes CPU dispatch and device waits, not only GPU kernels.

A further diagnostic completed 65 optimizer/EMA updates on all six ranks and
recorded one rank-zero CPU/CUDA trace at update61 after 60 warmup updates. Trace
export delayed other ranks/update62, so its enclosing speed summary is diagnostic
only. The 205,502,415-byte raw trace stays on the server; only summaries and a
figure are downloaded.

Merging CUDA activity intervals gives 1.23794 s union within a first-to-last
GPU span of 5.24164 s (23.62%). Model/copy union is 1.21313 s and NCCL kernel
union 0.02481 s. This single profiled percentage is not normal-training GPU
utilization. The trace has 75,681 kernel events and 75,103 cudaLaunchKernel calls.
This supports investigating fragmented operations/dispatch rather than assuming
the GPU is continuously computing. Operator device times are not summed as busy
time, and NCCL intervals are not described as pure network bandwidth.

943 IndexBackward calls occur. Autograd sequence matching attributes 848 to
forward operations inside query DDP (which includes CRPA computation) and 95 to
the preceding prompt/visual frontier; this is temporal attribution, not proof
of a specific source function. A compiled single-band lattice prototype passed
five small shape comparisons but stopped at the compiler's eight-graph cache
limit on shape 5x1. Warm forward/backward speedups were about 1.8x for the three
larger tested shapes; this is not a full-model speedup. Untested extreme-score
cases remain unverified. The prototype is not adopted in production.
Its first attempt failed because the
system runtime driver has libcuda.so.1 but no linker libcuda.so name. A scoped
compiler LIBRARY_PATH links the existing verified real driver in the audit
directory; no system driver or training source was modified.

The next diagnostic isolates source materialization from the training Python
process using one spawned CPU worker per rank and epoch. Source selection and
RNG draws remain in the parent; only fixed plans are materialized in the child.
The parent keeps the existing Accelerate lookahead, pinning and H2D path.
An actual real batch100 passed two exact serial-versus-spawn payload comparisons
and unchanged parent CPU RNG checks. The source serializes to 314,344,468 bytes
once per worker; the repeated CPU materialization took 2.78419 s. This is not
model throughput evidence.

The first six-rank loader fixture failed exact RGB equality at about one FP32
epsilon when parent and worker used different CPU thread counts (one and four).
The worker now inherits the actual parent count. The second fixture passed on
all six NCCL ranks: two freshly rebuilt native epochs, full GPU payload equality,
CPU/CUDA RNG draws, 67 pinned leaves per batch, padded end flags and closed
workers. Both attempts and their source versions remain separate receipts.
A 100-update full-model six-rank process-loader benchmark is running separately;
no production source or formal long-run training has been changed by this probe.

Receipts: real_batch100_perf10_pool_acceptance.json,
six_gpu_perf10_pool_benchmark100_summary.json and perf10_pool_regression_v2.log.
Visualization: perf10_timing100.png. Candidate source and full remote evidence
are under /home/guanchenhao/TS_BPP_perf08_review and
/data/guanchenhao/ts_bpp/audit/perf08_20261006 respectively.
