# PERF11 fixed-plan CPU source process diagnostic

This is an execution optimization. The local main module now uses the tested
spawned CPU source worker; the server main is awaiting guarded synchronization.
No new scientific
module, input, objective, loss coefficient, threshold or checkpoint protocol is
introduced. Formal long training has not restarted.

The parent retains native prompt/query selection, RNG order and Accelerate
lookahead. One spawned CPU worker per rank receives the source once per epoch
and materializes immutable plans. The parent retains configured pinning and
device transfer. The worker inherits the actual parent's CPU thread count and
rejects CUDA or distributed initialization. Each epoch closes its worker and
rebuilds its native shuffled source snapshot.

Two real batch100 payload comparisons passed exact equality against serial
materialization; parent Torch/NumPy/Python RNG states were unchanged. This check
used the real parent's four CPU threads. Source serialization was 314,344,468
bytes; repeat materialization was 2.78419 s. It is a CPU data check, not a model
throughput result.

The first six-rank synthetic-source fixture failed RGB equality when the parent
used one CPU thread and the child used four. The maximum difference was
1.1920928955e-7. This failed receipt is retained. The corrected worker inherits
the parent's actual CPU thread count. Its second six-rank run passed full GPU
batch-tree equality with zero tolerance, parent CPU/CUDA RNG checks, native
epoch reconstruction, 67 pinned tensor leaves per batch, padded end flags and
worker shutdown over two epochs. Thirteen source batches become eighteen
globally padded batches, three per rank. This is source/lifecycle evidence.

A full six-rank 100-update benchmark completed on GPUs 0-5, excluding 60
warmup updates and retaining the original per-rank batch100, three alignments,
single query forward, optimizer, scheduler and complete model EMA. Its wrapper
records the diagnostic factory and exact tool hashes explicitly. Median maximum
rank interval was 3.253449389943853 s, mean 3.3212838729145004 s, P90
3.761225765105337 s and range 2.770400719717145-3.897436131257564 s. Ten of forty
measured intervals exceeded 3.5 s. This improves over the thread's 4.40575 s
median but still fails the declared P90 budget. All six ranks completed exactly
100 optimizer/scheduler/EMA updates; the job and its child processes exited.

The canonical source module was tested directly in a fresh six-rank fixture.
Both complete epochs passed the same exact source/RNG/pinning/end-state checks.
An additional partial iterator was explicitly closed after its first batch;
the pool was cleared and its sole worker joined with exitcode zero on every
rank. Four existing focused source-read tests also passed. No arbitrary crash
cleanup or learned task-success claim follows from this scoped lifecycle check.

A separate real batch100 numerical check now compares the original 64-frame
visual execution chunks with 128-frame candidate chunks. It asserts the same
physical-source counts, augmentation parameter hashes and ending CPU/CUDA RNG,
then applies the unchanged original loss/support/gradient/AdamW/EMA tolerances.
The numerical check passed all original tolerances. No raw/clipped gradient,
parameter or production EMA coordinate failed; maximum parameter/EMA difference
was 5.976541433483362e-5. Ending CPU Torch/CUDA Torch/Python/NumPy RNG hashes and
the physical-source/augmentation identity assertions also passed. Losses were
3.2082948684692383 (reference64) and 3.2082947666645047 (candidate128).
The two un-warmed isolated forward/backward spans are not throughput evidence.
A new canonical-module six-rank 100-update benchmark is running with explicit
--checkpoint-frames128. The candidate has not passed speed or formal training yet.

Evidence root: /data/guanchenhao/ts_bpp/audit/perf08_20261006.
Receipts: real_source_spawn_v1_results.json,
six_rank_source_spawn_fixture_v2_summary.json and
source_process_benchmark100_launch.json.
Additional receipts: six_gpu_source_process_benchmark100_v1_summary.json,
six_rank_canonical_process_fixture_v3_summary.json and
canonical_process_focused_tests_v1.log. Visualization: perf11_process_timing100.png.
