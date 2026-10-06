# PERF12: serve existing source lookahead with two CPU workers

PERF11's canonical one-worker, 128-frame-chunk benchmark completed all 100
optimizer/scheduler/EMA updates on six NCCL ranks. After 60 warmup updates,
median maximum-rank time was 3.2162856163922697 s, mean 3.3010936256847345 s,
P90 3.5753183271735907 s and range 2.8189357281662524-4.561767173931003 s.
Nine of forty measured intervals exceeded 3.5 s. This still misses the declared
P90 budget. The 128-frame numerical comparison remains passed; it is not a
throughput acceptance.

The next execution candidate uses two spawned CPU materializers per rank and
epoch, serving only the prepared loader's already existing lookahead. Native
source planning/RNG and iterator advancement are unchanged. Each child receives
its own immutable source snapshot and HDF5 file pool. Returned Future handles
retain the original plan order, irrespective of completion order. CPU thread
count inheritance, pinning/H2D, no-CUDA/no-NCCL guards and epoch shutdown remain.
No prompt, query, history, loss or scientific module is removed or changed.

The canonical two-worker source passed the six-rank exact payload, CPU/CUDA RNG,
pinning, padded-end-state, two freshly rebuilt native epochs and explicit
partial-close fixture. Every captured worker exited with code zero. The test
asserts pool capacity two while permitting lazy creation of one or two children.

A separate full-model six-rank 100-update normal benchmark is running with
60 excluded warmup updates and the validated 128-frame visual execution chunks.
Three perf_counter host intervals are recorded without extra CUDA fences:
batch-ready, logical backward and post-backward. They exactly partition the
existing update interval, but are not pure GPU stage or network timings.
The backward interval includes existing gradient reduction and diagnostics;
asynchronous GPU work can cross host timestamp boundaries.

Formal training remains stopped pending the normal-throughput result. This
candidate doubles per-rank CPU source copies and may contend for CPU/memory;
it has no assumed speed guarantee.

Evidence root: /data/guanchenhao/ts_bpp/audit/perf08_20261006.
Receipts: six_gpu_canonical_process_visual128_benchmark100_v1_summary.json,
six_rank_canonical_two_source_fixture_v4_summary.json and
two_source_visual128_benchmark100_v1_launch.json.
