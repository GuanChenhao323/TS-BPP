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

A separate full-model six-rank 100-update normal benchmark completed with
60 excluded warmup updates and the validated 128-frame visual execution chunks.
Three perf_counter host intervals are recorded without extra CUDA fences:
batch-ready, logical backward and post-backward. They exactly partition the
existing update interval, but are not pure GPU stage or network timings.
The backward interval includes existing gradient reduction and diagnostics;
asynchronous GPU work can cross host timestamp boundaries.

Selected execution completed all 100 optimizer/scheduler/EMA updates per
rank. After 60 warmup updates, maximum-rank median was 3.198761297855526 s,
mean 3.2062272738548927 s, P90 3.4369530538097024 s, minimum
2.7564095919951797 s and maximum 3.6766807879321277 s.
Three of forty measured intervals exceeded 3.5 s. The P90 budget passes,
with those excursions disclosed; every-update compliance is not claimed.

Fresh formal seven-epoch W-CRPA Chain training started in the background on
physical GPUs 0--5 at 2026-10-06T06:40:25Z (launcher PID 178703), using frozen
source de35cf56231335b002f02528ad1ea51213f65504. At
2026-10-06T06:44:25Z all six ranks had completed 16 actual optimizer updates,
with finite losses and no completed epoch. The successful benchmark's entire
executed implementation package matches the frozen formal package. The
model, training, optimizer and selection configs are unchanged. CPU source
workers2 and visual execution chunks128 are recorded execution choices.
Final full-model EMA, three training prompts, all losses and sparse causal
history remain intact. The original full gradient checks are retained;
an untested further diagnostic optimization was not adopted.

Run: /data/guanchenhao/ts_bpp/runs/ts_bpp_W_CRPA_chain311_7epochs_seed0_20261006_perf12_6gpu.
Frozen source: /home/guanchenhao/TS_BPP/run_sources/ts_bpp_W_CRPA_chain311_7epochs_seed0_20261006_perf12_6gpu.
This is a fresh initialization, not a continuation of the killed old job or
the bounded benchmark weights. The earlier PERF11 prepared run did not train.
Formal steady-state timing and scientific effectiveness remain separate
from the successful bounded benchmark and verified startup.

Evidence root: /data/guanchenhao/ts_bpp/audit/perf08_20261006.
Receipts: six_gpu_canonical_process_visual128_benchmark100_v1_summary.json,
six_rank_canonical_two_source_fixture_v4_summary.json and
two_source_visual128_benchmark100_v1_launch.json,
six_gpu_two_source_visual128_benchmark100_v1_summary.json,
perf12_formal_config_diff.json, perf12_formal_start_receipt.json and
perf12_timing100.png.

### Formal run: first 100 actual updates

All six production ranks completed at least 100 actual optimizer updates;
training continues in the background. Using the native runner's existing
wall-clock timing and excluding updates 1--60, the maximum rank across
updates 61--100 had median 3.1595410 s, mean 3.1863174 s, nearest-rank P90
3.4261456 s and range 2.8029397--3.6604190 s. Two of forty updates exceeded
3.5 s. This independent production observation agrees with the bounded
benchmark's scale; neither result guarantees every update below 3.5 s.

The native timer measures previous optimizer/EMA end to current optimizer/EMA
end, including the previous callback/logging and current data, forward and
backward work. It introduces no diagnostic fences. It is distinguished from
the synchronized bounded benchmark timer. At update100 all six ranks had
finite model-group gradients and finite losses, from 0.7536221 to 0.8100024.
No epoch was complete; decreasing training loss is not closed-loop success.

Receipts: log/2026-10-06/perf08/perf12_formal_100_update_observation.json and
perf12_formal_100_update_observation.png.
