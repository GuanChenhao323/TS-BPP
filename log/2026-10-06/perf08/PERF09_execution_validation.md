# PERF09 execution validation

The stopped formal run was not resumed. PERF08 and PERF09 are execution changes;
no prompt count, actor prediction, loss, label, history, threshold, training epoch
or final-EMA rule has been removed or changed.

## Implemented

- Group native comparison-reference reads while retaining source/row validity.
- Batch equal-length independent prompt chunks without cross-chunk attention.
- Keep randomized source planning on the loader thread and materialize immutable
  plans on one CPU thread, using only the prepared loader's existing lookahead.
- Restore configured CUDA pinning on actual resolved tensor payloads before H2D.

## Completed validation

Seven focused regressions passed in the actual server environment, including
CUDA BF16 chunk gradients and parameter updates. A real native TRAIN batch100
passed the ordinary weighted joint-backward numerical reference with zero
mismatching gradient/parameter/production-EMA coordinates at unchanged tolerances.
Maximum parameter and EMA difference: 5.905749276280403e-5.

Two actual CUDA payload transfers each had all 67 tensor leaves pinned.
Six actual NCCL ranks also passed two complete synthetic uneven loader epochs:
13 outer source batches padded to 18 globally, 3 local batches per rank. Source
and full input trees, CPU/CUDA RNG with intervening simulated draws, original
last-batch flags, and executor closure/recreation matched the native loader.
The loader fixture does not establish real W target quality or model convergence.

Six GPUs 0-5 each completed 40 full optimizer/scheduler/EMA updates, local batch100
and global batch600. After 10 warmup updates, the 30 maximum-rank intervals were:

| Measurement | Seconds/update |
|---|---:|
| Median | 5.10721 |
| Mean | 5.46701 |
| P90 | 6.81604 |
| Minimum | 4.11058 |
| Maximum | 7.92827 |

The intervals decreased during the run, so these are not claimed stable
throughput. A fresh 100-update measurement also completed on all six ranks.
After sixty warmup updates, the final forty maximum-rank intervals had median
4.54479 s, mean 4.56483 s, P90 4.93464 s and range 4.05943-5.09812 s. Every
optimizer and production EMA reached step100. The later measurement is more
settled, but still misses the 2-3.5 seconds/update target. No formal training
restart or completed epoch is claimed.

Source/reference: `six_gpu_perf09_benchmark100_summary.json`.
The next independent candidate batches equal-support evidence pooling windows;
it is not included in the PERF09 timing above or claimed validated by that run.

## Evidence boundaries

Earlier PERF08 six-rank measurement: median 7.96424 seconds/update. The new
40-update measurement improves its median by about 35.9%, but does not establish
the requested speed budget. Prompt lengths and task/source patterns vary.

Broad legacy regressions retain a pre-existing invalid pair-fixture error:
`test_actual_pair_adapter_loads_complete_alternate_and_reserves_two_train_UIDs`.
Four reported errors in the expanded 156-case run repeat that same fixture;
the repository is not claimed globally test-clean. Source eligibility was not
relaxed to accommodate it.

Static code review found no blocking change; its lost-pin-memory finding was
fixed and verified on actual CUDA. Extended timing and the remaining execution
bottlenecks still require measurement, without attributing all delay to NCCL.

Remote audit: `/data/guanchenhao/ts_bpp/audit/perf08_20261006/`.
Main source: `/home/guanchenhao/TS_BPP`.
Benchmark source: `/home/guanchenhao/TS_BPP_perf08_review`.
Local main: `D:\000\college\robot\idea\TS_BPP`.
