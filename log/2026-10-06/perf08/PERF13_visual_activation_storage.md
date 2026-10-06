# PERF13: visual activation retention on spare GPUs 6 and 7

Decision: retain the running PERF12 six-GPU training. The candidate was tested,
but not deployed. The declared decision criterion was at least 15 percent
reduction in both median and mean update time, with an improved P90.

Only the visual activation-checkpoint wrapper was removed in the candidate.
The same 128-frame backbone batches, episode/camera/view augmentation, causal
inputs, three prompts, objectives, masks, detach rules and weights were kept.
No model parameter, supervision or epoch changed.

The independent reference visual file was taken from the actual frozen
PERF12 source, SHA256:
4b172129d5bd9e9566a7d9705878142c849727725fad6237f21121442cd7b2c5.
Candidate visual SHA256:
e8d18de8d6d98f6b6f2efa7b6281cc3dbd3f98def13f2d48a778cc4aed4ebb1c.

## Real CUDA batch100 numerical check

The complete native TRAIN triplet batch passed the unchanged loss, effective
denominator, physical-source/augmentation and end CPU/CUDA/Python/NumPy RNG
checks. All 639,952,270 gradient coordinates and 639,952,546 parameter/EMA
coordinates were within the existing tolerances, with zero mismatches.
Raw gradient relative L2 was 0.0004205457; maximum raw-gradient absolute
difference was 0.00048828125. Maximum parameter and EMA absolute difference
was 0.0000576118. This is bounded numerical agreement, not bitwise equality.
Neither test loss nor agreement establishes task success.

An expanded invocation ran 92 regressions: 90 passed and two errored in an
old two-prompt fixture that supplies no independent alternate prompt. The two
errors reproduced unchanged on the frozen reference implementation. Tests,
fixture expectations and source checks were not relaxed. Two earlier setup
attempts failed before model execution because the frozen snapshot omitted
test modules and a required root CRPA config; both failed receipts remain on
the server. The successful test uses existing main tests and exact frozen
config copies.

## Matched two-GPU timing

Each version ran 100 actual optimizer/scheduler/EMA updates on physical GPUs
6 and 7. Warmup updates 1--60 were excluded. Batch100 per rank gives global
batch200. Native optimizer scaling/scheduler use actual world2 in both cases;
these results are not six-GPU production speed.

| Maximum-rank update metric | Checkpoint128 | Retained activations128 |
| --- | ---: | ---: |
| Median seconds | 3.2974761 | 3.0097812 |
| Mean seconds | 3.3141098 | 3.0094067 |
| P90 seconds | 3.8973121 | 3.5671609 |
| Maximum seconds | 4.2420897 | 3.8653142 |
| Peak allocated GPU GiB | 26.96 | 68.80 |

Median time decreased 8.72 percent, mean time 9.19 percent and P90 time
8.47 percent. Both versions completed all updates. All 200 aligned rank
updates have identical prompt/query identities, action-target counts,
physical-frame groups, augmentation hashes and backbone frame counts.

The reduction misses the predeclared 15 percent criterion while activation
memory rises about 2.55 times. Do not interrupt the real training for this
candidate. It does not prove unused GPU memory is the dominant remaining
bottleneck, and no six-GPU retained-activation speed is claimed.

## Production disposition

The actual PERF12 six-GPU source and configuration were never modified or
interrupted. At the decision snapshot all six ranks had completed 1,867
optimizer updates in epoch zero. The local main visual file was restored
exactly to its committed checkpoint implementation. The tested retained
file is saved separately as reproducibility evidence. Diagnostic tools now
record explicit two/six-rank budgets and independent reference source hashes.
GPUs6 and7 were verified free after the bounded jobs exited.

Server comparison:
/data/guanchenhao/ts_bpp/audit/perf08_20261006/perf13_two_gpu_comparison_v4.

Local evidence: perf13_visual_storage_decision.json,
perf13_real_batch100_acceptance.json, perf13_focused_regression.log,
perf13_unchanged_pair_test_baseline.log,
perf13_tested_retained_temporal_visual.py and
perf13_visual_storage_comparison.png.

### ENG-20261006-PERF13-FUTURE-01: user-approved future execution default

The user approved retained visual activations for subsequent new training on
2026-10-06. Main-source StepVisualBatch.encode now directly executes the same
frame chunks without visual activation checkpoint recomputation. Preparation
freezes this main implementation into each new run and binds its source hashes.
The adopted file is exactly the tested PERF13 candidate, SHA256
e8d18de8d6d98f6b6f2efa7b6281cc3dbd3f98def13f2d48a778cc4aed4ebb1c.
No input, augmentation, module, loss, supervision, training budget or final-EMA
rule changes. The historical chunk-size setting still controls visual batching.

The earlier 15-percent adoption criterion no longer determines the default for
future new runs: this is an explicit user decision after the measured 8.72-percent
median reduction and 68.80-GiB peak allocation were reported. These are two-rank
measurements; six-rank retained-activation throughput is not yet measured.

The ongoing PERF12 six-rank run remains on its original frozen checkpointed
visual source (SHA256
4b172129d5bd9e9566a7d9705878142c849727725fad6237f21121442cd7b2c5).
Do not change that frozen source or migrate its recovery identity. The previous
PERF13 rejection below is preserved as historical evidence.

At 2026-10-06 16:46:55 Asia/Shanghai, all six ranks had completed 2,296 of
4,354 first-epoch updates. The latest 100 aligned maximum-rank intervals averaged
3.19394 seconds (median 3.17441, P90 3.46112). Remaining optimizer time was
estimated at 6,573 seconds, with completion near 18:36 Asia/Shanghai.
Validation and state/checkpoint saving follow; their first-epoch durations have
not yet been measured and are not included in that optimizer-only ETA.
