# Complete-contract longest TRAIN prompt: native B100 engineering evidence

Completed on 2026-10-02. This is a memory/gradient/optimizer/EMA acceptance check,
not full TS-BPP benchmark training or a LIBERO success-rate experiment.

## Source and selection

`tools/check_joint_logical_batch.py::maximum_train_source` selects the maximum
TRAIN length from the entire pinned causal contract and requires identical
registry UID coverage and source role/length metadata. It never selects a VAL
episode as a prompt. Five source-selection tests passed locally and remotely.

The pinned Chain contract contains 7,775 episodes (6,220 TRAIN and 1,555 VAL),
SHA256 `a851de0daedec09aec3cfa0f401ac972b9cce60be9ed4a374ae58c479239e9ef`.
The timing registry SHA256 is
`cc223433a252c70daa4fa83e244bb627448887100cc1f52d26fc315b37d44337`.
These retain the explicitly reviewed source-stratum R1 assumptions. They do not
generate semantic supervision or independently verify all RGB timestamps.

The maximum TRAIN prompt has 477 physical rows / 476 real actions:
`austinpatel/libero_gen_goal_chain_hdf5::demonstration_data/libero_goal_chain_selected_inverse_view/put_the_bowl_on_top_of_the_cabinet_and_then_put_the_wine_bottle_on_the_stove_demo.hdf5::demo_26`.
The check loads all twenty TRAIN demos of this same task and selects one hundred
native query starts from other episode UIDs. Starts reserve complete eight-row
histories and U=4, H=16 real targets at stride twelve. Each update has exactly
6,400 valid action targets; no prompt truncation or fabricated endpoint is used.

Forty-eight small executed source files were hash-checked and frozen at
`/home/guanchenhao/TS_BPP/run_sources/joint_logical_batch_longest_B100_20261002_v1`.
Source receipt SHA256:
`48ad77b1d4fd1d04754ab7d03dbdd320f054719da6c78e463e407689cf42911a`.
Historical short-prompt sources and outputs were not changed.

## Actual completed execution

Evidence directory:
`/data/guanchenhao/ts_bpp/audit/joint_logical_batch_longest_B100_20261002_v1`.
Shell PID 3388615 and worker PID 3388616 are terminal. Recorded exit code is zero.
The report status is `passed_native_size_engineering`, with two optimizer and
two native EMA updates. The complete model has 636,010,402 parameters. It uses
native bf16, Adam, clipping and the existing TRAIN normalizer; trained actor
checkpoint weights are not loaded. No checkpoint is saved.

| Update | Seconds | CUDA allocated peak bytes | CUDA reserved peak bytes | NVML current MiB |
| --- | ---: | ---: | ---: | ---: |
| 1 | 233.003857 | 35,303,087,616 | 37,021,024,256 | 35,845 |
| 2 | 232.827971 | 40,483,769,344 | 41,007,710,208 | 39,647 |

Both updates have finite gradients, 108 nonzero prompt-lookup gradient tensors,
148 nonzero action-decoder gradient tensors and 6,400 valid action targets.
Microbatch size is one: one hundred backward pieces accumulate into each
logical B100 optimizer update. Prompt encoding is shared within each pass.
The model and logical batch are not reduced. The measured throughput is slow;
this is not an accepted full-run time estimate or a best-throughput claim.

Allocator measurements are per-update peaks. NVML values are samples after the
updates, not NVML peak measurements. The plot's capacity reference is nominal.

`results/report.json` SHA256:
`272ed39ff83485d773353e0c6ad9e0744068ad1f233f1f12e8708e857bc83aad`.
`results/steps.jsonl` SHA256:
`748c2bd23ae5b27671a4674dcd8fdb636b2d3ad6a0661f2d26d5a1066dd5f246`.
Rendered `memory_time.png` SHA256:
`bc067d332eb55663f6b5d1de9cfca22e85250d3bcb0f809a2294a0791a22f225`.
The small image and compact result summary were copied locally and visually
inspected; no HDF5 datasets or weights were downloaded.

![Maximum TRAIN prompt memory and timing](../../audit/joint_logical_batch_longest_B100_20261002_v1/memory_time.png)

## Remaining acceptance scope

Action and selection losses are active. Match, boundary, locator and invariance
support are zero in this check because no reviewed supervision/pairs were
supplied. Nonzero lookup gradients do not prove those supervised heads learned.
The check does not cover all scientific losses simultaneously, two compatible
prompt graphs, calibrated online history, full-model distributed execution,
long-run host memory, held-out tasks or closed-loop recovery. Formal full
TS-BPP training remains unstarted. The eight-episode P physical-reference
bundle is reported separately and must not be used as a recovery success claim.

Independent mandatory review approved source selection, launcher and renderer.
No scientific rule, confidence threshold or success criterion was relaxed.
