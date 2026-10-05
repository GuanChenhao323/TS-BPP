# Native B100 engineering check and complete Chain timing registry

This entry records engineering evidence. Formal TS-BPP training and LIBERO
success-rate evaluation have not been established by these checks.

## Completed single-GPU check

Tool: `tools/check_joint_logical_batch.py`. Frozen source:
`/home/guanchenhao/TS_BPP/run_sources/joint_logical_batch_B100_20261002_v1`.
The v2 launcher reuses this unchanged frozen tool and package.

The first launch failed before any optimizer update because the offline cache
environment was missing. Its failed receipt is preserved under
`/data/guanchenhao/ts_bpp/audit/joint_logical_batch_B100_20261002_v1`.
The second launch uses the existing Hugging Face, Torch, XDG and LIBERO caches;
no weights or datasets were downloaded. Its shell and worker are terminal,
and its recorded exit code is zero.

Evidence directory:
`/data/guanchenhao/ts_bpp/audit/joint_logical_batch_B100_20261002_v2`.
`results/report.json` SHA256:
`603d6faccaa1a46fa8254502ffd8b977ca6196865614eff2f5f54b44629571f5`.
`results/steps.jsonl` SHA256:
`d83c1e1e4bebd311b5b9cb79ceb16bb05827fada0b8a4cdcedae8b206a9880b3`.

The complete 636,010,402-parameter model, native Adam optimizer and EMA completed
two updates with logical batch size 100, microbatch size 4, U=4, H=16 and
query stride 12. Both updates had finite gradients, 108 nonzero lookup gradient
tensors and 148 nonzero action-decoder gradient tensors. Optimizer and EMA
counters both equal two. No checkpoint was saved.

| Update | Seconds | Allocated peak bytes | Reserved peak bytes | NVML current MiB |
| --- | ---: | ---: | ---: | ---: |
| 1 | 47.367688 | 61,061,533,184 | 66,955,771,904 | 64,393 |
| 2 | 45.364962 | 66,206,137,344 | 68,144,857,088 | 65,527 |

Allocator values are measured peaks. NVML values are samples after each step,
not whole-run peaks. The rendered capacity line is explicitly nominal.
`memory_time.png` was rendered and visually inspected; SHA256:
`77e50b66620bf33944f1f58d00c511ade80dd84c26c012b403285717c0432398`.
Only this small image and compact summary were copied locally.

Scope: three reviewed TRAIN stove demonstrations; complete selected prompt has
89 stored rows and each update has 4,340 valid action targets. Labels for
effect, locator and invariance losses are absent here. This check does not
establish full-suite memory capacity, held-out accuracy or recovery success.

## Complete Chain timing registry

Production provider:
`implementation/tsbpp/canonical_clock_registry.py::ReviewedCanonicalClockProvider`.
Preparation tool: `tools/prepare_joint_clock_registry.py`.
Registry:
`/data/guanchenhao/ts_bpp/audit/canonical_clock_registry_20261002_v1/chain311_clock_registry.json`.
SHA256: `cc223433a252c70daa4fa83e244bb627448887100cc1f52d26fc315b37d44337`.
Preparation exited zero: 7,775 episodes, including 6,220 TRAIN and 1,555 VAL.
The provider binds role, source manifest, index arrays and actual saved 20Hz
clock. It declares the existing reviewed R1 observation/execution assumptions;
it does not generate semantic labels or verify imitation quality.

Twenty-two targeted canonical batch/clock tests passed in 62.989 seconds.
Test evidence:
`/data/guanchenhao/ts_bpp/audit/canonical_clock_registry_20261002_v1/tests.log`.
Mandatory independent review approved the provider and preparation tool.

The longest TRAIN episode in this registry has 477 rows:
`austinpatel/libero_gen_goal_chain_hdf5::demonstration_data/libero_goal_chain_selected_inverse_view/put_the_bowl_on_top_of_the_cabinet_and_then_put_the_wine_bottle_on_the_stove_demo.hdf5::demo_26`.
Therefore the 89-row B100 check cannot be treated as the maximum-prompt memory
acceptance gate. Maximum-prompt, full-model distributed and complete supervised
loss checks remain required before claiming formal readiness.

## Current resource authorization

The user-authorized storage ceiling is 400,000,000,000 bytes. A live directory
measurement after these checks was 188,009,965,319 bytes, leaving approximately
212 GB within that project budget. This is budget headroom, not a filesystem
free-space guarantee. All eight GPUs were idle at that snapshot.

