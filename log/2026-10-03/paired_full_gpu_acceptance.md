# Full-model paired GPU engineering acceptance

Status: PASSED one bounded full-model paired GPU engineering update; terminal exit0. This is not formal training or qualified scientific pair supervision.

This is a bounded engineering stress experiment, not formal training or scientific pair supervision. Two complete real TRAIN demonstrations are passed through the actual reviewed paired branch with explicitly synthetic compatibility flags. These flags are loss-only test inputs. No real pair manifest is qualified or admitted. Unknown effect, locator, boundary and quality labels remain unknown. No checkpoint, simulation action, privileged actor input or dataset download is produced.

The fixed configuration is one full-model bf16 optimizer update with native logical B100, U4, H16, query stride12, real eight-observation histories and microbatch1. The primary is the maximum TRAIN source in the complete pinned Chain contract; the alternate is the longest distinct TRAIN source of that same task. All query episodes exclude both prompt UIDs. Complete source prompts and native valid targets are retained.

The lifecycle reuses the accepted `tools/check_joint_logical_batch.py`: exact native model/config, TRAIN-only checkpoint normalizer (actor weights not restored), Adam, gradient clipping and native complete-model EMA. New instrumentation checks identical normalized action targets and diffusion noise/perturbation/timesteps, shared current encoding, separate runtime identities, both complete prompt memory gradients, supported invariance, finite nonzero lookup/action gradients, optimizer/EMA counts and allocator peaks. Unsupported paired execution is a terminal failure, not an accepted BC-only memory result.

## Frozen inputs and source

- Audit: `/data/guanchenhao/ts_bpp/audit/joint_paired_longest_B100_20261003_v1`
- Frozen source: `/home/guanchenhao/TS_BPP/run_sources/joint_paired_longest_B100_20261003_v1`
- 49 Python source files; full TS implementation plus four tool dependencies.
- Source receipt SHA256: `496f3c45129816261d81970e521efa68a54d39a6ae91a4101099d15160da748b`
- Prepared launch script SHA256: `928571dc39eae30cbbd3cb556cf656880e7ef79d9fbc31cc25c086835640684e`
- Native BPP commit: `ec29e62dde999ac3423df7d99a773c1dd28b480e`
- Complete causal Chain contract SHA256: `a851de0daedec09aec3cfa0f401ac972b9cce60be9ed4a374ae58c479239e9ef`
- Clock registry SHA256: `cc223433a252c70daa4fa83e244bb627448887100cc1f52d26fc315b37d44337`
- TRAIN normalizer checkpoint SHA256: `70eb084dcb7f9fb400260a9c6750d40b6f91baff3a589a05184461518800ec9e`
- Storage admission: actual `du -sb` occupancy plus conservative 2,000,000,000-byte reservation must fit the authorized 400,000,000,000-byte limit.
- SSH verified with current structured credential file; no credentials printed.
- GPU0-3 observed idle; GPU4-7 occupied by other jobs and left untouched. Launch tool rechecks GPU0 immediately before native imports and model preparation.

## Scoped validation

Three remote CPU tests passed in 0.007 seconds: alternate selection excludes the primary, other tasks and VAL; synthetic provenance preserves exact source/query clocks and receipt binding; wrong role, primary, alternate or supervision mode is refused. These tests do not establish full-model execution.

A preliminary shell quoting attempt for source freeze failed before Python executed. The corrected command created the fresh 49-file snapshot, and every frozen digest was checked before preparing the launch. No GPU run was started by the failed command and no duplicate output was created.

## Remaining limitations

Actual full-model paired update, peaks and visualization still pending at this checkpoint. Real process/current-condition compatibility, effect labels and calibration, paired DDP, scientific fitting, formal training and closed-loop success remain unverified.

## Reviewed first launch

The mandatory reviewer identified two operational issues before launch: setup failures after report creation did not set a terminal failure status, and the tool did not explicitly require a CUDA device. Both were corrected using the existing single failure boundary and a CUDA-only preflight check; no fallback or production implementation change was introduced. The reviewer confirmed no remaining HIGH/MEDIUM blocker and approved this single bounded measurement.

The source snapshot was refreshed before any GPU execution. `source_receipt_v2.json` SHA256 is `0c81aefd8ed2811fc976a2420a17e824a806b5a09d033493d4bd2e40d0933232`; it explicitly supersedes the first prelaunch receipt. All 49 frozen files were checked before launching. The scoped three CPU tests were rerun from the refreshed frozen snapshot and passed in 0.007 seconds.

Actual background launch UTC: 2026-10-02T17:26:56.210472+00:00. Shell PID3873890; Python PID3873891. The immediate process query verified the exact pinned command and a live Python process. No duplicate launch, process interruption or polling-timeout restart was performed.

## Terminal measured result

The same launched Python PID3873891 remained live during all polls and then exited. `exit_code.txt` is 0; final `results/report.json` status is `passed_native_size_engineering`; optimizer_steps=1 and ema_steps=1. The plot renderer also completed before terminal exit0. GPU0 subsequently returned to 0 MiB/0 percent; no other GPU job was changed. No second update was launched.

| Measurement | Actual result |
|---|---:|
| Full model parameters | 636,010,402 |
| Primary full physical rows / real actions | 477 / 476 |
| Alternate full physical rows / real actions | 333 / 332 |
| Logical rows / microbatches | 100 / 100 |
| Actual valid action targets | 6,400 |
| One optimizer+EMA update wall time | 334.9868110320531 seconds |
| PyTorch allocated peak | 38,019,087,360 bytes (35.41 GiB) |
| PyTorch reserved peak | 39,644,561,408 bytes (36.92 GiB) |
| Shared diffusion RNG checks | 800 |
| Diffusion prediction calls | 1,600 |
| Current-observation encodes | 800 (400 per measurement/replay pass) |
| Separate prompt runtime constructions | 400 |
| Finite nonzero lookup gradient tensors | 108 |
| Finite nonzero action decoder gradient tensors | 148 |
| Primary complete prompt memory gradient norm | 0.0036450291518121958 |
| Alternate complete prompt memory gradient norm | 0.0000325409127981402 |

The primary UID is `austinpatel/libero_gen_goal_chain_hdf5::demonstration_data/libero_goal_chain_selected_inverse_view/put_the_bowl_on_top_of_the_cabinet_and_then_put_the_wine_bottle_on_the_stove_demo.hdf5::demo_26`. The alternate is the same task's `demo_16`, selected by maximum complete length over the distinct TRAIN candidates. Full canonical source SHA256 values for both are in `report.json` / `synthetic_engineering_receipt.json`. No query UID equals either prompt UID.

| Loss | Raw component | Actual denominator | Configured weight |
|---|---:|---:|---:|
| action | 1.1644185626506804 | 6400 | 1 |
| invariance (synthetic compatibility stress) | 0.04948083046823738 | 6400 | 0.05 |
| selection | 0.8359374999999979 | 1 | 0.001 |
| match | 0 | 0 | 0.1 |
| boundary | 0 | 0 | 0.1 |
| locator | 0 | 0 | 0.1 |

Total weighted loss is 1.1677285416740923. Zero support for match/boundary/locator is explicit missing scientific supervision, not a passing test for those losses. Prompt-memory gradients are accumulated whole-objective gradients; the alternate branch receives its gradient through paired invariance. This measurement does not isolate the primary branch's invariance gradient from BC. The separate CPU regression already tested invariance-only gradients, but its scale differs from this full GPU stress.

All 49 frozen source hashes were rechecked after execution. Actor checkpoint weights were not restored; only the pinned TRAIN normalizer was loaded. No checkpoint or formal scheduler lifecycle was created. The native library emitted a warning about an unused general LIBERO dataset configuration path; the explicitly pinned canonical source dataset loaded successfully. The warning remains in stdout evidence and was not patched away.

Storage occupancy before launch was 188,033,978,176 bytes; after the compact remote report and plot was 188,034,119,043 bytes, both below 400,000,000,000 bytes. These occupancy checks are scoped to `/data/guanchenhao/ts_bpp` and do not claim the size of unrelated environments/caches or total disk capacity.

## Final artifact integrity and synchronization

- Executed source receipt v2 SHA256: `0c81aefd8ed2811fc976a2420a17e824a806b5a09d033493d4bd2e40d0933232`
- Executed owned tool SHA256: `6f465ff93e8d88e2d8187418df24be7a9a10fec5599e4a140512c541e8d9edd2`
- Terminal report SHA256: `c861b6e918af1567c55ef3524f9d92e79dd4bab934251c3751ab1a66ba71a3f4`
- Debug plot SHA256: `153c7fa7baa9803232771dd9c5fbaa8019c6117d36d04208db159c2b3db7269a`
- Result summary SHA256: `53b299c752214a8371f35e0735b818ac6425b993979164c1522c7c6c2ac4eea4`

Only the two owned code files and five compact result/source/test/plot artifacts are stored locally. The local artifacts' SHA256 values and owned source file digests were checked against the terminal remote receipts. The approximately77KiB plot was opened and visually inspected: it displays allocator peaks, both prompt gradient norms and actual per-loss support, and explicitly labels the synthetic engineering scope. No weights, datasets, trajectories or large source data were downloaded. An attempted multi-remote-source copy was rejected by the transfer client before copying; individual scoped copies succeeded and were verified.

The English log is synchronized to `/home/guanchenhao/TS_BPP/log/2026-10-03/paired_full_gpu_acceptance.md` and `/home/guanchenhao/log/2026-10-03/paired_full_gpu_acceptance.md` after the final result.

## Limits after this acceptance

This proves that this exact full model and real two-prompt input can execute one finite bf16 B100 logical update through the paired branch on GPU0 with native EMA. It does not prove steady-state optimizer memory over later updates, DDP, throughput over the full task suite, scientific compatibility or path-invariance learning, supervised effect/locator losses, calibrated deployment, formal epoch training or closed-loop task/recovery success. Real P/W effect-reference binding and qualified paired supervision remain separate work. The reported335-second update is an engineering measurement for this fixed batch, not a whole-run completion-time forecast.
