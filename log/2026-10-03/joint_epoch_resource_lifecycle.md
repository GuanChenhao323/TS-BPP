# Joint epoch resource lifecycle audit - 2026-10-03

This is a completed read-only resource observation with preserved failed audit attempts. The first executable audit exited 1 after completing 13 tiny TS/native-workspace epochs: its assertion incorrectly required every Adam parameter's step count to equal the global optimizer count. A separate reviewed interpretation and canonical-only supplement completed with exit 0. The original failed report/source/log remain unchanged. No production lifecycle, configurations, private Accelerator fields or scientific label semantics were modified.

## Measured native lifecycle

The exact existing `JointWorkspaceTests` tiny real TS model and raw synthetic data ran through `ResumableJointTrainPolicyWorkspace` and the native epoch loop for all 13 complete epochs. There were three TRAIN and two validation batches per epoch, workers = 0, microbatch = 1. This is an engineering fixture, not formal LIBERO training or a success-rate measurement. Thirteen epochs cover the longer requested Combination lifecycle; the seventh epoch also provides the Chain-duration boundary, without claiming benchmark data equivalence.

Public workspace hooks added weak-only observations. No loader, array, model or tensor was retained by the observer. Source indexing and loader allocation were observed through weak references; read-only Accelerator registry inspection was explicitly permitted. Five scoped observer/counter tests passed both before the original measurement and after the assertion correction.

- Completed epoch counters: 1 through 13. Global optimizer and native complete-model EMA counters: 3 through 39, exactly three updates per epoch.
- Scheduler `last_epoch`: 3 through 39; `_step_count`: 4 through 40; final learning rates: zero. The warmup/cosine scheduler was created once by the native loop for 39 total updates.
- All 13 epoch-start hooks observed cleared validation objectives and no previous validation summary. Every epoch produced finite, nonempty, support-weighted raw-model validation; EMA was restored before the epoch-end observation. Validation support was action = 128 and selection = 2 per epoch; match/boundary/locator/invariance support remained zero.
- Terminal Adam parameter state steps were `[33, 37, 38, 39]`. These are per-parameter participation counts, not global optimizer counts. Adam advances only parameters whose gradient is present. They do not prove every head participated in every update. The corrected audit requires positive integer steps bounded by the global count, with maximum equal to the global count, and preserves all unequal observations.
- Accelerator's registered prepared TRAIN loader count and weakly live TRAIN loaders increased from 1 to 13. VAL retained only its current prepared loader at epoch ends. Raw DataLoader objects were not retained. The raw fixture uses shared mutable datasets, so only the current two source order arrays remained live: 40 bytes total.
- `/proc/self/status` RSS rose from 1,167,953,920 to 1,170,432,000 bytes between first and final epoch ends: +2,478,080 bytes. Open FDs stayed at 14; no child processes existed. The final value includes native final-checkpoint activity. The separate Linux resource peak value is retained in the raw report, not conflated with this RSS measurement.
- After `workspace.run()` returned and garbage collection ran, Accelerator was no longer live, all observed prepared/raw loaders were dead, and observed index arrays were dead. This rules out an observed cross-run retention in this fixture, while proving within-run retention.

## Actual canonical indexing evidence

A separate experiment instantiated the existing tiny compressed HDF5 fixtures and the actual `CanonicalJointBatchAdapter`, `JointBatchedByTaskDataset` and `JointValidationDataset`. It created 13 canonical metadata generations with native epoch reshuffling, actual new factories and one current-source TRAIN batch read per generation. It did not iterate complete canonical epochs, train a model, supply semantic labels or read VAL batches. It performed zero additional optimizer updates.

Prepared TRAIN loader retention was again 1 through 13; prepared VAL remained one. Observed live source/index/plan allocations increased from 8,546 to 67,826 bytes, exactly +4,940 bytes per additional generation. Each native TRAIN sampler snapshot had 122 rows / 2,928 bytes. Observed live allocation owners increased from 58 to 154. The observer deduplicates NumPy base owners and includes actual validation `plans` and `prompt_indices`, not only training `_plans`.

One TRAIN HDF5 handle stayed open and zero VAL handles were opened; TRAIN and VAL pools were distinct. Open FDs stayed at 12 throughout the metadata generations. `end_training()` with Accelerator still alive retained its loader registry. After releasing Accelerator, and then returning from fixture cleanup, all observed TRAIN/VAL loader references and all observed source/index/plan array owners were dead. Final open FDs were 11; no children remained.

This establishes a real within-run canonical metadata retention mechanism. It does not quantify full Chain/Combination corpus RSS, persistent or eight-worker lifetimes, multi-rank host duplication, GPU memory, or formal training readiness. In particular, do not extrapolate the tiny 4,940-byte generation increment as a corpus-specific estimate.

## Production lifecycle findings and proposal for discussion

The installed library is Accelerate 1.10.1. Its actual `Accelerator.prepare_data_loader` appends each newly prepared loader to `_dataloaders`; the list is a strong reference registry. `end_training` closes trackers and destroys the process group, but does not clear that registry. Public `free_memory` clears models, optimizers, schedulers and dataloaders and resets `step`; its documented scope is between different trainings. Calling it each epoch would alter the active training state and is not an acceptable loader-only remedy.

Relevant production sources:

- `/home/guanchenhao/TS_BPP/implementation/tsbpp/native_training_workspace.py`, `TrainPolicyWorkspace.run`, closure `setup_dataloaders_for_epoch` near line 208: epoch reshuffling recreates loader factories, then prepares the fresh TRAIN loader each epoch. Native completion calls `accelerator.end_training()` near line 692.
- `/home/guanchenhao/TS_BPP/implementation/tsbpp/joint_workspace.py`, `JointTrainPolicyWorkspace.prepare_epoch_dataloaders` near line 82: TRAIN uses `accelerator.prepare`; VAL uses public `accelerate.data_loader.prepare_data_loader` directly and therefore is not added to the Accelerator registry.
- `/home/guanchenhao/TS_BPP/implementation/tsbpp/joint_task_batching.py`, `JointBatchedByTaskDataset`: `_indices`, mask/task metadata and plans retain their own epoch snapshot. `JointValidationDataset` also snapshots indexes and plans. Old snapshots must not be iterated after source epoch refresh.
- `/data/guanchenhao/envs/bpp-cu128/lib/python3.10/site-packages/accelerate/accelerator.py`, `Accelerator.prepare_data_loader`, `end_training`, `free_memory`: exact inspected method source and full-module hash are saved in evidence.

Concrete unimplemented public-API proposal: prepare a stable TRAIN loader once per training run, and give its native batching dataset an explicit epoch-refresh lifecycle that rebuilds the current canonical adapter/index/plan snapshot after source reshuffling. Refresh only between exhausted epochs with nonpersistent workers; use the loader's public epoch mechanism. Preserve the existing task balance, distinct prompt/query UID constraints, R1 masks, exactly-once validation, and restart RNG/state behavior. Validate old snapshot collection and multi-worker/DDP behavior before formal use. This requires a coherent production lifecycle change and user alignment; it is not applied in this audit. Keeping epoch recreations is also possible only after separately establishing their corpus-scale memory budget. No private registry manipulation is proposed.

A second concrete deviation is native final checkpoint saving. `native_training_workspace.py` lines 636-640 saves latest weights when `is_last_epoch` regardless of `checkpoint.save_last_ckpt`. Thus the fixture wrote `latest.ckpt` despite disabling save_last_ckpt, top-k, periodic/final training-state bundles and snapshots. The original audit cannot satisfy its requested no-checkpoint condition faithfully with the present public settings. The 2,366,135-byte file is preserved remotely as explicit deviation evidence, never downloaded. Proposal for discussion: make final model checkpoint intent an explicit configuration rule, with formal training retaining its requested final model save and operational no-save runs honoring that rule. No save-hook override or production fix was performed.

## Provenance and terminal state

Remote audit: `/data/guanchenhao/ts_bpp/audit/joint_epoch_resources_20261003_v1`.
Original frozen source: `/home/guanchenhao/TS_BPP/run_sources/joint_epoch_resources_20261003_v1`.

Original shell PID 4102777 exited 1; first metadata supplement PID 4126556 exited 1 before any generation because a referenced fixture helper had not been included in the source bundle. The exact unchanged helper `tools/causal_time_sidecar.py` was added under a separate dependency receipt. The reviewed fresh metadata-only runner, PID 4137609, exited 0. All three shell PIDs were verified absent. There was exactly one set of 13 optimizer epochs; the metadata retries performed no optimizer work. All original 76 source file bytes were independently rechecked unchanged after measurement. Failed receipts and sources are preserved, not relabeled as passing.

Runtime: Python 3.10.20; Torch 2.8.0; Accelerate 1.10.1; NumPy 1.26.4; h5py 3.16.0; psutil 7.2.2; Matplotlib 3.10.8; diffusers 0.35.1. CPU was explicit and CUDA visibility was empty. Launch storage accounting: 188,062,419,970 bytes under the 400,000,000,000-byte budget, plus a conservative 1,000,000,000-byte reservation.

Exact SHA-256 receipts:

- Original 76-source receipt: `73eca60184aa07a9c863a162d7b6599c477ebe186f40c2b378fc60c6d120144a`.
- Immutable failed native report: `34d833defaa6fd8783d53e89797da11404253d3479ad6994cf69141ac8564dc1`.
- Canonical-only analysis source receipt v2: `30ea5e943411a5c210c14bfbf831b96cb98d4a00504f23c63346309113768d96`.
- Final observation report: `9a06d976b7075278228ba259860040e0ea128545abab102be8b46525a2c738dd`.
- Debug plot: `25bc1f5502ebc9aa34f9ab24de92981abcac87c67fe4dc043ae49ce13fbfef4c`.
- Final owned audit tool: `826ba6df7d7e9958600b63b80ec20da7456d2b46de28c6ae95412f6b8105cc92`.
- Final owned tests: `7a6df547a2760a5fc1be4d774236490e9ee4f4b2cd7d6bad55fd810dec5f33b1`.
- Metadata-only runner v2: `aa9a13020a65a178269b94f693fcd4b5cf7ab052aadbe01d0b2fd7b09e43870a`.
- Required unchanged helper: `627832a4ee1ea0cd732a64198ed2f4824db7a232434b7d4b4684b6e54f202f17`.
- Remote-only native checkpoint: `3463ae1fc4adc33579b52a7edd28fe4782c5f619f7d9afaa580ae41046b41f71`.

![Measured epoch resources](joint_epoch_resource_evidence/epoch_resources.png)

Only code, source receipts, compact JSON/log evidence and this plot are synchronized locally. No datasets or weights were downloaded. Four individual small-artifact transfers returned a transient remote connection closure while other transfers succeeded. Additional remote operations stopped until the parent independently verified healthy SSH access. The four compact transfers then completed successfully. All 13 mirrored measurement/source/visual artifact byte hashes were checked against the remote artifact receipt. English log copies are synchronized to the two existing remote log destinations; the measurements are terminal and preserved remotely.
