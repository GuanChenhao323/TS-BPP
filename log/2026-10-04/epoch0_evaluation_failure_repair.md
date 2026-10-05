# First-epoch evaluation failure and repair

## Confirmed failure

The four-GPU Chain run stopped at 2026-10-04 04:17:58 Asia/Shanghai (2026-10-03 20:17:58 UTC). Each rank completed 6531 optimizer updates. The training-update portion of epoch zero finished; epoch evaluation and publication did not finish. GPU memory was released because all workers exited after an exception, not because the launching terminal closed.

The traceback ends at frozen implementation/tsbpp/libero_epoch_evaluation.py, _calibrate: AttributeError: 'dict' object has no attribute 'dtype'. Native BPP BasePolicy.state_dict includes _extra_training_split_info, a dictionary of demonstration membership. The evaluation digest assumed every state entry was a tensor.

No inference checkpoint or published training-state directory exists in the failed run. Those optimizer updates cannot be recovered from logs. The original run, frozen source, configuration and all logs remain preserved. The prior live-update acceptance confirmed optimizer training but missed the complete evaluation/save boundary.

Failed run: /data/guanchenhao/ts_bpp/runs/ts_bpp_P_I_chain311_7epochs_seed0_20261003_v8_sparse

## Repair and focused verification

implementation/tsbpp/libero_epoch_evaluation.py now uses policy_state_sha256. It hashes length-framed tensor names, dtype, shape and values; canonical sorted JSON for native non-tensor metadata; and state_dict._metadata. Unsupported metadata and nonfinite JSON values raise errors. Metadata is not dropped or converted by a permissive string fallback.

Six evaluator regression tests passed, including the native BasePolicy split dictionary, key reordering, split flag changes, tensor value/dtype/shape changes, unsupported metadata and NaN rejection. Independent code review approved this repair. Edited code is ASCII, LF and no BOM, and synchronized locally and remotely.

New run preparation preserves model, joint-training settings, optimizer, training schedule, EMA, evaluation settings and checkpoint selection exactly. The sole changed frozen package file is implementation/tsbpp/libero_epoch_evaluation.py. The replacement is a fresh seed-zero run; it is not a resume and does not preserve the failed optimizer parameters.

Prepared replacement: /data/guanchenhao/ts_bpp/runs/ts_bpp_P_I_chain311_7epochs_seed0_20261004_v9_evalhash

Real full-model one-batch VAL preflight passed with 7775 native split-membership entries. It executed one of the 64 formal calibration batches with a fresh untrained model; this is calibration-path evidence, not task-success or trained-model evidence. The first standalone preflight placed the model on GPU before installing a CPU normalizer and failed on mixed devices; the setup was corrected to install the normalizer before GPU placement, matching the real training lifecycle. The production model code was unchanged for that setup correction.

The replacement background launcher started at 2026-10-04 07:43:02 Asia/Shanghai, PID 2199283, workers 2199323-2199326, GPUs 0-3. Launcher PPID 1 and session ID 2199283 were confirmed after the launching SSH command returned. Real optimizer-update acceptance is recorded separately in restart_acceptance.json. Preparation or process creation alone is not proof of optimizer updates.

At 2026-10-04 07:46:49 Asia/Shanghai, every replacement rank had completed six real optimizer updates with finite observed losses. The local receipt is TS_full_chain_v9_evalhash.restart_acceptance.json. This confirms background optimization has resumed from a fresh initialization; the complete first-epoch evaluation and checkpoint publication remain pending.

## Remaining persistence limitation

Complete resumable training state still publishes after successful epoch evaluation. This repair does not add a phase-aware pre-evaluation checkpoint. No recovery claim is made for a future failure before the first state publication. Changing this checkpoint boundary requires explicit correct pending-evaluation state and resume handling; it must not pretend evaluation has already completed.

The separate chunk comparison queue stopped before candidate128 because its strict idle-device guard rejected the device. Candidate128 was not measured and no speedup or new chunk size was applied.
