# Background training and visual chunk execution comparison

Checked: 2026-10-04 00:26:47 Asia/Shanghai (2026-10-03 16:26:47 UTC).

## Formal training

- Chain TS-BPP(P-I), seven epochs, GPUs 0, 1, 2 and 3.
- Launcher PID 423165; PPID 1; session ID 423165. Workers 423209, 423210, 423211 and 423212.
- All four ranks completed 1084 optimizer updates; first epoch remains in progress.
- Recent progress-bar smoothed step times were approximately 2.6-2.7 seconds. This is a recent log observation, not a new matched throughput benchmark.
- The launcher has its own session and remains alive after the SSH command exits. Training is independent of this chat or the launching terminal.
- Run: /data/guanchenhao/ts_bpp/runs/ts_bpp_P_I_chain311_7epochs_seed0_20261003_v8_sparse
- No formal training process was paused, signalled, edited or restarted during this work.

## Approved execution comparison

Keep one worker per GPU and batch 100 per worker. Compare visual execution chunks 64 and 128 with the complete frozen model, identical recipe and twenty real optimizer updates per candidate. Chunk size changes execution grouping, not the number of input images, loss definitions or model modules. No measured speedup is claimed yet.

Focused CPU compact-model checks compared chunks 2 and 8, including loss, 345 gradient tensors and one SGD update. FP32 relative gradient L2 difference was 2.7253e-11; BF16 difference was 6.0731e-7. Both passed. These checks do not establish production GPU throughput or task success. The initial verification script failed on an empty parameter tensor; its comparison was corrected to exclude empty tensors and both checks reran successfully. Model code was unchanged.

Background queue PID 624647, PPID 1, session ID 624647. Status at verification: waiting_for_idle_gpu. All eight GPUs were occupied; GPUs 4-7 belonged to another running job. The queue checks for an idle GPU, and the profiler independently rejects devices with existing compute or graphics processes. It does not share a GPU with formal training.

Queue output: /data/guanchenhao/ts_bpp/diagnostics/visual_chunk_execution_20261004_v1
Queue log: /home/guanchenhao/TS_BPP/log/2026-10-04/visual_chunk_queue.log

The configuration hash is checked against the preparation receipt. Configuration, normalizer, profiler and imported profiler helpers are rechecked immediately before each candidate starts. Nonzero profiler exits and incomplete optimizer updates fail the queue and preserve evidence; an abnormal interpreter exit is not accepted as a clean completed profile.

The frozen formal run binds source and configuration identities. The candidate is not applied to the running job, and the queue has no automatic cutover. A safe continuation cannot silently rewrite this identity. No unsaved formal optimizer state was discarded.

## Files

- tools/queue_visual_chunk_profile.py: reviewed, ASCII, LF, no BOM, compiled, synchronized; SHA256 ec4b5275e299c8c0c94c69962a22e0c85dcc57aeda74924b9f9e01e7059fd3aa.
- visual_chunk_equivalence.json: focused comparison receipt.
- visual_chunk_queue_launch.json: background launch receipt.
- visual_chunk_queue_status.json: initial queue snapshot, not a continuously updated local mirror.
- background_training_snapshot.json: four-rank progress and independent-session evidence.

No accuracy or recovery result is inferred from these execution checks.

