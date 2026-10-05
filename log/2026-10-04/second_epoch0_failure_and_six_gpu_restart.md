# Chain evaluation failures and six-GPU restart

## Verified failure and responsibility

The v9 run completed 6,531 optimizer updates per rank, then failed during the first scheduled simulation evaluation. It did not publish a checkpoint. Its unsaved parameters cannot be recovered from logs. The preceding v8 failure was a different integration defect: policy hashing assumed every state_dict entry was a tensor and rejected the native training-split dictionary. Neither failure was evidence of a GPU hardware fault.

The v9 exception was `KeyError: libero_goal_chain_firststep_view` (other ranks named the secondstep and selected_inverse splits). The native BPP task lookup discovers benchmark splits from the LIBERO datasets directory at import time. The shared LIBERO configuration pointed to `/data/guanchenhao/bpp_datasets/libero`, which does not exist. The selected Chain dataset actually resides under `/data/guanchenhao/ts_bpp/data/canonical/libero_gen_goal_chain_hdf5/demonstration_data`.

Launching long training without first exercising simulation and checkpoint publication allowed these defects to appear only after a full training epoch. The implementation and verification sequence were insufficient. Old v8/v9 logs, configurations and frozen sources remain preserved as evidence; neither run is represented as completed training.

## Changes

- `tools/train_ts_joint_fullscale.py`: require and freeze a private native LIBERO configuration; verify its checksum; bind it before worker/interface imports; allow the user-authorized six-GPU world size.
- `implementation/tsbpp/libero_epoch_evaluation.py`: hash complete tensor and native metadata state; validate native tasks, BDDL and initial states before optimization; order replay episodes by numeric demo ID, matching native BPP. A real preflight exposed the manifest-order discrepancy before the new formal launch.
- `implementation/tsbpp/epoch_resume.py` and `native_training_workspace.py`: atomically publish raw model, optimizer, scheduler, EMA, rank-specific RNG/counters and pending evaluation context before validation and the EMA swap. Resume a pending evaluation without repeating its completed training updates.

This is an epoch-boundary checkpoint, not a periodic mid-epoch checkpoint. Resume requires the same frozen code, configuration and world size. A future code change requires an explicitly verified state migration. Do not promise arbitrary cross-version recovery or recovery of unsaved mid-epoch updates.

## Focused validation

Nineteen focused checkpoint/evaluator tests passed. A real two-process CPU Gloo test interrupted the pending rollout boundary and resumed it. Both ranks exactly matched uninterrupted raw model, AdamW, scheduler, EMA, counters, subsequent RNG and concatenated training losses. This validates distributed state handling on the stochastic test lifecycle; it is not a six-GPU production-network resume or task-success result.

The native catalogue check covered 321 tasks (311 TRAIN and 10 unseen TEST). Four real policy trials covered the three selected seen splits and the selected unseen split, using native initial states and the native action budget. Three trials issued policy actions and stopped at a predicted locator/verifier conflict; the remaining untrained model predicted completion with no policy actions. All native rewards were zero. These are integration checks with a fresh untrained model, not trained success-rate measurements.

The real unseen scores were aggregated through native BPP, selected through its TopKCheckpointManager with `unseen_test_mean_score`, saved as a complete native checkpoint, and loaded into a fresh complete workspace. The full policy state hash and calibrated runtime configuration matched after reload. A diagnostic-only incorrect import of TopKCheckpointManager was corrected to the existing production import; the four recorded trials were reused rather than rerun. No production model or scientific method changed for that diagnostic correction.

Evidence directory: `/data/guanchenhao/ts_bpp/diagnostics/chain_full_lifecycle_20261004_v1`.

- `task_catalog.json`: all selected tasks and native paths.
- `distributed_pending/verification.json`: two-rank exact pending-resume comparison.
- `real_policy_v2/verification.json`: real-trial and complete checkpoint reload receipt.
- `real_policy_v2/evaluation/epoch_000000/rank0`: complete per-trial results, events and RGB/action traces.
- `real_policy_v2/preflight_real_rgb.png`: first/last real RGB views, also synced next to this log.
- `/home/guanchenhao/TS_BPP/log/2026-10-04/pending_eval_checkpoint_tests.log`: focused test results.

## Authorized six-GPU formal run

Run: `/data/guanchenhao/ts_bpp/runs/ts_bpp_P_I_chain311_7epochs_seed0_20261004_v11_6gpu`.

Frozen source: `/home/guanchenhao/TS_BPP/run_sources/ts_bpp_P_I_chain311_7epochs_seed0_20261004_v11_6gpu`.

Launched at 2026-10-04 05:31:09 UTC (13:31:09 Asia/Shanghai), launcher PID/session ID 3435342. This is a detached background session with file-backed stdout/stderr and disconnected stdin. The selected physical GPUs are 0, 1, 2, 3, 4 and 5; every device was independently verified idle immediately before dispatch.

Native aligned settings: Chain 7 epochs, batch 100 per rank, nominal global batch 600, learning rate 0.0003, original validation/rollout schedule and highest `unseen_test_mean_score` selection. This starts from seed 0; v8/v9 had no recoverable checkpoint. The approved full TS-BPP(P-I) modules, supervision, losses, causal inference and sparse visual-history method remain unchanged. P supervision is loss-only; this run is not represented as the final W method or as trained recovery.

Config SHA256: `06a3d86e2517d5e6d1f27f46dab34b1c1342fb0a101f1d6bab1d3ed683ced23e`.

Actual parameter updates are verified separately from background dispatch in `restart_acceptance.json`; initialization alone is not training evidence.

At 2026-10-04 05:35:11 UTC (13:35:11 Asia/Shanghai), all six ranks had completed four actual optimizer updates, with finite training losses and a finite shared clipped-gradient norm. The fourth update took approximately 2.68-2.73 seconds across ranks; this is an early startup measurement, not a stable long-run benchmark. The first update took approximately 32.4 seconds. Supported boundary, locator and effect-match objectives were nonzero on ranks with applicable supervision; unknown/unsupported conditions remained masked. Invariance stayed zero because no reviewed pair was supplied. Training continues in the detached background session; no complete new epoch or trained task-success result is claimed.
