# Chain training status and observed deployment failure

Checked on 2026-10-05 at 09:30-09:33 Asia/Shanghai using the live server. Run: `/data/guanchenhao/ts_bpp/runs/ts_bpp_P_I_chain311_7epochs_seed0_20261004_v11_6gpu`.

## Execution status

All six original worker PIDs 3435362-3435367 remain alive under the detached launcher 3435342. All six ranks report 26,124 optimizer updates. Six training epochs have completed their parameter updates; five epochs have completed validation and simulation. The sixth epoch (zero-based index 5) is actively producing simulation traces. One final training epoch remains after this evaluation.

The optimizer progress JSON is updated by the optimizer hook, so it continues to say `optimizer_training` during validation. Actual phase was established from the training log, the published pending state, calibration and newly written simulation traces, rather than that stale phase label alone.

GPU sampling changed from 18%, 24%, 0%, 0%, 0%, 55% at the first check to 0%, 17%, 100%, 100%, 100%, 100% at the later check, on physical GPUs 0-5. GPU memory remains approximately 26-35 GiB per worker. GPUs 6-7 are unused. Thus the user's observed zero utilization does not indicate termination: checkpoint serialization, validation, calibration, simulation stepping and inter-rank waiting produce intermittent GPU activity.

The last 50 optimizer updates averaged approximately 2.47 seconds per update on each rank. Recent losses and recorded gradient groups are finite. This verifies recent numerical execution, not learned task correctness.

The sixth epoch's complete pending training state was published at 09:25:53 Asia/Shanghai, including raw model, optimizer, scheduler, EMA and six rank RNG states. Receipt: `training_state/epoch_000005_evaluation_pending/complete.json`. The preceding completed state `training_state/epoch_000005` also exists. Only sizes and publication receipts were inspected here; the approximately 10 GB pending bundle was not downloaded or subjected to a new full restore test.

## Actual evaluation results

| Human epoch | Seen train score | Seen test score | Unseen test score | Native successes / all 300 trials |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.04 | 0.05 | 0 | 9 / 300 |
| 2 | 0 | 0 | 0 | 0 / 300 |
| 3 | 0 | 0 | 0 | 0 / 300 |
| 4 | 0 | 0 | 0 | 0 / 300 |
| 5 | 0 | 0 | 0 | 0 / 300 |

Every recorded trial in epochs 2-5 ended as `blocked`. In epoch 5, 274 of 300 trials reported `locator_verifier_conflict`, 14 `initial_state_unknown`, 11 `insufficient_or_unrecoverable_state_evidence`, and one `rollback_condition_not_supported`. No terminal technical exception was reported for those trials.

At the later sample, epoch 6 had recorded 180 trials with zero native successes so far; 152 reported locator/verifier conflict. These partial results must not be called a final epoch score.

The run is operational, but current closed-loop results are unacceptable. A falling action loss is not evidence that stage localization, effect verification or deployment learned the intended behavior.

## Confirmed threshold/gate interaction

`evaluation/epoch_000001` through `epoch_000005/VAL_runtime_calibration.json` select `min_completion_support = 0`. Each reported effect operating point has weighted Youden equal to 0 and false positive rate equal to 1. A `defined` calibration label here only means that both target classes and a selected grid point existed; it does not show a useful discriminator.

`implementation/tsbpp/runtime_calibration.py::fit_effect_threshold` maximizes Youden over a finite grid and breaks ties by recall and precision. The reported selection accepts all available effects at threshold zero.

`implementation/tsbpp/belief.py`, lines 267-276, marks a conflict when eligible effect support is at least the completion threshold while the locator still selects the active transition's current state. With threshold zero, every eligible nonnegative effect probability meets that completion threshold. A still-current locator therefore conflicts even when the robot has merely begun its action.

Concrete epoch 5 unseen trace: `evaluation/epoch_000004/rank5/unseen/b31baadec4600f2c/test_0000/events.jsonl`. The task is `put_the_cream_cheese_on_the_plate_and_then_put_the_bowl_on_the_cream_cheese`. After 12 policy actions, the next decision has belief `[1.0, approximately 9e-30]`, eligible effect evidence, reason `locator_verifier_conflict`, zero diffusion rows and action disallowed. Its native reward is zero. This is a verified harmful calibration/gating interaction, not yet a complete explanation of effect learning, prompt segmentation or all zero-success outcomes.

No training process, model code, method, threshold or checkpoint selection rule was changed during this status inspection. The current training continues in the background. A scientifically justified remedy requires inspecting effect predictions and supervision and the runtime decision semantics; simply lowering or bypassing gates would not establish method correctness.

## Evidence

- Local and remote `chain_training_status_0934.json`: compact live evidence snapshot.
- `chain_training_status.png`: actual completed-epoch scores and trial termination reasons.
- `evaluation/epoch_000000` through `epoch_000004/metrics_rank0.json`: completed epoch aggregate scores; all six rank metric files exist for each completed epoch.
- `joint_updates_rank0.jsonl` through `joint_updates_rank5.jsonl`: actual optimizer updates, supported supervision and recent speed.
- `training.log`: completed epoch 5 validation progress; simulation details are recorded in per-trial events and traces.

![Completed epoch results](chain_training_status.png)
