# First-epoch runtime inspection

Read-only inspection at 2026-10-06 19:24:29 Asia/Shanghai. The formal frozen
training source, process and configuration were not changed.

The first 4,354 updates, validation and complete training-state save finished.
The complete receipt was created at 18:40:15 Asia/Shanghai in
/data/guanchenhao/ts_bpp/runs/ts_bpp_W_CRPA_chain311_7epochs_seed0_20261006_perf12_6gpu/training_state/epoch_000001/complete.json.
Model, optimizer, scheduler, EMA and all six rank RNG states are recorded there.
Checkpoint payloads were not downloaded or rehashed by this inspection.

The logged rank-zero mean training loss is 0.3769429262. The whole-validation
support-weighted total loss is 0.5848589037, measured with raw model weights;
do not describe this as EMA validation or compare it directly to BPP's action-only
loss. Raw validation action loss is 0.0265183206, locator 0.9449339955,
progress 0.7043931852, boundary 0.4858931762 and match 3.4448376354.
All eight validation objectives have positive aggregate supervision denominators.
There is one epoch validation point, no measured validation improvement yet,
and no closed-loop rollout success rate from this run.

At inspection all six ranks had 5,159 optimizer updates: epoch two had completed
805/4,354 updates. Last 100 aligned maximum-rank update intervals averaged
3.21329 seconds, median 3.14367 and P90 3.54121 seconds.
No Traceback, RuntimeError, FloatingPointError or ValueError lines were found
in the inspected training log.

First-versus-last 100-update windows, averaged over six ranks, show action loss
0.86746 -> 0.02566, locator 1.19833 -> 0.69156 and progress 1.58587 -> 1.19689.
Match loss instead rises 0.67438 -> 3.65967. Pre-clipping gradient norm rises
from mean 5.68951 to 1,354.53081; final-step norm is 2,533.64404 and the logged
clipped norm is 0.3. The last-step verifier gradient L2 is 2,528.00787,
with finite gradients recorded. These are optimization concerns, not a proven
root cause or grounds for silently changing the loss or stopping training.
Different batches and evolving weak targets limit interpretation of these
sampled comparisons. No claim of successful recovery or superiority to BPP.

Evidence: epoch1_status_20261006.json and epoch1_diagnostics_20261006.png.
Source epoch metrics: joint_epoch_metrics.jsonl in the formal run directory.
