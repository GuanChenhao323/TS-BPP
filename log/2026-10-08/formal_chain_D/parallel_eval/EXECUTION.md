# Final EMA evaluation: six GPU task shards and recorded examples

Date: 2026-10-08. This is an evaluation execution change, not another training run.

## Frozen scientific inputs

- Run: `/data/guanchenhao/ts_bpp/runs/ts_bpp_W_CRPA_refscaleD_chain311_7epochs_seed0_20261007_6gpu`.
- Final epoch: 7 of 7; checkpoint epoch field: 6.
- Checkpoint SHA256: `455fff6ac21320505d6b31fa275a510d601de8c2e412699c88e740b86562af06`.
- Model tensor SHA256: `6fa06a7f3c3eee7f42ccfe6d427f20590a25175918c9694db01e29431393d472`.
- Frozen VAL calibration SHA256: `1e3eff5ff919f1a6d8e4755bb35a2f21899acb5f6b984e9ef6ea3b9352f370cf`.
- Runtime settings are loaded from that receipt and checked for exact equality. Calibration is not refitted per worker.
- Production source: the original run's frozen `preparation.json` source root. Worker imports must resolve inside that tree.
- The production `_task` entry point still owns prompt sampling, source checks, native initial states, action budgets, histories, runtime decisions and trial outcomes.

## Task scheduling

The original serial evaluator completed its first seen task before being stopped. All 60 trial results, RGB traces, events, plan and summary are retained. A boundary watcher paused PID 2471866 after `summary.json` existed, then the process was terminated. It was an inference process; training and checkpoint state were not modified.

Six independent inference workers were launched in the background on physical GPUs 0 through 5:

| GPU / shard | PID |
| --- | --- |
| 0 | 2651269 |
| 1 | 2651271 |
| 2 | 2651273 |
| 3 | 2651275 |
| 4 | 2651277 |
| 5 | 2651279 |

The first seen task is explicitly excluded only after its complete original trial plan/results and prompt hashes are verified. Remaining tasks are assigned round-robin without overlap. Unseen tasks are scheduled first so held-out results arrive earlier; no task, initial state or trial is removed.

The scheduling tool records task-local SHA256-derived seeds from base seed 0. The original serial evaluator did not seed PyTorch/NumPy explicitly. This makes the new workers reproducible with respect to task assignment, but is not a claim of trajectory-by-trajectory RNG equivalence to the old unseeded process. The completed first task is retained as originally observed.

The synthetic partition test covered 331 tasks. Actual initialized worker manifests instead establish the frozen configuration's selected catalogue: 311 seen plus 10 unseen tasks = 321 tasks. There is 1 retained task plus 320 disjoint assignments, with shard sizes 54, 54, 53, 53, 53 and 53. This corrects the earlier estimate based on the larger held-out source catalogue; the frozen task limit was not changed.

Worker outputs: `final_evaluation_parallel/shard_0` through `shard_5` under the run directory. `summarize_ts_final_parallel.py` checks catalogue identity, model/calibration identity, exact global coverage and final per-task metric keys. Final BPP scores are calculated from individual task scores with native `aggregate_metrics`; shard means are never averaged.

No steady-state six-worker throughput has been established at launch. Catalogue initialization is CPU work. Full evaluation remains much larger than a single 60-trial task. At 10:54:25 UTC all six original worker PIDs had entered actual rollouts; 20 additional trials had finished, with new trial files active on every GPU. All six runtime/model/calibration and launcher hashes match, and exact assignment coverage passes. Peak instantaneous memory at this observation was approximately 4.1 GB per inference worker.

Initialization took approximately eleven minutes because the inherited evaluator also constructs unused validation pairing plans. A proposed startup-only refactor was not deployed: before replacement, the output-existence guard detected that real rollouts had begun and prevented the restart. The original launched script was retained byte-for-byte (SHA256 `6cdc2dafab602645de6dfb299a79839b75fae5bc8f8b985b8a44e3f3b0729eab`), matching all six worker manifests. No rollout result was discarded for startup optimization.

## First complete task: early outcome, not final model performance

Task: `open_the_middle_drawer_of_the_cabinet`, family `libero_goal_chain_firststep_view`.

- Native success: 1 / 60 (TRAIN initial states 1 / 10, TEST initial states 0 / 50).
- `model_completed`: 46 / 60; these trials did not achieve native success.
- `blocked`: 12 / 60.
- `budget_exhausted`: 1 / 60.

This is evidence of frequent incorrect model completion on this task, not evidence of successful recovery or final generalization. No runtime threshold, loss, model or control rule was changed in response.

## Requested videos

The renderer consumes actual saved RGB/events/results. It re-encodes the exact reviewed prompt with the final EMA solely to obtain visualization metadata, and requires equality with the rollout's original prompt-encoding SHA256. It does not repeat policy rollouts or replace failures.

Three examples are delivered locally under `D:/000/college/robot/idea/TS_BPP/results/chain_D_final/visualizations/`:

- `train_0008_native_success.mp4`: actual simulator success, recorded on a TRAIN initial state.
- `test_0000_model_completed.mp4`: model declares completion while native task success is false.
- `train_0000_blocked.mp4`: runtime blocks progress without native task success.

The current agent/wrist views are above the complete sparse prompt frame sequence. Cyan marks a representative source frame for the locator-predicted state. Orange marks the active predicted requirement interval. These are predicted `s/g` quantities, not manually named physical skill stages or a pixel-attention map. The sidebar keeps locator confidence, committed state, active requirement, effect score, validity/eligibility, calibrated threshold, action permission and native success separate.

`visualization_receipt.json` records trace/event/video hashes and verified prompt hashes. All three downloaded MP4 hashes match the server receipts. Videos use the actual native 128-pixel camera RGB enlarged for readability at 20 FPS.

## Verification scope

- Standalone tools compile successfully.
- Six-way partition coverage/disjointness and stable task seeding were checked.
- A code reviewer examined scheduling, retained-task handling, frozen imports, metric weighting, RGB orientation, T+1 reward indexing and representative-frame semantics.
- Original production source, final EMA, scientific objectives and runtime thresholds are unchanged.
- Worker startup and actual trial progress must be distinguished; a spawned PID alone is not a completed rollout.
