# TS-BPP

Private research repository for the LIBERO-only TS-BPP implementation and
experiment evidence. Its research objective is separation of necessary task
requirements from a demonstrated path, with effect-driven localization and
recovery. This is a development snapshot, not a validated paper result.

## Current experiment and known failure

Evidence cutoff: 2026-10-05 09:38 Asia/Shanghai. The approved current experiment
is **TS-BPP(P-I), Instantaneous-condition P diagnostic**, over existing BPP
Chain demonstrations. Offline simulator predicates supervise losses only;
inference uses observations and already executed causal history. No privileged
predicate or ground-truth stage is an inference input.

At that cutoff, six GPUs had completed six epochs of parameter updates and the
sixth evaluation was active. Five completed evaluations all had zero
`unseen_test_mean_score`. Epochs 2-5 had zero native successes across all 300
recorded trials per epoch. Most failures were locator/verifier conflicts.
A harmful calibration/runtime interaction was confirmed: effect calibration
selected completion threshold zero with Youden zero and false positive rate one.
The full cause of effect learning and closed-loop failure is not yet resolved.

These results do not establish the final W method, path invariance or recovery
success. Finite losses, nonzero gradients and passing interface tests do not
establish those capabilities.

Start with the current issue report:

- [Detailed review request](log/2026-10-05/effect_calibration_and_runtime_review_request.md)
- [Live status inspection](log/2026-10-05/chain_training_status.md)
- [Status evidence JSON](log/2026-10-05/chain_training_status_0934.json)
- [Completed epoch scores and termination reasons](log/2026-10-05/chain_training_status.png)
- [Evaluation failure repairs and six-GPU launch](log/2026-10-04/second_epoch0_failure_and_six_gpu_restart.md)
- [Actual run configuration and calibration aggregates](audit/github_chain_v11_snapshot_20261005/manifest.json)

**Raw per-sample calibration logits/labels were not saved by the current run.**
Existing calibration JSON files are aggregates, not raw predictions. Reproducing
raw predictions requires the corresponding policy weights, exact configuration,
validation sampling and supervision mapping; aggregates cannot reconstruct them.

## Repository layout

- `implementation/tsbpp/`: complete TS modules, training integration, supervision,
  causal data interfaces, runtime, native simulator evaluation and state resume.
- `implementation/bpp_controls/`: matched native-BPP control implementations.
- `implementation/tests/`: focused and integration tests, with their original scope.
- `tools/`: categorized data, audit, check, evaluation, training and operations
  tools. See the [tool index and current commands](tools/README.md).
  `tools/trainers/train_ts_joint_fullscale.py` is the full-scale entry;
  `train.sh` remains the unified launcher. Historical runs retain their frozen paths.
- `TS_BPP_Method_Theory_Implementation.md` and
  `TS_BPP_Experiment_Execution_Playbook.md`: original design references; later
  approved changes and evidence are recorded in `research/` and `log/`.
- `research/`, `log/`, `audit/`: decisions, experiment history, source receipts,
  metadata, reports and debug visuals. Historical records need not describe
  the current method or a still-running process.
- `references/`: upstream reference material and preserved third-party licenses.
- `docs/history/`: the prior chronological README, retained for provenance.

## Native BPP dependency and experimental configuration

The original BPP repository is external:
[real-stanford/behavior_prompting](https://github.com/real-stanford/behavior_prompting).
See [reference checkout metadata](references/bpp_upstream.json). TS imports its
`behavior_prompting` package. Use upstream installation instructions and exact
experiment source receipts rather than silently substituting a new upstream
version. Vendored VGGT layers retain their original license notices.

The approved Chain run uses seven epochs, batch 100 per rank on six GPUs,
nominal global batch 600, native world-size-scaled peak learning rate 0.0003,
bf16 and EMA. Highest `unseen_test_mean_score` selects the task-performance
checkpoint. Training prompts use predicted soft stage probabilities; inference
retains the structured runtime decision rule. This is an explicit difference.

Recorded server run root:
`/data/guanchenhao/ts_bpp/runs/ts_bpp_P_I_chain311_7epochs_seed0_20261004_v11_6gpu`.

Recorded frozen source root:
`/home/guanchenhao/TS_BPP/run_sources/ts_bpp_P_I_chain311_7epochs_seed0_20261004_v11_6gpu`.

Data, full model/optimizer state, credentials and runtime caches are excluded
from Git. Configuration and metadata retain exact bytes because many contracts
bind SHA256 values. Absolute server paths are recorded provenance, not a claim
that this checkout can train without the corresponding dependencies.

## Working between AI sessions

Both sessions must authenticate to GitHub with permission to this private
repository. A link alone does not grant private access. Synchronize commits
and use separate branches for concurrent edits. Record method decisions and
actual verification in English logs. Distinguish approved changes, hypotheses,
unit-test results, real optimizer updates and native task-success measurements.
Do not edit a running experiment's frozen source or reinterpret historical
results as a newly validated method. Credentials must never be committed.
