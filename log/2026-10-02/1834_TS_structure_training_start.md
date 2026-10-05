# TS-BPP P structure/localization training launch

Recorded by Codex on 2026-10-02, Asia/Shanghai. This is a continuation after the
user explicitly requested resumption and a prompt TS-BPP training start.

## Scope and scientific status

The full TS-BPP research objective remains task-requirement/path separation and
effect-driven localization/recovery on LIBERO only. This run is the separately
authorized P diagnostic's first structure/localization pretraining phase. It
does not replace the W route, a full Chain/Combination experiment, or closed-loop
success/recovery evaluation. The official full epoch requirements remain seven
for Chain and thirteen for Combination.

The model retains the complete native diffusion actor and all TS modules. The
native action objective is used on real original TRAIN data. Auxiliary labels
come from independently restored source simulator snapshots. Only known current
hold and stable task-goal predicate positives support state supervision. Unknown
state entries stay masked. The first stable positive endpoints and the interior
of a continuous known hold span support balanced boundary supervision. These are
engineering predicate annotations, not demonstrated visual observability.

Historical grasp completion is not a current-attempt effect label. Effect,
invariance, recovery and calibrated online lookup are not trained or claimed by
this first phase. Missing online quality remains unknown; conservative runtime
blocking is retained. The original action target may remain valid even when the
predicted runtime blocks lookup. The run records that fraction explicitly.

The launcher refuses to complete without a mapped locator supervision weight
and nonzero locator-head gradients within the first sixteen batches. A mapped
locator target without its head gradient fails immediately. This prevents a
silently inactive locator being presented as trained.

## Implementation and validation

- Attempt-reference role now reaches execution-effect readout. Persistent state
  readout remains independent of the reference role. Reference cache snapshots
  are cloned, and ambiguous source matches are rejected before batch mutation.
- The chronological routing probe's v3 reports different effect evidence and
  logits for reference observations 0 versus 2, identical persistent-state
  readout, and maximum logit difference 0.00004945695400238037. This is synthetic
  routing evidence, not a robot result or learned effect accuracy.
- `CanonicalJointBatchAdapter` now requires an explicit P diagnostic mode and
  typed P provenance before accepting P labels. Its default W gate is retained.
- `tools/train_ts_structure_pilot.py` instantiates the full native/TS model,
  uses the native AdamW groups, verifies optimizer parameter coverage, checks
  finite gradients, writes losses and gradient coverage, and saves atomic
  checkpoints and training-loss plots. No actor policy checkpoint is loaded.
- The saved Chain TRAIN normalizer is reused. Its SHA256 is
  `0a09e2a84dee9542e77485d619c878c49ee28f7a23ab65f8982151ef44376605`.
- Fifteen focused tests passed in 9.851 seconds. The complete implementation
  suite passed 280 tests in 41.977 seconds. After adding boundary class balance,
  four focused compiler tests passed in 0.024 seconds. Synthetic test fixtures
  do not establish method performance.
- Static reviewer approved the bounded diagnostic scope and coverage guard.
  The required native LIBERO configuration CLI addition received a subsequent
  narrow review. No native library, global configuration or package was changed.

An earlier attempt-reference regression test had a fixture missing mandatory
runtime configuration values. Its failed run was not presented as a pass; the
fixture was corrected and the later complete suite passed.

## Original TRAIN sources and physical references

Canonical task file:
`/data/guanchenhao/ts_bpp/data/canonical/libero_gen_goal_chain_hdf5/demonstration_data/libero_goal_chain_secondstep_view/put_the_cream_cheese_on_top_of_the_cabinet_10_demo.hdf5`.
SHA256: `fc7fb76244fa57fd9a9f7a90254afccc3e30f31644bf125ae72bfa30e4a5ef94`.

The selected original demos are `demo_44` and `demo_23`, both TRAIN. A query and
its prompt always have different full episode UIDs. The independent R1 source
time contract is pinned to
`a851de0daedec09aec3cfa0f401ac972b9cce60be9ed4a374ae58c479239e9ef`.
Original prompt sampling remains one RGB/proprio observation per twenty native
20 Hz actions, with the separately observed terminal endpoint retained. Query
action horizon is sixteen; U=4 inference points are twelve source actions apart.

Physical reference directories:

- `/data/guanchenhao/ts_bpp/labels_privileged_diagnostic/original_success_cream_cheese_20261002_v1/`:
  212 available query observations; report SHA256
  `306c367523ae5f13b3a3b059b08ecd944dac68924e6df7ce874b8f3e448c7671`.
- `/data/guanchenhao/ts_bpp/labels_privileged_diagnostic/original_success_cream_cheese_demo23_20261002_v1/`:
  258 available query observations; report SHA256
  `a7de650004fce6c45b315e4685918d98d51fa8a2d9fbcaf7c30a7b827fea0851`.

Both report zero joint-clock restoration error. The unavailable final physical
observation is excluded, and no pixel-time alignment is claimed. No new control
actions or additional robot demonstrations were generated. Small reference plots
and reports are mirrored locally; HDF5 data and weights are not downloaded.

## Actual launches, failures and resources

The first launch, v1 PID 1827257 at 18:31:02, failed before native model import
because the LIBERO configuration environment was missing. Native initialization
requested interactive input and encountered EOF. Optimizer updates: zero.

The second launch, v2 PID 1833611 at 18:32:23, reached model construction but
failed because the existing Hugging Face cache directory was not configured.
Offline model loading correctly refused a download. Optimizer updates: zero.

The third launch, v3 PID 1840818 at 18:34:16, uses the exact existing cache roots
from the previous original BPP run: `/data/guanchenhao/hf_cache`,
`/data/guanchenhao/torch_cache` and `/data/guanchenhao/xdg_cache`. Native LIBERO
configuration is `/data/guanchenhao/libero_config/config.yaml`.

Run directory:
`/data/guanchenhao/ts_bpp/runs/ts_p_structure_localization_seed0_20261002_v3/`.

Command arguments: `--gpu 0 --steps 100 --libero-config /data/guanchenhao/libero_config`.
The trainer SHA256 at launch was
`2ff65b89f08c748a77d432c8f1e7cc7e452f05453278982177ed3f9f4e3d1b9e`.
All eight GPUs were idle before launch; this diagnostic uses one A100 80 GB.
Project disk use before launch was 173,233,143,808 bytes, below the 200 GB budget.

At this initial log write, v3 was alive in initialization and no optimizer update
had yet been confirmed. Actual update counts must be taken from `report.json`
and flushed `losses.jsonl`, together with current process identity. A launched
PID alone is not successful training. Checkpoint, EMA/resume, held-out validation
and benchmark success are separate claims; this launcher has no resume or EMA.

### 18:37 update: actual learning and a strict source-window failure

The v3 run completed nine real optimizer updates in 27.90 seconds. Four updates
had mapped locator supervision and nonzero gradients in all six locator-head
parameters. On update nine, 43 evidence-encoder parameter tensors also had
nonzero gradients. All recorded gradients were finite. The raw losses then were
action 1.0022893, boundary 0.6272649 and locator 1.8393643. These are training
losses, not success-rate or generalization evidence.

The tenth batch was rejected before its update by the unchanged exact source
window check. The pre-forward adapter's window describes sampled observation
history; encoded model evidence also contains executed-action tokens and its own
retained attempt reference. Their earliest source times can differ. No label
window check or threshold was relaxed, and no failed batch became training data.

The correction is an explicit P-only loss provider called after scoring, runtime
decisions, actor conditioning and the actor loss. Its frozen request carries only
source UIDs, role, contract hash, query indices and the actually observed token
window. It receives no predicted stage, feature, logit or belief. The same fixed
physical predicate annotations are constructed for that exact causal source
window, then pass the existing typed provenance, source-role and exact time
checks. Static and dynamic label sources cannot be mixed; TEST is rejected.
This is an interface correction, not a change to task labels or inference input.

V3 stopped and has no checkpoint because its first checkpoint period was 25.
Its flushed nine-update loss evidence and failure report remain preserved.

At 18:35 the user authorized background training on all idle cards. That current
authorization supersedes the old maximum-six-card resource rule. Launches already
run in their own process session, with stdin detached and stdout written to the
run log. A single GPU is sufficient for this bounded initial diagnostic; full
parallel benchmark training still requires its complete data/supervision protocol.

## Visual artifacts

- [Repaired attempt-reference routing](../../audit/attempt_reference_visibility_20261002_v3/attempt_reference_collision.png).
- [Original demo_23 physical references](../../audit/original_postaction_physical_pilot_demo23_20261002_v1/physical_references.png).

Both plots were inspected. The latter depicts offline physical predicate labels,
not predictions. Training loss and active-supervision plots will be saved in the
run at checkpoint intervals.

## Completed first diagnostic stage

The corrected v4 background run, PID 1866856, completed all 100 requested
optimizer updates and exited normally. Forty-five updates had nonzero mapped
locator supervision and locator-head gradients. A 7,179,569,279-byte model and
optimizer checkpoint is retained on the server; no weights were downloaded.
SHA256: `ecd435557a2d0245a20ce8096b1516bfb1106c7af10a4d33cf80b5c7f5f62ff0`.

The first ten versus last ten update means were action 1.08426 versus 0.97510,
boundary 0.66850 versus 0.15317, and selection 0.80391 versus 0.68906. This is
fitting evidence from the same two TRAIN demos. It is not held-out localization
accuracy, physical task success, requirement/path separation or recovery.

The final code tests passed 282 cases in 43.653 seconds, including a spy proving
the P label provider executes after native diffusion prediction. The reviewer
approved the corrected v4 interface. The actual training source is preserved as
34 hash-verified files at
`/home/guanchenhao/TS_BPP/run_sources/ts_p_structure_localization_seed0_20261002_v4/`.

The plot was regenerated after training to show unavailable locator losses as
gaps rather than apparent zero fitting errors. Locator and boundary coverage
use separate axes, and inactive effect supervision is explicit. This plotting
change does not change the completed model or its recorded training-source hash.
The separate completion receipt pins the immutable loss JSONL, posthoc renderer
and rendered plot hashes.

- [Training loss and active supervision](../../audit/ts_p_structure_localization_seed0_20261002_v4/training_losses.png).
- [Completion and provenance receipt](../../audit/ts_p_structure_localization_seed0_20261002_v4/completion_evidence.json).
- [Final run report](../../audit/ts_p_structure_localization_seed0_20261002_v4/report.json).

Remaining work is not hidden: attempt-bound effect supervision, calibrated online
quality and rollback-condition production, trained actor lookup, compatible
invariance pairs, the full multi-task TS training workspace, and full benchmark
evaluation still require completion. This diagnostic is the first real TS model
training stage, not completion of the research objective. Current W readiness
and the full Chain/Combination input-matched comparison remain unverified.

Task-owned disposable font caches and duplicate setup files from the failed
initialization were removed only after completion and exact hash verification.
The cleanup removed 134,592 bytes; no dataset, physical label or checkpoint was
deleted. The [cleanup receipt](TS_structure_training_cleanup.json) records every
path, reason, size and SHA256. Failure launch, traceback and nine-update evidence
remain available on the server.
