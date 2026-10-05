# History semantics and native checkpoint audit

## Latest user scope correction

Native BPP alignment applies to training configuration: Chain 7 epochs,
Combination 13 epochs, optimizer/schedule/EMA, validation limit, and maximum
unseen_test_mean_score checkpoint selection. It does not decide how the new
state/effect modules must organize historical inputs. Do not ask the user to
reapprove each inherited configuration setting.

The latest recommendation withdraws a universal sampled-window-first-frame
reference as the formal effect rule. State localization must retain current
state and observed causal history. Directed effect verification must distinguish
the observation interval from the model's active attempt. A random training
window boundary is not a certified physical attempt boundary. State conditions
that are already satisfied also differ from newly achieved events.

No new historical-input design has been activated for formal training. The
existing window-reference code remains a candidate engineering implementation;
passing its tests does not select it as the scientific method.

## Frozen CPU regression result

Remote evidence:
/data/guanchenhao/ts_bpp/audit/window_reference_20261003_v2/

Seven test modules ran from 172 frozen Python source files. There were 85 tests,
all passing, in 133.408 seconds of unittest execution (driver wall time 149.025
seconds). Terminal exit code 0. Frozen sources did not change during execution.
Native BPP revision: ec29e62dde999ac3423df7d99a773c1dd28b480e.

source_receipt.json SHA256:
bfd4ae3427589384839e7859374da2397de5b76d3d8b1c3c1df51d7323aa33d4
tests.log SHA256:
507f574e52aa0c565449662bd2671a149119d9b2f08485a6aa538ce8ad2c232f

The actual tiny optimizer/EMA lifecycle uses synthetic rollout scores 0.2, 0.7,
0.4. It retains only epoch=0001-unseen_test_mean_score=0.700.ckpt, and saved model
tensors exactly match the EMA policy evaluated at that epoch. These supplied
scores are fixture inputs, not measured LIBERO success rates. Temporary tiny
training artifacts are removed by the fixture. No GPU training or simulator
actions occurred in this regression.

Changes verified here:
- native_training_workspace.py assigns the unseen metric's saving cadence from
  rollout_every and rejects disabled rollout for this metric.
- joint_configuration.py and bpp_controls/configuration.py preserve the native
  checkpoint configuration rather than substituting val_loss.
- Native max_val_steps=64 is accepted by the TS workspace fixture.
- TS/control workspaces refuse unsupported unseen-success selection before
  entering training when their evaluation integration is absent.

An earlier live-source 65-test run failed one reference fixture assertion due
to an expected float64 tensor versus the fixture's actual float32 tensor. The
expected tensor now inherits context dtype. That earlier run was not frozen and
is not presented as an independently reproducible passing receipt.

## Actual native sampling and physical-history evidence

Remote evidence:
/data/guanchenhao/ts_bpp/audit/effect_history_support_20261003_v2/

The unchanged eight-episode offline P bundle, reports, producer hashes, physical
arrays, actual source clocks and source HDF5 hashes were verified. A native-config
canonical dataset was instantiated for the one cream-cheese task, preserving
its declared 20 TRAIN / 5 VAL source split. Only metadata/low-dimensional arrays
and existing physical references were read; no RGB payload or policy was read.
No new labels, supervised nodes, model attempts or simulator actions were made.

Audit settings: U=4, stride=12, 8 recent anchors, maximum history 2 seconds.
Candidates require known current holding and known goal-negative at the first
query, followed by at least one known stable-goal-positive query.

There are 200 such native-eligible candidate starts across eight episodes:
96 have all four actual queries; 104 end with masked trailing query slots.
The earlier 96-window report counted only complete four-query windows. Both
counts refer to overlapping windows, not independent trials.

Every candidate first query is already known holding. Its clock is 4.15-7.35
seconds after the reviewed pre-close command reference. Zero first-query recent
histories encode that reference among their actual last-member anchor features.
Raw history pairs are separately counted because the current history encoder
uses only their last member; a previous pair member must not be claimed as an
encoded reference feature.

The command-derived pre-close reference is explicitly not a predicted model
attempt. This evidence establishes that sampled window starts and this grasp
reference differ. It does not identify the correct placement-attempt boundary,
validate RGB observability, establish cross-prompt compatibility, or prove a
learned verifier/locator or recovery improvement.

audit_source.py SHA256:
115475b3f48d7629f9fd16b80269bd5e52b0863945635a4c5dbaf733aac13f03
history_support.png SHA256:
1977551a1963dc899eab39c58f6cdd03f06320db884b8427d1508790a6e6b7ac
The visual was opened and inspected. Existing local evidence files are under
history_alignment_evidence/. No dataset or model weights were downloaded.

The v1 history audit failed before dataset construction because its config was
only present locally. Its output directory is retained as an unsuccessful
attempt. The exact historical source config was then synchronized, and v2
completed with exit code 0. That config is an input receipt for this data audit,
not the current formal training configuration.

## Evaluation gaps and comparison implications

Real scheduled TS/control task evaluation remains unintegrated. The formal
unseen-success selector therefore cannot yet operate on real metrics. Do not
silently select validation loss or manufacture an unseen score.

The official native LiberoImageRunner.run samples held-out task demonstrations
as unseen behavior prompts (training_split_info=None when is_seen=False).
ReviewedPrompt currently rejects every source_role except train. This interface
restriction conflicts with the native unseen-prompt protocol and needs a
source-bound test-prompt route. It does not authorize test action targets or
physical labels to enter training.

tools/train_bpp_formal.py still contains historical val_loss selection and
disabled rollout. Existing BPP runs produced under that protocol must not be
reported as having used native maximum-unseen-score checkpoint selection.

Physical effect/state qualification, cross-prompt invariance supervision, full
all-loss fitting, calibrated deployment gates, full scheduled evaluation,
formal Chain/Combination TS training and final recovery/necessity ablations
remain incomplete. No additional P recovery collection was performed; the
previously authorized one-replicate collection remains consumed.

## Source synchronization scope

All 15 changed files synchronized for this regression match the executed
receipt. All implementation sources match locally. Three unrelated tools in
the frozen package are older on the server than their stronger local versions:
audit_ts_pilot_checkpoint.py, test_libero_alignment_probe.py, and
test_watch_libero_acquisition.py. Their old remote bytes are retained under
history_alignment_evidence/remote_source_differences/ before reconciliation.
No claim of complete local/remote tool equality is made at this point.

### Subsequent scoped reconciliation

The three stronger local files were reviewed and synchronized. The first
two-module regression failed (14 tests, one import error): the server lacked
continuation_supervisor.py, an existing local prerequisite of the watcher.
That actual module was reviewed and synchronized; no fallback import or
automation launch was introduced.

The follow-up froze six relevant tools and completed 21 tests in 0.500 seconds,
terminal exit 0. The checkpoint audit also imported with exit 0 without calling
main or loading the old pilot. Sources remained unchanged during execution.
Remote evidence: /data/guanchenhao/ts_bpp/audit/source_sync_20261003_v2/.
Local source_sync_report.json, source_sync_tests.log and source_sync_import.log
retain this result. Printed watcher events are mocked fixture events, not real
acquisition/training completions. No automation was started.

Existing warning from review: continuation_supervisor's receipt existence check
is not an exclusive concurrent claim. Normal watcher use has a separate lock;
these fixtures do not establish global exactly-once execution for concurrent
direct callers. No unrelated supervisor redesign was undertaken.

The subsequent live-source inventory has 174 files under implementation and
the top-level tools directory. Every listed remote file now exactly matches
its local counterpart. Inventory SHA256:
37de4080177d9f13a2b17a1648be3b137f8bb03d686bec59fa365e1cfe7d73b2
This inventory is synchronization evidence, not a claim that all 174 files
were exercised by the 85+21 tests. Additional local-only helpers were not
inventoried by this remote-file comparison.

Two local regenerable bytecode files, 3156 and 8287 bytes, were verified and
removed, followed by their inspected empty cache directories. An initial
looped cleanup request was rejected before execution; narrower individual
literal-path deletion succeeded and absence was verified. No source, data,
checkpoint or audit receipt was deleted.

A current remote process-name check found no matching TS pilot/formal trainer.
This scoped check does not assert that unrelated server workloads are stopped.

Previous goal turn classification: progress (source-backed history-design
reasoning changed the next action). This turn adds passing executed checkpoint
evidence and source-bound real data evidence. The full goal remains active and
incomplete. Current server connection was healthy; GPU 0-3 were idle and GPU
4-7 occupied. No occupied GPU workload was touched.
