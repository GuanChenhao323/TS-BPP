# LIBERO-Gen Combination data readiness audit

Audit date: 2026-10-03. Scope: Combination only. No training, evaluation, simulation,
collection, intervention, data/config modification, RGB payload read, weight read,
or dataset/weight download was performed. The only new code is the read-only
diagnostic `tools/audit_combination_readiness.py`. SSH access succeeded.

## Conclusion

The approved, published-source Combination subset is ready for the same
demonstration and causal numeric-index inputs used by the completed R1 BPP
baseline: 164 TRAIN tasks, 20 TRAIN plus 5 VAL episodes per task, and all 10 TEST
tasks with 50 held-out episodes per task. All 174 canonical files and 4,600 UIDs
passed the final bounded audit. This is not a certification that every additional
TS loss, observation quality rule, stage/effect label, or trained closed-loop
evaluation route is ready.

There are 183 native TRAIN task definitions, but the exact pinned upstream
revision publishes HDF5 for only 164. The other 19 are absent from that published
file inventory. Thus 164/164 published-source coverage and 164/183 native-defined
coverage are different facts. The current generic LIBERO configuration also
points to missing Combination directories. Formal R1 evaluation used an explicit
temporary dataset binding and is separate from that current routing issue.

## Evidence and integrity boundaries

Final remote audit:
`/data/guanchenhao/ts_bpp/audit/combination_readiness_20261003_v3/`.
`audit.json` contains each exact path, source UID, role, schema, stat, manifest
hash, clock NPZ hash, and verification result. Its SHA256 is
`0d07a69ec392429e3d51b29f47b6bca23742073942c259fdc7c0575e13bdefbb`.
The compact `summary.json`, `aggregate.json`, `missing_seed.json`,
`native_discovery.json`, final log, and coverage PNG are also copied locally to
`D:\000\college\robot\idea\TS_BPP\log\2026-10-03\combination_audit_evidence\`.
The large per-UID audit stays on the server.

- Live original BPP commit: `ec29e62dde999ac3423df7d99a773c1dd28b480e`.
- Executed diagnostic SHA256:
  `b1d35ef59f65bafd20a2416ca7369759ce6ac17921da69333b735010a3bb3fed`.
- Plan `/data/guanchenhao/ts_bpp/audit/libero_formal_data_plan_200gb_20260930.json`:
  `6630c43a46b6511642dfa2731048a0c1af7fbd1dcfe6c5ca3fc78eb4bf034712`.
- TRAIN/VAL clock manifest
  `/data/guanchenhao/ts_bpp/audit/source_protocol_snapshot_20261001_v1/manifest.json`:
  `c6886e014c3be0492382089ac45d75aacff020835265cdf24d17381ff7ad12dd`.
- TEST clock manifest
  `/data/guanchenhao/ts_bpp/audit/eval_time_contract_20261001_v1/manifest.json`:
  `c456b9788077fdcc98966ee502a1fb78e5d4fd6afd9de7393e1878f0405734b0`.

Historical converter full-payload hashes were bound to manifests; canonical size
and mtime were freshly checked against frozen clock receipts, and numeric arrays
were freshly inspected. No fresh full-HDF5/RGB hash was computed. These are not
equivalent integrity claims. Checkpoint availability is current stat evidence;
checkpoint strict loading and weight SHA are historical receipts. Audit timestamp
strings named `created_utc`/`completed_utc` were returned with explicit `+08:00`
offsets; retain those strings as recorded rather than asserting UTC wall time.

## Published, defined, planned and acquired coverage

Official metadata-only inventory was read from the exact revision endpoint:
[pinned Hugging Face dataset metadata](https://huggingface.co/api/datasets/austinpatel/libero_gen_spatial_combination_hdf5/revision/34503f3b51883acf175247b94dd55b2bdc2e1d96?blobs=true).
The returned commit is exactly
`34503f3b51883acf175247b94dd55b2bdc2e1d96`, with 524 repository entries. No file
payload was fetched. Each planned HDF5 path, byte size and LFS SHA matched this
inventory. Normalized inventory:
`/data/guanchenhao/ts_bpp/audit/combination_hf_inventory_20261003_v1/inventory.json`,
SHA256 `0584240bcb62efff32c894e425b9f3e156cf9855c39caac048c0069ddc1b2873`.

| Contract | TRAIN task count | TEST task count |
|---|---:|---:|
| Native task metadata definitions | 183 | 10 |
| HDF5 tasks published at the pinned revision | 164 | 10 |
| Explicit acquisition plan | 164 | 10 |
| Current canonical files independently inspected | 164 | 10 |
| Completed formal R1 held-out evaluation | No TRAIN rollout | 10 |

Native metadata paths:
`/home/guanchenhao/BPP/behavior_prompting/train_network/env/libero/bddl_files/libero_spatial_selected_combinations_inverse_view/task_metadata.yaml`
(SHA256 `564c6cf94fc9f20218a9e42d7798ef8b3cee831d7801d8e8476b24b180cd6a0d`), and
`/home/guanchenhao/BPP/behavior_prompting/train_network/env/libero/bddl_files/libero_spatial_selected_combinations_view/task_metadata.yaml`
(SHA256 `70c22d32ac28507532a7471ca5dd28567170812cf15e05dbff2562c1b06a6891`).
All planned tasks are present in native metadata; each has two declared execution
steps. Those steps are metadata, not time-aligned event/effect training labels.
The full 19-name difference is retained in
`summary.json.official_task_metadata.train.native_defined_not_published` and is
identical to `native_defined_outside_plan`; `published_outside_plan` is empty.
No decision to collect those 19 or redefine the intended full native experiment
was made by this audit.

Canonical data root:
`/data/guanchenhao/ts_bpp/data/canonical/libero_gen_spatial_combination_hdf5/demonstration_data/`,
with `libero_spatial_selected_combinations_inverse_view/` for TRAIN/VAL and
`libero_spatial_selected_combinations_view/` for TEST. Total canonical bytes are
40,284,012,810. All 174 manifests record 50 original source demos. Current canonical
TRAIN files retain only the selected 25; TEST files retain all 50. The unselected
25 TRAIN demos per task are not in this retained canonical pool. None of the 174
original source paths recorded by these manifests currently exists. In particular,
historical `source_deleted: false` fields must not be interpreted as current raw
source availability. Selected canonical payloads remain available and passed the
bounded checks; the full upstream 50-demo TRAIN pool is not locally certified here.

## Exact split and causal numeric readiness

| Role | Distinct episodes | Raw frames | Causal query/action pairs |
|---|---:|---:|---:|
| TRAIN | 3,280 | 595,310 | 592,030 |
| VAL | 820 | 149,273 | 148,453 |
| TEST, evaluation only | 500 | 98,715 | 98,215 |

The deterministic split uses SHA256 ranking of JSON `[42, task_uid, demo_name]`:
VAL first 5, TRAIN next 20, TEST all 50. This was independently re-derived for
every file and bound to exact HDF5 demo names and manifest roles.
Source: `tools/compact_libero_hdf5.py:136`, `select_demos`.
The current TRAIN/VAL UID sets exactly equal those saved in the completed R1
baseline `selection.json`; no TEST UID was admitted to that comparison.

For every one of the 4,600 UIDs, the audit freshly checked complete 20 Hz
`states[:,0]` spacing, exact full-sequence
`obs/joint_states[:-1] == states[1:, flattened_joint_indices]`, bound source
size/mtime and manifest SHA, and the exact NPZ causal index arrays. For target
action `k = 1..T-1`, query observation is `k-1` and the executed-history endpoint
is `k-1`. Raw action 0 has no archived pre-observation; terminal observation
`T-1` is an independent real endpoint with no fabricated next action or terminal
success label. Source: `implementation/tsbpp/causal_replay.py:73`,
`CausalReplayContract`; `tools/audit_combination_readiness.py:39`,
`verify_indices`, and `:77`, `audit_file`.

Both source clock contracts explicitly set `per_uid_rgb_verified=false` and
`semantic_labels_generated=false`. Their post-action RGB ordering remains the
reviewed source-stratum protocol assumption, supported by numeric source checks;
this audit did not replay or inspect RGB at each UID. Pure causal indices do not
provide observation-quality, current-hold, completed-effect, recovery, or stage
labels. TEST clocks are evaluation-only and do not change that supervision
boundary.

## Actual fields and missing metadata

All selected episodes have finite required action/proprio arrays, matching native
delta-control metadata (`control_delta=true`, 20 Hz), plus two RGB datasets with
the following shape/dtype contracts. RGB contents were not read.

| Stored field | Per-step shape | Use / boundary |
|---|---|---|
| `actions` | 7 | Required native delta action: position3, axis-angle3, gripper1 |
| `obs/ee_pos`, `obs/ee_ori` | 3 each | Required proprio; orientation converts to native policy6D |
| `obs/gripper_states` | 2 | Required proprio |
| `obs/joint_states` | 7 | Available; numeric time-alignment evidence |
| `obs/agentview_rgb`, `obs/eye_in_hand_rgb` | 128x128x3, uint8 | Required images; native policy preprocessing targets224 |
| `states` | 92 | Stored simulator state/clock; forbidden as policy observation |
| `robot_states` | 9 | Stored physical reference material; not automatically a label |
| `rewards`, `dones` | scalar | Stored values, not substitute stage/effect or imitation-quality labels |

`abs_actions` is present in 3,100 TRAIN, 775 VAL and 450 TEST episodes, and absent
in 180 TRAIN, 45 VAL and 50 TEST episodes: nine TRAIN files and one TEST file.
Exact task names are in `aggregate.json.abs_missing_tasks`. Absence does not break
this native delta-action route. The pinned original
`behavior_prompting/train_network/dataset/libero_replay_image_dataset.py:502-506`
selects `actions` for delta control and explicitly notes absolute actions need
separate addition. The canonical `Hdf5ReplayView` in
`implementation/tsbpp/hdf5_replay.py:242` defaults `include_abs_actions=False`.
The audit validated optional arrays when present and did not synthesize them.

All 4,600 selected episodes contain `model_file` XML and `init_state` attributes.
Only 4,236 contain a `seed` attribute: 241 TRAIN, 64 VAL and 59 TEST episodes lack
it, across 99 files. Exact file/role counts are in `missing_seed.json`.
These episodes still pass the inspected BPP observation/action contract. They
cannot be declared complete for a physical reconstruction protocol that requires
an original source seed merely because a policy loader accepts them. No seed
was invented, and no physical-reference qualification was attempted.

## Native config and current rollout routing

Official pinned config paths under
`/home/guanchenhao/BPP/behavior_prompting/train_network/config/`:

- `task/liberogen_spatial_combination.yaml:5-16`: inverse-view TRAIN directory,
  held-out view TEST directory, `unseen_test_mean_score`, max550 actions.
- `modifiers/libero/liberogen_spatial_combination.yaml:12-15`: 13 epochs,
  rollout/sample/validation every3, native held-out success checkpoint selection.
- `task/libero_defaults.yaml:1-3`, `:112`, `:127`, `:155-159`: observation
  horizons2, action horizon16/prefix12, native camera size from dataset metadata
  (`render_size=null`), native split seed42 and generic validation ratio0.10.

Generic native rollout selection enumerates available HDF5 files;
`utils/load_env.py:126` uses `get_hdf5_files` for seen tasks and `:147` for unseen
tasks. `utils/libero_util.py:87-102` globs actual `*.hdf5` and optional filters.
It does not request all 183 metadata definitions. Task registration then matches
the selected HDF5 to a native BDDL definition (`libero_util.py:123-140`).

Current `/data/guanchenhao/libero_config/config.yaml` instead has
`datasets: /data/guanchenhao/bpp_datasets/libero`. Both Combination directories
under that root are absent, with zero discovered HDF5 files; see fresh
`native_discovery.json`. Generic `load_env_runner` would assert that those splits
do not exist under this current configuration. This is a real current path
binding gap, not a claim that canonical data are absent. No configuration was
changed by this audit.

The existing formal R1 trainer explicitly sets `rollout_every=-1`
(`tools/train_bpp_formal.py:97`), so its completed training has no automatic
seen/TRAIN rollout binding to either 164 or 183 tasks. Its standalone evaluator
uses an explicit plan and temporary LIBERO dataset configuration instead:
`tools/evaluate_formal_bpp.py:97`, `suite_test_inputs`, requires exactly ten
approved TEST task UIDs; `:206` binds dataset root; `:262-267` constructs one
`CanonicalLiberoRunner` per exact task, with `n_train=0`, `n_test=50`.
`CanonicalLiberoRunner.__init__` in
`implementation/tsbpp/canonical_libero_runner.py:19-42` requires exactly one
permitted canonical task identity and uses TRAIN prompts only when explicitly
seen, TEST prompts only when unseen with the eval-only R1 contract. Thus the
verified existing held-out evaluator does not silently request unpublished
native-only TRAIN prompt files.

Each of the ten held-out BDDL files and corresponding native `.pruned_init`
files was freshly hashed and loaded on CPU; all have at least 50 finite initial
states. Paths, shapes and hashes are in `summary.json.native_test_initial_states`.
This is input readiness evidence, not a simulator rollout.

## Baseline and normalizer evidence

Completed R1 run:
`/data/guanchenhao/ts_bpp/runs/bpp_r1_combination164_13epochs_seed0_20261001/`.
All six `progress.rank{0..5}.json` receipts record status complete, 13 formal and
13 completed epochs, world size6. These are recorded lifecycle fields; this
audit did not independently replay optimizer updates or certify full histories.
The 28 files explicitly pinned in
`resolved_config.yaml.training_state.protocol.implementation_files` all match
their frozen source receipts under
`/home/guanchenhao/TS_BPP/run_sources/bpp_r1_combination164_13epochs_seed0_20261001/`.
This is the complete receipt list, not a hash of the entire BPP dependency tree.

`normalizer.pkl` exists, is 27,295 bytes, and was read on CPU. All state tensors
are finite; action dimension10, ee_pos3, ee_ori6, gripper2 and RGB scalars match
the native conversion contract. File SHA256:
`4f305c8554dac2762c73accc4fc94f8451c0b25ebdb17b06000518f11b8b5c92`.
Its state digest exactly matches the evaluation receipt:
`01ff7ed7bafec33f4024e6a9cb2f15be7cee544b361327423b5b9e402a7ec669`.
Those are different hash definitions. TRAIN-only provenance is source-supported
by `CanonicalLiberoDataset.get_normalizer` in
`implementation/tsbpp/canonical_libero_dataset.py:255-263` and the exact pinned
TRAIN UID selection, not by a new normalization fit.

R1 evaluation receipt:
`/data/guanchenhao/ts_bpp/audit/formal_combination_eval_20261001_v1/result.json`,
SHA256 `2f5bc96ed73ee1b84581d5825581fe8308a37a6dad7ca7d1d9fcf93ce2dc6dd0`.
This audit independently rechecked all ten task UIDs, each exact metric index
0..49, and 500 binary native success scores: **303/500 = 60.6%**.
Historical strict loading has missing/unexpected keys both empty.
Runner settings: 50 trials/task, ten environments, max550 actions, prefix12,
environment seed7, prompt sampler seed0. Selected EMA epoch index12 was chosen
by minimum RAW validation loss, not the official success-monitoring protocol.
Checkpoint currently exists and is 2,078,991,579 bytes:
`checkpoints/epoch=0012-val_loss=0.014686.ckpt`; recorded historical SHA256
`768fd2702d68bde9365d7afc33801c2c66b97296599a67891071f3ac0953b540`.
No checkpoint was reread here.

Author R0 summary:
`/data/guanchenhao/ts_bpp/audit/author_combination_reference_seed2_v1_20261001/summary.json`,
SHA256 `a794957deb8b13ba19160dc11e632136f281817ee0e784a4be7647204d95a6f2`.
It records **392/500 = 78.4%**. This audit checked the recorded summary totals;
it did not independently recount its raw per-trial metrics. The prior standalone
`log/2026-10-02/BPP_baseline_reproducibility_audit.md` contains the earlier R0
raw-outcome audit and reproduction distinctions.

R0 is the author-provided checkpoint reference. R1 is a self-trained, explicitly
causal and subset-bound comparator. R1 retains 20/5 demos per published TRAIN
task, changes action/observation scheduling to `r1_post_action`, uses reviewed
cross-episode pairing/terminal prompt behavior and validation-loss checkpoint
selection. It is not a strict rerun of the author full demonstration pool and
native checkpoint selection. A TS comparison to R1 can use the exact same
demonstrations, clock contract, split, normalizer and trial denominator; any extra
effect/state/quality supervision still requires an explicit separate declaration.
Equal demonstration files do not make the supervision or checkpoint-selection
protocol equal.

## Full TS training/evaluation gates not certified here

| Status | Finding and consequence |
|---|---|
| Ready for the inspected R1 numeric/data contract | Published174 files; selected4,600 UIDs; exact20/5/50 roles; native delta action/proprio schema; full numeric source-clock/index checks; R1 UID equality; existing finite normalizer; held-out BDDL/init assets |
| Missing from this local source pool | 25 unselected original TRAIN demos/task; all original source files at recorded paths; 19 native-only task HDF5 absent at the pinned upstream revision |
| Incorrect current generic route | Global LIBERO dataset directory has no Combination train/test splits; standalone formal evaluator's explicit binding must not be confused with generic launch readiness |
| Partially evidenced | Fresh metadata/numeric checks plus historical payload hashes/current stat; source-protocol RGB clocks; recorded13-epoch lifecycle fields; historical checkpoint strict load |
| Unverified additional method inputs | Qualified observation-only W quality; per-UID image identifiability; event/current-condition/effect/stage supervision; safe reference eligibility for missing-seed sources; source-bound imitation eligibility and resets; TS checkpoint/checker/native renderer-clock rollout integration |
| Unverified publishable comparison | Full TS training and held-out success; multi-seed variance; equal checkpoint selection and supervision budget; all183 native task coverage if that becomes the intended suite |

The existing `CanonicalJointBatchAdapter` contract is explicit about this limit:
`implementation/tsbpp/canonical_joint_batch.py:14-17` does not certify
`formal_ready`; `ReviewedEpisodeClock` at `:41` separately requires clocks,
execution and imitation validity and reset information; `_clock` at `:206`
checks supplied receipts against actual source clock values. Pure NPZ indices
and stored simulator states do not automatically satisfy those semantic gates.
This audit does not decide the pending effect-reference method or rewrite it.

## Attempts, reviewer and visual evidence

1. Initial `combination_readiness_20261003_v1.log` failed preflight because the
   diagnostic incorrectly demanded183 native tasks equal164 planned tasks. The
   failed log is preserved. It was corrected to explicit set accounting.
2. Remote official HF API request failed with network-unreachable error
   (`Errno101`; request ID75e7aa19-6fc6-471d-a1e0-f3297446d6bf). SSH remained
   healthy. A desktop read of the same official pinned endpoint succeeded;
   no publication absence was inferred from a networking failure.
3. `combination_readiness_20261003_v2.log` and `summary_v2.json` preserve the
   mistaken mandatory-absolute-action audit failure: nine TRAIN and one TEST
   files were excluded, and the resulting UID mismatch was retained in a failed
   audit ledger. The native delta-action source contract justified recording
   optional absolute-action presence rather than requiring or synthesizing it.
4. Final `combination_readiness_20261003_v3.log` terminates with zero errors and
   status `completed_readonly_audit`. Two focused contract tests pass remotely
   in 0.001 s, covering shifted/truncated indices, empty/drifted frozen source
   receipts and preservation of a partial-UID failure ledger. Local self-test
   import was blocked by absent h5py; no install or import fallback was used.
5. Mandatory reviewer approved the final bounded diagnostic with no remaining
   HIGH/MEDIUM blocker. Both reported accounting issues were fixed: frozen
   equality checks now fail on missing/drifted receipts; collected per-file/UID
   failures survive into terminal failed audit files. Review does not provide
   the runtime evidence or certify scientific supervision readiness.

Visualization: `combination_audit_evidence/coverage.png`, SHA256
`96cf22809df85c03e5519e1a49bea7379a0653128e4b509cc3dc9705475dd501`.
The first bar visibly retains164/183 native task coverage; the published-source
   bar is 164/164. The figure labels the RGB-clock and semantic-label limits. It
contains only coverage metadata and was visually checked locally.

All owned remote processes are terminal. No training/evaluation job was launched.
No implementation/config/source-role/clock/label changes were made.
