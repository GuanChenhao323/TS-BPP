# BPP baseline reproducibility and integrity audit

Date: 2026-10-02. Scope: LIBERO-Gen Combination and Chain. Read-only production audit; no training, simulation, checkpoint load, download, production edit or cleanup was performed.

**Finding:** Both self-trained runs completed the official epoch budgets and produced genuine simulator evaluations. R1 retains the original BPP model but changes the split, prompt/query pairing, time alignment and checkpoint selection. It is a controlled BPP baseline under the reviewed R1 protocol, not an exact reproduction of author training. R0 is an author-checkpoint reference. Their score differences cannot identify the effect of any single change.

## Source integrity and audit scope

Original local repository: D:\000\college\robot\idea\behavior_prompting. Remote: https://github.com/real-stanford/behavior_prompting.git. Verified local HEAD: ec29e62dde999ac3423df7d99a773c1dd28b480e. Local Git working tree was clean.

The original training entry point, experiment shell scripts, relevant LIBERO configs, complete native training/base/rollout workspaces, complete native LIBERO runner and dataset were read. The canonical dataset/runner, cross-episode batching/workspace, formal trainer/evaluator and relevant causal-index/replay slicing route were inspected. This does not claim independent inspection of every model file or every resume-state implementation line.

The parent agent supplied bounded live remote evidence: /home/guanchenhao/BPP has one modified native training workspace and untracked environment.cuda128.yml. The workspace diff adds lifecycle hooks, starts the epoch loop at self.epoch and permits an epoch-end hook to stop after incrementing the counter; no model edit was reported by Git status.

Both frozen source roots were freshly verified to exist:
- /home/guanchenhao/TS_BPP/run_sources/bpp_r1_combination164_13epochs_seed0_20261001: 40 files.
- /home/guanchenhao/TS_BPP/run_sources/bpp_r1_chain311_7epochs_seed0_20261001: 39 files.

These contain implementation/ and tools/, not a full original BPP checkout. Existence is verified; every individual frozen-source hash was not independently recounted in this audit. The formal trainer records/checks the external native workspace hash: prepare and worker, [train_bpp_formal.py](D:\000\college\robot\idea\TS_BPP\tools\train_bpp_formal.py:121).

All locally mirrored R0 raw rank report hashes matched their summary receipts. Every evaluation below was independently recounted: ten unique task UIDs, fifty unique binary score/ metrics per task, trial indices 0 through 49. Parent live verification confirmed both remote R1 result hashes match local files. Checkpoint hashes below are receipt-backed; checkpoints were not reloaded or downloaded here.

## Distinct baseline definitions and verified scores

R0: published author seed-2 policy checkpoint, native demonstration time alignment. Author training provenance was not independently reconstructed.

R1: self-training seed 0 from generic pretrained vision, without author LIBERO-Gen policy initialization; approved fixed source split, causal alignment and validation-only checkpoint selection.

| Evaluation | Full self-training established | Successes / trials | Success |
|---|---:|---:|---:|
| R0 Combination | Not established for author checkpoint | 392 / 500 | 78.4% |
| R0 Chain | Not established for author checkpoint | 434 / 500 | 86.8% |
| R1 Combination | 13 / 13 epochs | 303 / 500 | 60.6% |
| R1 Chain | 7 / 7 epochs | 380 / 500 | 76.0% |

These are single-checkpoint results, not multi-seed means. Five hundred rollouts do not replace independent training seeds.

Primary R0 receipts:
- [Combination summary](D:\000\college\robot\idea\TS_BPP\audit\author_combination_reference_seed2_v1_20261001.summary.json), with rank0/rank1/rank2 raw JSON files beside it.
- [Chain summary](D:\000\college\robot\idea\TS_BPP\audit\author_chain_reference_v1_20261001.summary.json), with rank0/rank1/rank2 raw JSON files beside it.

Primary R1 results:
- [Combination](D:\000\college\robot\idea\TS_BPP\audit\formal_combination_eval_20261001_v1\result.json), SHA256 2f5bc96ed73ee1b84581d5825581fe8308a37a6dad7ca7d1d9fcf93ce2dc6dd0.
- [Chain](D:\000\college\robot\idea\TS_BPP\audit\formal_chain_eval_20261002_v1\result.json), SHA256 73df67354ca25127cc8aae217d1b5f37179eecfef7ddf97d19fd1b2ee1c6add3.

## Official BPP contracts

Official epochs: [Combination modifier](D:\000\college\robot\idea\behavior_prompting\behavior_prompting\train_network\config\modifiers\libero\liberogen_spatial_combination.yaml:12) sets 13; [Chain modifier](D:\000\college\robot\idea\behavior_prompting\behavior_prompting\train_network\config\modifiers\libero\liberogen_goal_chain.yaml:12) sets 7. Their checkpoint monitor is maximum unseen_test_mean_score.

Official task families:
- Combination train: libero_spatial_selected_combinations_inverse_view. Test: libero_spatial_selected_combinations_view. [Task config](D:\000\college\robot\idea\behavior_prompting\behavior_prompting\train_network\config\task\liberogen_spatial_combination.yaml:6).
- Chain train: libero_goal_chain_firststep_view, libero_goal_chain_secondstep_view, libero_goal_chain_selected_inverse_view. Test: libero_goal_chain_selected_view. [Task config](D:\000\college\robot\idea\behavior_prompting\behavior_prompting\train_network\config\task\liberogen_goal_chain.yaml:6).

BPP uses observation horizon 2, action horizon 16, 768-dimensional demonstration prompts, prompt chunks of 20, RGB plus end-effector position/orientation and gripper state, and execution horizon 12. Defaults include ten parallel environments and fifty test initial states. [libero_defaults.yaml](D:\000\college\robot\idea\behavior_prompting\behavior_prompting\train_network\config\task\libero_defaults.yaml:1), runner settings at line 101.

The preset has per-process batch 100, base learning rate 5e-5, AdamW weight decay 1e-6, bf16, EMA, clip 0.3, cosine scheduling and task-balanced shared-prompt batching: [libero_policy_dunetp.yaml](D:\000\college\robot\idea\behavior_prompting\behavior_prompting\train_network\config\libero_policy_dunetp.yaml:25). TrainPolicyWorkspace scales the learning-rate argument by process count: [workspace](D:\000\college\robot\idea\behavior_prompting\behavior_prompting\train_network\workspace\train_policy_workspace.py:71). Six-process R1 therefore records nominal global batch 600 and learning-rate argument 0.0003. Constant effective batch size for all tail batches was not established.

Native validation evaluates raw-model loss, then EMA is used for rollouts/checkpoints: TrainPolicyWorkspace.run, [validation](D:\000\college\robot\idea\behavior_prompting\behavior_prompting\train_network\workspace\train_policy_workspace.py:449), [EMA switch](D:\000\college\robot\idea\behavior_prompting\behavior_prompting\train_network\workspace\train_policy_workspace.py:474).

BaseWorkspace.save_checkpoint stores workspace state dictionaries, config and included counters; it does not itself capture a complete scheduler/RNG/EMA resume state. [base_workspace.py](D:\000\college\robot\idea\behavior_prompting\behavior_prompting\train_network\workspace\base_workspace.py:49). RolloutPolicyWorkspace uses the runtime model configuration rather than automatically restoring serialized checkpoint config: [rollout_policy_workspace.py](D:\000\college\robot\idea\behavior_prompting\behavior_prompting\train_network\workspace\rollout_policy_workspace.py:49). Config fidelity is part of checkpoint fidelity.

## Author checkpoint receipts

| Suite | Official repository revision | SHA256 |
|---|---|---|
| Combination | austinpatel/liberogen_spatial_combination @ 0e4c1fdf496592583acfbde51ce82880006aa0f3 | 74e0f841f3b86f1383adda23dab59fddee8806a4bcb5685ed7f826afb320c097 |
| Chain | austinpatel/liberogen_goal_chain @ ab2ce394ad4a30b83356083ebdd32cb528be87f2 | f37e769c9460810be5f59b0ed77e1503c9dbbf2ed9780da85fe2760aac0ef7b4 |

[Combination download receipt](D:\000\college\robot\idea\TS_BPP\audit\official_combination_checkpoint_20261001.json) and [Chain download receipt](D:\000\college\robot\idea\TS_BPP\audit\official_chain_checkpoint_20261001.json) record pinned source revisions and verified downloaded bytes. Their upstream links are [Combination](https://huggingface.co/austinpatel/liberogen_spatial_combination/tree/0e4c1fdf496592583acfbde51ce82880006aa0f3) and [Chain](https://huggingface.co/austinpatel/liberogen_goal_chain/tree/ab2ce394ad4a30b83356083ebdd32cb528be87f2). Online availability was not freshly checked.

The R0 driver restores pool_modality_pos=False, documented in the official preset, when missing from an old serialized config. This is a recorded model-config restoration. Strict loading reports no missing/unexpected keys. See author_model_config and loading, [evaluate_author_bpp.py](D:\000\college\robot\idea\TS_BPP\tools\evaluate_author_bpp.py:23), line 184.

R0 records fp32 inference, global seed 2, native environment seed 7 and prompt sampler seed 0. These are distinct roles; the published seed label does not independently establish all author training randomness. The summary reporting correction also flags an inaccurate historical attention note. That note must not be used to claim native attention calculation was disabled.

## Full R1 training and checkpoint selection

Preparation and selection receipts were inspected and source UID lists independently counted:
- Combination: 164 tasks, 3,280 train and 820 validation demonstrations.
- Chain: 311 tasks, 6,220 train and 1,555 validation demonstrations.
- Train/validation source UIDs are disjoint in both suites.

This is 20 train and 5 validation demonstrations per selected training task. It does not establish equality with an unavailable author run's exact episode selection.

Sources: [Combination preparation](D:\000\college\robot\idea\TS_BPP\audit\bpp_r1_combination164_13epochs_seed0_20261001\preparation.json), [selection](D:\000\college\robot\idea\TS_BPP\audit\bpp_r1_combination164_13epochs_seed0_20261001\selection.json), [Chain preparation](D:\000\college\robot\idea\TS_BPP\audit\chain311_preparation_20261001_metadata\prepared_run\preparation.json), [selection](D:\000\college\robot\idea\TS_BPP\audit\chain311_preparation_20261001_metadata\prepared_run\selection.json).

All six progress.rank*.json files for each run report complete, world size 6, full formal_epochs/completed_epochs and max_train_steps=null. Combination records 19,188 gradient steps; Chain records 30,478. Logged global_step can lag the final-state counter; it is not evidence of a shortened epoch.

Rank-0 training times were 2026-10-01 06:47:27-10:28:16 UTC for Combination and 11:25:30-17:02:43 UTC for Chain. [Combination rank0](D:\000\college\robot\idea\TS_BPP\audit\bpp_r1_combination164_13epochs_seed0_20261001\progress.rank0.json), [Chain rank0](D:\000\college\robot\idea\TS_BPP\audit\bpp_r1_chain311_7epochs_seed0_20261001\progress.rank0.json). Ranks 1-5 were also inspected.

Selected inference artifacts:
- Combination: /data/guanchenhao/ts_bpp/runs/bpp_r1_combination164_13epochs_seed0_20261001/checkpoints/epoch=0012-val_loss=0.014686.ckpt. Zero-based epoch 12; validation loss 0.014685858972370625; same epoch EMA; SHA256 768fd2702d68bde9365d7afc33801c2c66b97296599a67891071f3ac0953b540.
- Chain: /data/guanchenhao/ts_bpp/runs/bpp_r1_chain311_7epochs_seed0_20261001/checkpoints/epoch=0005-val_loss=0.013544.ckpt. Zero-based epoch 5; validation loss 0.013543513603508472; same epoch EMA; SHA256 70eb084dcb7f9fb400260a9c6750d40b6f91baff3a589a05184461518800ec9e.

Chain completed its seventh epoch afterward. Its final/latest inference checkpoint SHA256 is 3dbc17d0b86b9b496ddb981a125ee21281c1e66b0b8b34f482ea80362cad31b7. The measured 76.0% corresponds to the selected sixth-epoch EMA, not final seventh-epoch weights.

choose_validation_checkpoint enforces a saved one-entry validation manager and completed training: [evaluate_formal_bpp.py](D:\000\college\robot\idea\TS_BPP\tools\evaluate_formal_bpp.py:29). Both final result files pass strict loading and retain the normalizer unchanged after inference.

## Material deviations and their implications

1. Time alignment: Native replay pairs same-index stored observation/action arrays. R1 uses obs[i] to predict action[i+1], with executed history ending at i. The source action zero has no archived pre-action observation. This follows the reviewed post-action storage convention and changes the supervision from the same demonstration. Native conversion: [libero_replay_image_dataset.py](D:\000\college\robot\idea\behavior_prompting\behavior_prompting\train_network\dataset\libero_replay_image_dataset.py:353). Mapping: post_action_indices, [causal_time_sidecar.py](D:\000\college\robot\idea\TS_BPP\tools\causal_time_sidecar.py:28); CausalReplayContract, [causal_replay.py](D:\000\college\robot\idea\TS_BPP\implementation\tsbpp\causal_replay.py:129); Hdf5ReplayView slicing, [hdf5_replay.py](D:\000\college\robot\idea\TS_BPP\implementation\tsbpp\hdf5_replay.py:301). The selected mapping is verified; exact replay of every original simulator transition is not.

2. Prompt endpoint: R1's virtual paired sequence has length T-1. Real final observation obs[T-1] is available separately, but the trainer and evaluator explicitly record that it was not added to the native prompt. This is a material prompt-content change and unresolved sensitivity. [train_bpp_formal.py](D:\000\college\robot\idea\TS_BPP\tools\train_bpp_formal.py:152), [evaluate_formal_bpp.py](D:\000\college\robot\idea\TS_BPP\tools\evaluate_formal_bpp.py:152), get_terminal_observation at [hdf5_replay.py](D:\000\college\robot\idea\TS_BPP\implementation\tsbpp\hdf5_replay.py:354).

3. Split/normalization: R1 explicitly selects 20/5 UIDs and normalizes from a train-only replay view. Native dataset uses its seeded generic validation mask and computes statistics over the replay buffer. CanonicalLiberoDataset.get_normalizer, [canonical_libero_dataset.py](D:\000\college\robot\idea\TS_BPP\implementation\tsbpp\canonical_libero_dataset.py:255); native LiberoReplayImageDataset.get_normalizer, [libero_replay_image_dataset.py](D:\000\college\robot\idea\behavior_prompting\behavior_prompting\train_network\dataset\libero_replay_image_dataset.py:222).

4. Pairing: R1 chooses a complete prompt first and excludes its episode UID from same-task query-window sampling. Native task-shared batching does not impose this exact exclusion. CrossEpisodeBatchbyTask, [cross_episode_batching.py](D:\000\college\robot\idea\TS_BPP\implementation\tsbpp\cross_episode_batching.py:174).

5. Selection/diagnostics: R1 disables training-time held-out rollouts and action-MSE sampling and selects minimum validation loss. Official modifiers select maximum held-out success. Raw-model validation loss selects same-epoch EMA weights, so selection loss does not directly evaluate the saved EMA model. [train_bpp_formal.py](D:\000\college\robot\idea\TS_BPP\tools\train_bpp_formal.py:97).

6. Runtime: Full epoch-boundary resume state and lifecycle hooks are additional engineering. The remote native workspace is modified and should not be described as byte-identical to original HEAD.

The same original demonstrations can support standard BPP training without recollecting a source dataset. They do not automatically provide verified stage/current-condition/action-effect labels merely because the overall demonstration succeeded. These labels require a separate derivation and verification contract from preserved signals. Same demonstrations and same supervision are different claims. This audit proposes no TS main-design change.

## Evaluation protocol and failure evidence

The ten held-out tasks each use fifty benchmark initial states and full held-out demonstration sources as prompts. All ten R1 input receipts contain fifty ordered prompt UIDs. Native LiberoImageRunner loads one prompt batch and reuses its first ten slots across five initial-state chunks; fifty trials are not fifty independently sampled prompts. [libero_image_runner.py](D:\000\college\robot\idea\behavior_prompting\behavior_prompting\train_network\env_runner\libero_image_runner.py:430).

Both protocols retain environment seed 7, prompt sampler seed 0, ten environments, execution horizon 12 and base max_steps=550. Native setup adds twelve open-gripper settling steps: [runner](D:\000\college\robot\idea\behavior_prompting\behavior_prompting\train_network\env_runner\libero_image_runner.py:115). Success uses simulator reward, not action-fitting loss: [scoring](D:\000\college\robot\idea\behavior_prompting\behavior_prompting\train_network\env_runner\libero_image_runner.py:879). R1 results explicitly record fitting=false.

Historical Combination CPU checkpoint inspection failed with "ValueError: State tensor key sets differ": [failed receipt](D:\000\college\robot\idea\TS_BPP\audit\completed_combination_checkpoint_cpu_20261001\result.json). A separate CPU formal-evaluation receipt is only prepared_not_evaluated: [receipt](D:\000\college\robot\idea\TS_BPP\audit\formal_combination_eval_cpu_20261001_v1\result.json). Neither is a passed inspection. Later full simulator inference passed strict loading; that establishes inference availability but does not explain the historical tensor-comparison failure.

Chain CPU inspection passed, with recorded final counters, raw-model and final EMA reconstruction: [receipt](D:\000\college\robot\idea\TS_BPP\audit\completed_chain_checkpoint_cpu_20261002\result.json). This is not an independently performed interrupted-versus-uninterrupted training equivalence experiment.

## Remaining publication gates

- Label R0 and R1 separately. A method comparison against R1 must match source UIDs, causal timing, prompt availability, epoch budget, selection and evaluation. R0 remains an author reference.
- Run independent training seeds under a fixed protocol; report task-wise outcomes and uncertainty across seeds. Do not treat all within-run rollouts as independent training replicates.
- Resolve the Combination CPU state-key comparison failure and retain a passed inspection receipt for selected inference, final raw/EMA and resume states.
- Preserve original commit, exact remote diff, resolved config, selected-source hashes, frozen adapters, checkpoint hashes and environment versions. Frozen adapter trees alone do not recreate the modified external BPP checkout.
- Establish bounded alignment/prompt-endpoint sensitivity before attributing R0/R1 score gaps. Exact-author-protocol reproduction is a distinct experiment.
- Retain learning/validation curves and representative actual simulator success/failure videos. Result JSONs contain media paths, but this audit did not watch the videos or establish publication-ready curve artifacts.
- Keep test-family selection fixed; record a further held-out evaluation policy before repeated test-driven design tuning.

No new run was launched or proposed as already authorized. No production or TS design file was changed.

## Independently recounted task outcomes

Every entry below is successes out of 50. Rows are joined by exact task UID, not report order.

### Combination

| Task | R0 | R1 |
|---|---:|---:|
| pick_up_the_black_bowl_from_table_center_and_place_it_on_the_cookie_box | 45 | 28 |
| pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate | 37 | 29 |
| pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_in_the_black_bowl_next_to_the_ramekin | 36 | 31 |
| pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_stove | 45 | 46 |
| pick_up_the_black_bowl_on_the_cookie_box_and_place_it_in_the_black_bowl_on_the_wooden_cabinet | 48 | 46 |
| pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_wooden_cabinet | 0 | 1 |
| pick_up_the_black_bowl_on_the_plate_and_place_it_in_the_black_bowl_on_the_table_center | 42 | 17 |
| pick_up_the_black_bowl_on_the_plate_and_place_it_on_the_table_center | 41 | 24 |
| pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_ramekin | 49 | 49 |
| pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_between_the_plate_and_the_ramekin | 49 | 32 |

### Chain

| Task | R0 | R1 |
|---|---:|---:|
| open_the_middle_drawer_of_the_cabinet_and_then_put_the_cream_cheese_on_the_stove | 46 | 39 |
| open_the_top_drawer_and_then_put_the_wine_bottle_on_top_of_the_cabinet | 46 | 49 |
| push_the_plate_to_the_front_of_the_stove_and_then_put_the_bowl_on_the_plate | 30 | 19 |
| put_the_bowl_on_the_plate_and_then_put_the_cream_cheese_in_the_bowl | 42 | 30 |
| put_the_bowl_on_top_of_the_cabinet_and_then_put_the_cream_cheese_on_the_plate | 47 | 36 |
| put_the_cream_cheese_on_the_plate_and_then_put_the_bowl_on_the_cream_cheese | 41 | 38 |
| put_the_cream_cheese_on_top_of_the_cabinet_and_then_put_the_wine_bottle_in_the_bowl | 44 | 45 |
| put_the_wine_bottle_in_front_of_the_stove_and_then_put_the_bowl_on_the_stove | 47 | 44 |
| put_the_wine_bottle_on_the_rack_and_then_put_the_bowl_on_top_of_the_cabinet | 41 | 30 |
| turn_on_the_stove_and_then_put_the_bowl_on_the_stove | 50 | 50 |
