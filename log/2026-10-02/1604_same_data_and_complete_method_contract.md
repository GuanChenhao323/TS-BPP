# Continuation: same-demonstration comparison and complete-method readiness

Recorded by Codex after read-only checks on 2026-10-02. The user explicitly resumed the task after pausing and clarified that agents should own independent complete workstreams, not fragments of the TS-BPP implementation.

## Independent work ownership

Codex owns the complete TS-BPP method, supervision, native training integration and recovery chain. Separate agents own (1) original BPP baseline reproducibility audit and (2) a primary literature evidence ledger. They do not change production implementation, depend on one another, or launch training. The initial fragmented assignments were interrupted and replaced.

## User question: why not train TS-BPP on the same BPP data?

That comparison is necessary and remains in scope. P is a label-provenance category, not a different dataset requirement. The same original demonstrations can be used for action imitation and, where physically reconstructable and correctly timed, for separate privileged offline auxiliary supervision.

Distinguish three comparisons:
1. Same demonstrations and action-imitation supervision: tests the trainable structural architecture under matched schedules and evaluation. A BC-only ablation does not establish trained physical-effect recognition when its auxiliary heads have no learning signal.
2. Same demonstrations with audited state/effect supervision: tests the complete TS objectives with an explicitly reported additional supervision source. It must not be described as identical supervision to action-only BPP. Appropriate controls must separate structure from additional supervision.
3. Additional corrective demonstrations: a separate intervention/data experiment, with the same qualified correction data available to BPP. Corrective data is not required to first evaluate generalization from successful demonstrations under controlled failures.

The complete method is not replaced with a BC-only simplified model. Existing successful-source demonstrations should be assessed before collecting more data; the single failed recovery reference bundle is not a prerequisite for all comparisons.

## Direct source-data verification

Metadata only was read from:
`/data/guanchenhao/ts_bpp/data/canonical/libero_gen_goal_chain_hdf5/demonstration_data/libero_goal_chain_secondstep_view/put_the_cream_cheese_on_top_of_the_cabinet_10_demo.hdf5`, train `demo_44`.

The source has 213 rows of actions and abs_actions (7D), two 128x128 RGB streams, end-effector, gripper and joint observations, and `states[213,79]`. Stored model XML, initial state and seed attributes are present. Object-contact and physical-goal sidecars are not among the listed datasets.

This supports inspecting physical labels from the same demonstration source; it does not establish that labels have already been reconstructed or that every condition is observable in RGB. Source rewards/dones are not dense physical truth.

The earlier alignment reports use original save-source post-action semantics. Original `obs[t]` matches the next saved simulator state in examined moving intervals; the original terminal observation has no next stored state in this representation. The recovery recorder uses a different T+1 pre-action schema. The new P recovery builder must not silently ingest an original HDF5 as if those time contracts were identical. Reconstructing a state is not executing a successful policy or reproducing its controller history.

## Current trainer, actual evidence and interpretation

`implementation/tsbpp/structured_training.py::JointStructuredDiffusionPolicy.compute_loss` computes native action diffusion loss and separately maps trusted window supervision for locator, effect and boundary losses. Without that supervision, those objectives have zero weight. The current compute_loss interface explicitly sets invariance to zero when no reviewed compatible pair is provided.

`implementation/tsbpp/stage_lookup.py::StageAwarePromptLookup.forward` detaches beta when `stop_gradient_beta=True`; this is the current documented design. Hard runtime decisions also are not differentiable training targets. Consequently, simply running more BC epochs is not evidence that the locator and verifier learn the intended physical judgments.

The existing `audit/joint_real_batch_cuda_20261002_v2/report.json` records zero optimizer steps, 128 action steps without lookup and zero nonzero gradients for locator, verifier, evidence encoder and history features. Importantly, that smoke deliberately uses rejecting runtime settings (locator probability 1.0, entropy 0.0, retry budget 0). Its zero lookup rate is not a measured normal-training rate and must not be generalized to every TS configuration. Its auxiliary labels also were absent. It proves a limited input/backward interface, not full-method training readiness.

Full-method acceptance still requires actual permitted-input producers, active auxiliary and invariance objectives, valid causal data, optimizer/EMA/checkpoint inclusion and a closed-loop runner. Readiness checks should verify these, without changing gains, fabricating labels or reducing required epochs.

## Recovery call-chain evidence

Original BPP source `generate_demonstrations.py::complete_stage` calls `move_and_grasp_object`, which returns before `grasp_object` when `move_from_to` fails. The first action in `grasp_object` is a close command (+1). Existing trial_004 emits 174 open commands (-1) during retry and returns false. With the pinned native source and recorded action stream, the retry did not enter its ordinary closure step.

The actual final high-level move_to_pose arguments were not logged, so exact failed subphase remains unproven. A read-only inverse-control diagnostic used the native default positional gain 6 and unsaturated commands. Under those assumptions, the final 30 commands imply a constant requested target at approximately [-0.00894,-0.15683,1.08100] m and position error 55.9 mm. The last command is unsaturated. That exceeds both the 10 mm default gate and 4 mm cream-cheese final-grasp gate. The stored OSC controller goal is a different, low-level delta goal and must not be substituted for the high-level requested pose.

These conditional estimates support instrumenting the actual nested movement calls and checking reachability/contact geometry. They do not establish collision, friction, a bad quaternion or a repair. No controller source, gains, target poses, physical data, model weights or global environment was changed.

## Primary baseline/source checks

Live remote baseline status:
- Modified `behavior_prompting/train_network/workspace/train_policy_workspace.py`: lifecycle hooks and resume range (20 additions/1 deletion).
- Untracked `environment.cuda128.yml`.
- Local original BPP remains clean at `ec29e62dde999ac3423df7d99a773c1dd28b480e`.
- Native generator's normalized LF SHA matches local and remote source: `05326167c4b18bdffc527274db19a114b53d8e7e6320817eeb08db2286dd19bd`. The local raw CRLF hash differs; no semantic generator difference was demonstrated.
- Remote R1 Combination result hash `2f5bc96ed73ee1b84581d5825581fe8308a37a6dad7ca7d1d9fcf93ce2dc6dd0` and Chain result hash `73df67354ca25127cc8aae217d1b5f37179eecfef7ddf97d19fd1b2ee1c6add3` match the local files.

Baseline protocol/score conclusions belong to the standalone baseline audit. Author-checkpoint and self-trained causal runs are separate tracks, not automatically interchangeable references.

## Execution status

No formal TS training, new rollout, parameter search, package installation or raw-data download occurred in this continuation. New evidence changes the next priority: retain same-original-data comparison, distinguish data from supervision, and establish which complete-method modules receive learning signals before spending full training runs. The existing A03 authorization remains valid; it does not authorize claiming P labels, BC ablations or engineering checks as full-method success.

