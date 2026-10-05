# Current TS-BPP training acceptance state

This is a current evidence checkpoint following the longest-prompt check and
one authorized recovery replicate on 2026-10-02 UTC. Formal complete TS-BPP
training is still unstarted. Prior small pilots are not benchmark results.

## Completed evidence to reuse

- Native lifecycle code supports optimizer/scheduler, complete-model EMA,
  checkpoint persistence and epoch-boundary resume. Its engineering tests
  include exact resumed-state equality and exactly-once uneven distributed
  validation. These are not full-model distributed-run acceptance.
- The Chain causal source contract covers 7,775 episodes, including 6,220 TRAIN
  and 1,555 VAL. The complete clock registry binds the same coverage and reviewed
  R1 timing assumptions. It does not supply semantic labels or verify all RGB
  timestamps. See `joint_b100_and_full_clock_registry.md`.
- The 477-row maximum TRAIN prompt passed logical B100, U=4, H=16, 6,400 real
  targets per update, with two optimizer and EMA updates on the full model.
  Microbatch one was used; the second allocated peak was 40,483,769,344 bytes
  and the measured update took 232.827971 seconds. No prompt truncation or
  ground-truth stage was used. See `longest_prompt_native_batch.md`.
- Eight original successful TRAIN episodes have hash-verified separate P
  physical references. This is one cream-cheese task, not eight task families.
  See `original_physical_fit_bundle.md`.
- One newly authorized fixed-condition recovery replicate executed 453 controls
  and failed native regrasp. All 26 recording/audit checks passed. The unchanged
  P projection now contains current-hold positive and negative windows while
  keeping the historical grasp event distinct. Failed actions have zero
  imitation weight. See `recovery_transport_drop_recheck.md`.
- Storage ceiling is 400,000,000,000 decimal bytes. Historical frozen plans and
  receipts are not silently rewritten. See `storage_budget_400gb.md`.
- The callable `LiberoJointRunner` now connects the actual joint policy,
  predicted runtime, stage lookup and native action conversion to continuous
  T+1 execution receipts. Fourteen CPU fixture tests passed in 5.477 s; native
  wrapper imports passed. Independent review approved the implementation and
  final model-completed counterexample. No native simulator rollout or learned
  task success was tested. See `libero_joint_runner.md` and its debug visual.

## Gates still open

1. **Complete supervision integration:** physical references have not become
   qualified prompt-local transition registration and attempt-bound effects.
   Unknown labels must remain masked. Historical grasp completion cannot be
   substituted for current holding or a new attempt's effect. The new failed
   controller trajectory is not a successful corrective BC demonstration.
2. **Invariance integration:** `structured_training.py::invariance_loss` has the
   shared-query/noise primitive, but `compute_loss` currently reports zero
   invariance support. A reviewed pair manifest, compatible process/role
   windows, source bindings and a separate predicted runtime for each prompt
   are still required. Task identity alone is insufficient.
3. **All-loss and fit acceptance:** the longest-prompt test has action and
   selection gradients; match, boundary, locator and invariance support is zero
   there. It does not satisfy all relevant losses having meaningful gradients
   or the required 8-16-episode fit diagnostic.
4. **Observation-only online quality and calibration:** offline privileged
   targets cannot provide deployment quality, rollback checks or actor inputs.
   A callable closed-loop runner alone does not calibrate these checks.
5. **Full distributed execution and throughput:** longest-prompt microbatch one
   is measured; full-model DDP and all-loss/pair peak memory are not. Native
   per-rank B100, complete prompts and U=4 must be preserved. There is no accepted
   whole-run duration estimate. Installed Accelerator's retained prepared epoch
   loaders remain a host-memory question; no private compatibility patch is
   authorized or implemented.
6. **Formal preparation and evaluation binding:** current
   `JointTrainPolicyWorkspace` explicitly refuses native BPP rollout/sample
   readers. The TS callable runner has engineering acceptance; reviewed
   prompt/checker/trial bindings, real native execution and checkpoint
   evaluation integration still require acceptance. The old BPP
   formal-config world-size guard still permits at most six GPUs; the user's
   later authorization permits all eight idle GPUs. That stale guard must be
   updated before an eight-GPU launch, rather than bypassed.
7. **Scientific comparison:** W remains separate; P data must be equally
   accessible to BPP. U=4 can expose more query targets than native single-query
   BPP, and TS includes a real independent terminal observation. Matched data,
   target/compute and endpoint/history controls are still required. Lower fitting
   loss and engineering checks are not held-out LIBERO success or a CVPR claim.

## Scope for continued work

Reuse completed evidence rather than rerunning identical short pilots or
recollecting the same failed controller branch. Finish the remaining approved
joint-loss/data/evaluation interfaces, test their actual route and then measure
the relevant full-model configuration. Preserve the main full method scope.
The one authorized recovery replicate has been consumed; additional intervention
or changed controller/path collection requires discussion with the user.
No automatic seed/offset search until success is justified by this authorization.
