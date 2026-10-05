# Paired prompt invariance: bounded engineering acceptance

## Result and scope

The approved M11.5/E7.4 paired-prompt objective now has an executable route from
an explicit reviewed JSONL manifest through canonical replay, native task and
validation batching, the joint policy, logical microbatch backward and workspace
logging. It is no longer a permanently zero placeholder when trusted pair
support is supplied. No real semantic pair manifest was produced by this work.
The CPU fixtures use synthetic receipts and random model weights. This does not
establish learned path separation, LIBERO success or formal training readiness.

The native focused suite passed 76 tests in 135.502 seconds, exit 0. An additional
weighted paired whole-batch versus microbatch regression passed one test in
1.625 seconds, exit 0, comparing every parameter gradient, including matching
absent gradients. These are separate invocations, not a claimed 77-test suite.
The final independent review found no remaining HIGH/MEDIUM findings and approved
this bounded engineering route. Paired bf16/DDP behavior, real annotations,
calibration and the longest two-prompt GPU memory remain unverified.

## Production route and safeguards

- `implementation/tsbpp/prompt_pair_supervision.py` defines
  `ReviewedPromptPairManifest`, typed pair provenance, explicit process/role/
  current-condition compatibility, confidence and approved source/time receipts.
  Missing or unknown support receives zero invariance weight. Task identity
  alone does not establish a valid pair. Manifest hashes are checked on use.
- `implementation/tsbpp/canonical_joint_batch.py` constructs the independent
  immutable source-hash request, loads a complete distinct alternate prompt and
  binds query clocks and rows. Its provider cannot mutate the adapter's source
  receipts. Two prompt episodes are excluded from the query pool.
- `implementation/tsbpp/joint_task_batching.py` reserves the alternate prompt
  before native TRAIN query sampling. VAL fixes each query's alternate before
  grouping, preserving exactly-once query coverage and pair support across
  batch sizes. Native logical quotas remain intact; pair reservation changes
  the eligible query pool and is reported explicitly.
- `implementation/tsbpp/structured_training.py` uses independent prediction-owned
  runtime state for both prompts, one shared current-query encoding and identical
  normalized actions, noise, perturbation and diffusion timesteps. Both prompt
  branches receive invariance gradients. Ground-truth stage and pair annotation
  values do not enter actor conditioning.
- `implementation/tsbpp/structured_obs_encoder.py` supports the explicit shared
  current-query encoding. Approved soft predicted-stage training is retained;
  deployment confidence gates remain separate.
- `implementation/tsbpp/logical_batch_gradients.py` slices pair provenance and
  support with query rows, preserves weighted whole-batch denominators and
  encodes both prompt graphs once per measurement/replay pass. Pre-encoded
  paired inputs require an explicit shared alternate encoding.
- `implementation/tsbpp/joint_workspace.py` instantiates an explicit pair provider
  when configured and logs actual support and pair status.

Tests are in `implementation/tests/test_prompt_pair_training.py` and
`implementation/tests/test_canonical_joint_batch.py`. Review corrected a raw
input guard error, alternate per-microbatch re-encoding, validation support
depending on unrelated batch members, and mutable independent source receipts.
Their counterexamples now have passing regression coverage.

## Executed evidence and source binding

Remote audit root:
`/data/guanchenhao/ts_bpp/audit/paired_joint_training_20261003_v1`.

- `tests_v1.log` preserves the initial failed command: a nonexistent test module
  was listed. This was a command error; the successful invocation is
  `tests_v2.log`. The failed evidence was not overwritten.
- `tests_v2.log` covers paired training, structured training/encoding, canonical
  batching and the native workspace. Native checkpoint ResourceWarnings remain
  visible and were not patched.
- `paired_backward_regression.log` records the extra all-parameter gradient
  check with unequal confidence and missing support, fixed shared randomness.
- `executed_sources_v1/` freezes all 74 small TS package/test Python files.
  Receipt SHA256:
  `758fbaa78fb42313d29b4628e59058bcd81279929087101b26b8ee285f627485`.
  Native BPP commit: `ec29e62dde999ac3423df7d99a773c1dd28b480e`.
  All nine changed live files match their frozen counterparts. Production
  files were unchanged after the 76-test run; the test file then added the
  separately executed regression and visualization helper.
- `engineering_visual_v1/receipt.json` SHA256:
  `a1729a4d975f167df93f9d97d3a82e61ceac65c55b66c6e1ed6cb7cae4a74510`.
  The renderer executed from frozen sources, exited 0 and used CPU only with
  zero optimizer updates. Invariance support was 40 weighted targets; both
  prompt-memory gradient norms were nonzero. Shared-randomness checks passed
  at all four query steps. Unknown pair support produced zero invariance loss
  while retaining 64 action targets and four native diffusion calls.
- `engineering_visual_v1/paired_training_trace.png` SHA256:
  `8e390a6704b24acf16359938273051cfb7bb7321b912bc9cb4bc3c87c711a282`.
  The plot was visually inspected. Small receipts, test logs and this plot are
  copied locally under `log/2026-10-03/paired_invariance_evidence/`; no datasets
  or model weights were downloaded.

One inspection command failed due to remote shell quoting before reading any
evidence. A subsequent direct read succeeded. It did not rerun training or
change an artifact. The authoritative results above were read from terminal
logs and hash-verified files.

## Remaining work and related authorization

Real process-compatible pair labels, prompt-local transition registration,
directed endpoint correspondence and attempt-bound effect supervision remain
required. Historical grasp completion is not current holding and cannot label
a new attempt's completion. Failed recovery controls are not corrective BC.
All-loss real-data fit, full-model paired GPU/DDP acceptance, observation-only
calibration and actual closed-loop evaluation are still pending. Formal complete
TS-BPP training has not started.

The independent all-idle-GPU authorization update is complete; see
`formal_gpu_authorization.md`. It removes the stale six-GPU upper bound while
preserving the default, native scaling and historical frozen plans. The current
storage ceiling is 400000000000 decimal bytes.

The single authorized P recovery replicate has already been consumed and failed
native regrasp. Its retained recording and physical-label projection are in
`log/2026-10-02/recovery_transport_drop_recheck.md`. This work did not recollect,
change seeds/controllers, launch a formal run or claim recovery success.

The dated 2026-10-02 acceptance ledger remains historical evidence. Its
permanently-zero invariance route and stale six-GPU guard statements describe
that earlier checkpoint; this report records their engineering resolution.
