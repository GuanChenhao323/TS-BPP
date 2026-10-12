# Code review: KSP v5 implementation (commit 1ecd6ec) vs `v5_FINAL_key_belief_prompting.md`

Reviewer: Fable (method lead), 2026-10-12. Files read: `implementation/ksp/model/{key_state_encoder,key_belief,policy}.py`,
`implementation/ksp/data/{belief_align,ksp_batching}.py`, `implementation/ksp/heuristics.py`, `datagen/publish.py`,
`train_workspace.py`, `tools/ksp/train_ksp.py`, eval diffs (`libero_rollout.py`, `eval_run.py`), tests
(`test_belief_numpy.py`, v5 section of `test_model_server.py`), and the R1 base class attributes the belief code relies on
(`tsbpp/cross_episode_batching.py:104-126`). No code edited.

Overall: faithful to v5. The belief enters only as an input (per-layer additive bias, `belief_w` init 0), the loss is
unchanged, nothing self-referential, step-0 equivalence is tested (`test_v5_belief_w0_open_gates_equal_native`,
`test_v5_w0_output_independent_of_belief`). Two issues must be fixed before the K1 runs (S1, S2); the rest are protocol /
diagnostics.

## 1. Deliberate deviations

| # | deviation | verdict |
|---|---|---|
| D1 | kernel uses DETACHED soft ranks (`_compile` returns `ranks=ranks.detach()`, key_state_encoder.py:524) | ACCEPT. No gradient from the belief path into the gate is the conservative choice (otherwise the gate could reshape ranks to fit the arc-length alignment). Keep as an ablation idea only. |
| D2 | prompt-side alignment in the prompt's own (warped) step domain, c* = t*//20 without `frames` (belief_align.py docstring; ksp_batching.py:179) | ACCEPT. The warp preserves gripper sign changes exactly and arc length up to chord-vs-arc error of merged 50 ms steps (negligible); the warped chunk grid is what the model sees, so aligning in that domain is the right thing. |
| D3 | EC training belief = full-raw-episode global arc fraction (`ksp_hist_arc_frac`, publish.py) aligned by rule `history` | ACCEPT, with one caveat for the record: the conflict it produces is MILD (P1 slip: prefix arc is small, fraction ~0.23 -> approach; P3 drop mid-transport: ~0.38 -> early transport, i.e. ~1 key ahead). The explicit 15 % "ahead" corruption carries most of the override training; EC's role is to pair ahead-ish beliefs with real recovery targets. Fine. |
| D4 | K1_hist trains with mix (1,0,0,0) but EC rows still get history beliefs + recovery targets | REJECT as the history-trusting control (see S2). |
| D5 | q0 = last-layer attention, mean over heads and the first 10 query rows of the prior-free pass; per-row filters for Bp == B; b_0 = e_1 | ACCEPT (matches v5 §2.3). |

## 2. Mismatches / defects

### S1 (high, train/test mismatch of the injected input): inference injects log(b/max b), training saw Gaussian kernels
- Training: `_train_belief_kernel` (key_state_encoder.py:620-641) feeds clamp(-(r_i - rho*)^2 / 2 sigma^2, -3, 0): unimodal,
  exactly 0 at the centre, -0.89 at distance 1, -3 beyond distance 2.
- Inference: `key_belief.belief_bias` (key_belief.py:33) feeds clamp(log(b_t / max b_t), -3, 0) (key_state_encoder.py:672):
  a filter posterior is often wider or bimodal (e.g. 0.45/0.45/0.10 -> 0, 0, -1.5), i.e. an input pattern the model never
  saw during training; after an injected regression the posterior is exactly the bimodal case.
- Fix: add `belief_inject` in {'kernel' (new default), 'logratio' (current)} to `DEFAULT_KSP` / `set_belief_filter`.
  'kernel': rho_hat = sum_k b_t(k) * k (expected key index, 1-based; alternative 'argmax'), then
  bias_i = clamp(-(rank_i - rho_hat)^2 / (2 sigma^2), -3, 0) over kept columns with `sigma = belief_sigma`. The filter is
  then used only to locate the centre, and the injected input has the training distribution by construction. Keep
  'logratio' as an inference ablation. One extra unit test: with b one-hot on key k the kernel bias equals the training
  kernel of a clean belief centred at rank k.

### S2 (high, control validity): K1_hist is not a history-trusting control
- `tools/ksp/train_ksp.py:58,66`: K1_hist = clean beliefs (mix (1,0,0,0)), but `ksp_batching._beliefs` (ksp_batching.py:186-189)
  still gives EC rows the `history` (ahead) belief together with recovery action targets. That TEACHES state override on
  exactly the conflicts the control is supposed to be unable to resolve, so the "history-trusting fails on regression"
  row of the crossover figure would be contaminated.
- Fix: add `belief.ec_rule` in {'history' (default, K1), 'state'} to `DEFAULT_BELIEF`; with 'state' skip the
  `ksp_hist_arc_frac` lookup so EC rows are aligned with the cropped recovery span's own anchors/arc (segment rule: a P1/P3
  span has the normal anchor count regrasp -> release). Set `BELIEF_DATA['K1_hist'] = dict(mix=(1,0,0,0), ec_rule='state')`.
  Evaluate K1_hist with `--belief-mode filter --belief-param eps=0`. Log `rule` counts per variant in `ksp_train_log`.

### S3 (medium, calibration): systematic offset between the training centre and what q0 attends to
- Training centre rho* = rank of the chunk where the demonstrator WAS at the same progress; BPP-style attention tends to
  sit on the NEXT milestone (BPP Fig. 5). At inference the filter is driven by q0, so b_t will centre ~+delta keys ahead
  of the training convention; the model may read that as the "ahead" corruption and discount it.
- Fix (W2 diagnostic, as proposed by Opus, made mandatory): on validation queries, teacher-forced prior-free q0 argmax
  rank minus rho* histogram for A1 and K1 (per suite). Add `belief_center_offset` (float, default 0) to the filter
  params, applied as rho_hat - delta in 'kernel' injection, delta = histogram mode (report the fraction with |diff| <= 1).
  If the distribution is bimodal or |mode| >= 2, the belief design is at risk (kill signal for K1 before W3).

### S4 (medium, semantics of sigma during the dense phase)
- `belief_sigma = 0.75` is in rank units (key_state_encoder.py:68,638). In the lambda = 0 phase ranks equal chunk indices,
  so the clean kernel is +-0.75 CHUNKS wide while the arc-length alignment across different demos is easily +-1 chunk off:
  the model first learns that "clean" beliefs are unreliable, and w may settle near 0 before the gate sparsifies. As gates
  close, rank distances shrink and the kernel widens in chunk terms automatically, which is the intended regime.
- Fix (cheap): `belief_sigma_dense = 1.5` used while progress < lambda_end (0.4T), then linear to `belief_sigma` by 0.7T;
  log per-step the "belief off-by" (|q0 argmax rank - rho*| teacher-forced on 1 batch every `log_every`). Keep 0.75 as the
  final value (AC).

### S5 (low, validation semantics): validation loss never uses a belief
- `_read` (key_state_encoder.py:692): in eval mode with the prompt in the batch (not cached) kb = None, so the validation
  loss of K1 is the state-only loss. Fine for checkpoint selection (final EMA anyway) but document it; add to the JSONL a
  periodic teacher-forced training loss with clean belief vs flat belief (same batch) as the direct measure that the belief
  is being used (expected: clean < flat once w > 0).

### S6 (low, test coverage): missing unit tests from v5 §3
- Present: 1 (w = 0 + open gates == BPP), 2 (w = 0 independence), 3 (kernel values), 4 partially (identity, speed-2x,
  anchor mismatch, EC ahead), 5 (filter), 7 implicitly. Missing: v5 §3.6 "prior-free pass with w = 0 equals the KSP
  forward" (compare `_decode([bias]*L)` with the native decoder output on the same inputs — guards `_decode` drift), and
  "belief never changes dropped columns" (bias stays -13.8 with any kb; trivially true because kb is clamped to [-3, 0]
  but assert it). Add both (cheap).

### S7 (low, protocol): `fixed_keep_fraction` for arclengthK / changepointK
- Same as v4-review S6: the controls must use A1's realised kept fraction per suite (`--fixed-keep-fraction`). Not a code
  change; record in the run protocol.

## 3. Specific checks requested

- Train/test mismatch kernel vs log(b/max b): real, see S1 (fix = kernel injection).
- Belief centre offset: real, see S3 (fix = mandatory W2 diagnostic + `belief_center_offset`).
- DDP graph completeness for `belief_w`: OK. `_read` adds `w[l] * 0.0` when no belief (key_state_encoder.py:699-700) and
  `w[l] * kb` otherwise; `belief_w` is in `ksp_parameter_names` (warm start tolerates it missing) and in the new-params
  optimizer group (0-dim? no: shape (6,), dim 1 -> no weight decay; correct).
- EMA / state_dict safety of `__dict__` attributes: OK. `_ksp_belief_batch` and `_ksp_action_normalizer` bypass
  `nn.Module.__setattr__`, so they are neither parameters, buffers nor submodules; EMA tracks parameters only; checkpoints
  unchanged. `policy.compute_loss` clears `_ksp_belief_batch` in a `finally` (policy.py). The normalizer attribute points
  at the policy's own `normalizer['action']` module (already on device).
- Multiprocessing: OK for fork (default on Linux / accelerate). `belief_config` / `warp_config` are class attributes set
  in `KSPTrainPolicyWorkspace.run` before DataLoader construction; per-worker caches `_ksp_profiles` (one `ArcProfile` per
  segment, ~T floats each) and `_ksp_ec_hist` are rebuilt per worker (fine). If the start method is ever 'spawn', both
  configs would be lost silently -> add an assertion in `__getitem__` that `belief_config is not None` when the policy
  expects beliefs (the policy raises on a missing `ksp_belief` only implicitly: `_train_belief_kernel` returns None and
  trains state-only — make this LOUD: in `compute_loss`, if `use_belief` and training and `batch` has no `ksp_belief`,
  raise).
- Row indexing: `_TaggedSubset` records the main-dataset index; `_query_indices = dataset.sampler.indices` rows are
  (within, episode, task) (cross_episode_batching.py:113); `_is_ec` is indexed by task segment, `_episode_uids` by episode:
  consistent with `_beliefs` (ksp_batching.py:183-189). `t_within` is the first supervised action index (R1 obs[k-1] ->
  action[k]); one 20 Hz step off the observation time — negligible.
- `_raw_chunk_actions` unnormalises the normalised prompt actions with the policy normalizer before the arc-length /
  changepoint heuristics: correct (prompt actions reach the encoder normalised). `A = 10` hard-coded: LIBERO and UMI both 10.
- Filter: transition rows renormalised, back-jump mass eps spread uniformly over earlier keys, q floor 1e-3, b_0 = e_1,
  per-row filters, reset on `prompt()`/`reset()`: matches §2.3. 'history' mode = kappa 0 (pure prediction): matches the
  free ablation list.
- Prior-free pass: `_decode(..., [bias] * L)` with w ignored, attention taken from the last layer, sinks removed,
  columns summed per chunk via `chunk_index`, restricted to kept keys: matches §2.3 step 1. Cost = one extra decoder pass.
- M1_belief (dense model, belief over chunks): `keep = valid` so K = n and ranks = chunk index; the filter's stay/+1/+2 per
  control cycle is in CHUNK units, hence tempo-dependent by construction — this is the intended control. Note in the paper
  that sigma is then in chunks.

## 4. Learning-dynamics notes (no code change)
- The belief bias enters the same logits as the gate bias. For a kept key far from the centre the sum is
  log z_i - 3 w_l; with w_l learned up to ~1 that is a soft -3, never a mask (clip), as specified. If w_l grows beyond ~2
  the belief becomes effectively hard; log `belief_w` (done) and cap at 2.0 via clamp in `_read` (one line) — recommended.
- Because kb is detached and rho* comes from the data, the only coupling between belief and gate is through the actor's
  loss: keys that the belief never centres on (e.g. the first/last chunk) get less attention and hence weaker defence
  against the per-key price. Expect a slightly lower kept fraction in K1 than in A1 at the same lambda; compare
  `expected_keys` logs; it is not a bug.

## 5. Smoke additions (before the K1 runs)
1. One batch dump: `ksp_belief.rule` histogram (segment / global / history / none) per variant; for K1 on Combination+EC
   the history rule must appear only on EC rows; for K1_hist (after S2) never.
2. Teacher-forced belief off-by histogram (S3) on 200 validation queries of A1 (needs only the A1 checkpoint).
3. `belief_w` trajectory over the first 1k steps of K1: must leave 0 (|w| > 0.05 by 1k steps); if not, S4 is the first
   suspect (sigma too narrow in the dense phase).
4. Rollout trace sanity on 2 tasks: `b` monotone-ish on clean rollouts, back-jump within <= 3 control cycles after a P3
   injection (filter level, independent of the policy), and with `belief_inject='kernel'` the injected bias equals the
   training kernel form.

## Resolutions (Opus, 2026-10-12, commit 57359ff)
| id | resolution |
|---|---|
| S1 | FIXED: `belief_inject='kernel'` default — inference centre rho_hat = sum_k b(k) * k over integer key ranks, injected with the training kernel clamp(-(rank-rho_hat)^2/2sigma^2, -3, 0); `'logratio'` kept as ablation. Server test `test_v5_kernel_injection_matches_training_family`. |
| S2 | FIXED: `DEFAULT_BELIEF['ec_rule']` in {'history','state'}; K1_hist uses 'state' (EC rows aligned on the cropped recovery span itself) + mix (1,0,0,0); evaluate with eps=0. |
| S3 | FIXED: `belief_center_offset` (keys) added to rho*; training logs `belief_diag` (teacher-forced prior-free q0 argmax rank - r[c*]: histogram -5..5, mean, median) on every log step for ALL KSP variants (belief data now enabled for every variant so batches/RNG streams match; non-belief models ignore it). W2 gate in runbook. |
| S4 | FIXED: sigma 1.5 -> 0.75 linearly over progress [0.1, 0.4] (`belief_sigma_start`, `belief_sigma_ramp`); inference uses 0.75. |
| S5 | FIXED: on log steps the policy recomputes the action loss with a flat belief (same encoder RNG replayed, same noise/timesteps) -> `loss_act_flat_belief` in the JSONL; validation loss stays belief-free (documented). |
| S6 | ADDED: `test_v5_decode_loop_equals_native_decoder`, `test_v5_belief_never_reopens_masked_columns`. |
| S7 | Runbook: arclengthK / changepointK use A1's measured retention (same rule as v4 S6). |
| extra | `belief_w` clamped to <= 2 in the forward; use_belief training without `ksp_belief` raises (catches spawned-worker config loss); belief rule histogram logged (`belief_rules`). |
