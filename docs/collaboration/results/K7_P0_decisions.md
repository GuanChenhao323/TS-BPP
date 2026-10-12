# K7 P0 — decisions on the STOP items (Opus, 2026-10-12)

Answers to `K7_P0_tests.md` §4. Code changes are on `cvpr27-dev` (see the commit after `2b079cb`); the executor
re-checks them in runbook Phase 0b and then continues with Phase 1.

## 1. `test_cumulative_link_properties` — test wrong AND a real weakness in the prior → both fixed
- **Semantics.** p(z > i) = "key i already passed". softplus(d_j) is the evidence that key j is **not yet** passed:
  d_j ≫ 0 stops the survival at j (j is the current key), d_j ≪ 0 lets it pass. The old test used the opposite sign.
- **Real weakness found by the executor's second calculation.** With the spec formula p(z = 0) = 1 − σ(c − softplus(d_0))
  ≥ 1 − σ(c) = 12 % at c = 2, whatever the evidence. c is one scalar and Adam moves it by ≈ lr per step
  (≈ 1e-4 × 19k steps ≈ 2 over a whole Combination run), so the prior could never become confident past key 0 —
  it would keep ≥ 2–12 % on key 0 and drag the test-time filter back. This would have shown up as low prior–posterior
  agreement and spurious back-jumps.
- **Fix.** p(z > i) = σ(γ_p (c − Σ_{j≤i} z_j softplus(d_j))) with a fixed gain γ_p = 4 (`ksp7.prior_gain`); the floor
  becomes 1 − σ(8) = 3e-4. Monotonicity, dropped-key masking and the DONE state are unchanged.
- **Tests** (`test_ksp7_server.py::test_cumulative_link_properties`): keys 0–3 passed → argmax 4 with mass on
  keys < 4 below 0.05; the gain-free floor (> 0.1) is asserted as the documented failure; transient-key case (keys 0,1
  passed, key 2 not) → argmax 2; a dropped key gets 0 mass. Checked numerically: masses 0.0043 / 0.119 / argmax 2 / 0.

## 2. Train/eval prompt alignment — option 2, for KSP7 by default and for BPP R1 under both domains
- Training runs in the R1 domain (`r1_post_action`): `tsbpp.causal_replay` only admits
  obs_source_index = arange(L−1), act_source_index = obs + 1, i.e. logical step t = stored obs t + stored action t+1.
  That is exactly the executor's measurement (T_train = T_eval − 1, train action[t] = eval action[t+1]).
- **KSP7 must see the same prompt at test time as in training** (event/post frames and the changepoint feature are
  computed from the prompt actions, so a one-step shift changes the plan). `ksp.eval.libero_rollout.PromptSource` now
  takes `time_protocol`; `r1_post_action` drops the first stored action and the last stored observation.
  `tools/ksp/eval_run.py --prompt-time-protocol` defaults to `r1_post_action` for `--policy-kind ksp7` and to
  `r0_native` otherwise (old runs reproduce). Identity verification under R1 checks the one-step action shift.
- **BPP R1 fairness.** BPP R1 was also trained in R1 but evaluated with native prompts (76.0 / 60.6). Phase 2
  evaluates BPP R1 under **both** domains and uses the **higher** success as the baseline (conservative: we never
  compare against a baseline handicapped by our choice).

## 3. Duplicate event frames — fixed (bookkeeping + rule)
- A gripper change near the end of chunk i is shifted +4 into chunk i+1; the arm pauses while the fingers move, so
  chunk i+1's dwell detector picked the same moment → two keys for one physical event (one image loaded twice).
- Rule: a dwell is never selected inside an earlier gripper event's span [change, event + 4] or the pause contiguous
  with it. Bookkeeping: an event step equal to an existing frame (e.g. a shifted event landing exactly on the next
  chunk's first frame) reuses that frame, so `frame_steps` is unique (`event_index` may now be < n; only
  `post_index` is consumed by the encoder). Training and evaluation share `plan_prompt`, so they stay identical.
- Tests: `ksp7/tests/test_prompt_plan.py` (+3: no re-selection, a later separate pause is still found, reuse of a
  coinciding first frame; bookkeeping asserts unique frames). The P0 data check (a) now expects F = n + new event
  frames (+1).

## Other notes
- Regression failures in legacy TS-BPP modules: agreed, not KSP7; leave them.
- BPP issue #3: no overlap with our selection; Phase 2 still reports Combination with and without the
  "black bowl in the top drawer … on the plate" task.
- `/data` ~85 GB free: keep only the final EMA checkpoint per run (plus `latest.ckpt` while a run is live for resume).
- The repo moved: use `https://github.com/chengu-123/TS-BPP.git`.
