# E0 — BPP diagnostics with author checkpoints (no training)

> Superseded for execution by `SSH_RUNBOOK_KSP_v4.md` Phase 1 (tools now exist in `implementation/ksp/eval`). Kept as the original specification.

> 给用户：把下面 "PROMPT FOR THE CODE-MODE AGENT" 整段复制给 Code 模式（需要能访问 GPU 服务器）。
> 预计机时：6 张卡约 2–3 天。最优先的是 E0.2 和 E0.3，它们决定方法走向。

---

## PROMPT FOR THE CODE-MODE AGENT

You are an experiment executor for the TS-BPP / KSP project. Repository: https://github.com/chengu-123/ts-bpp,
branch `cvpr27-dev` (never commit to `main`). Read `docs/collaboration/ROLES.md`, `docs/collaboration/CORE.md` and
`docs/collaboration/design/v2_fable_key_state_prompting.md` first. Your job is to run diagnostics on the ORIGINAL BPP
author checkpoints and return raw evidence. Do NOT train anything, do NOT change the method, and do NOT tune
thresholds to make numbers look better. Report negative results as they are.

### Environment (verify each path before use; earlier sessions recorded these)
- GPU server (the user will connect you). GPUs 0–5 are allowed; check that they are idle first (`nvidia-smi`) and never
  kill other users' processes.
- Original BPP code: `/home/guanchenhao/BPP` (upstream real-stanford/behavior_prompting, recorded HEAD ec29e62; the
  workspace has lifecycle hooks added, but no model edits).
- Canonical LIBERO-Gen data: `/data/guanchenhao/ts_bpp/data/canonical/` (libero_gen_goal_chain_hdf5, spatial combination).
- Author checkpoints and receipts: see `audit/official_chain_checkpoint_20261001.json`,
  `audit/official_combination_checkpoint_20261001.json`, and launch files
  `audit/author_chain_reference_v1_20261001.launch.json`, `audit/author_combination_reference_seed2_v1_20261001.launch.json`.
  Reference results: Chain 434/500 (86.8%), Combination 392/500 (78.4%).
- Reusable evaluator: `tools/evaluate_author_bpp.py` (pinned checkpoint, held-out manifests, strict loading, author config
  restoration of `use_pool_modality_pos_embed=False`). Build E0 tools as NEW files under `tools/e0/`; keep the
  existing evaluator untouched.
- Credentials must never be written into the repository or logs.

### Common protocol
- Held-out tasks only: Chain test split `libero_goal_chain_selected_view` (10 tasks); Combination test split
  `libero_spatial_selected_combinations_view` (10 tasks). Same seeds as the R0 reference (global seed 2, env seed 7,
  prompt sampler seed 0) unless stated otherwise.
- "Clean" = 50 init states × 10 tasks per suite. Perturbation conditions = 20 init states × 10 tasks per suite (200
  trials; SE ≈ 3 pt), using the SAME init states and SAME prompt episodes across conditions (paired design).
- For every trial, log per control step: EEF pose, gripper qpos, all object poses, BDDL predicate truth values, the
  action executed, and the prompt-cross-attention weights (last decoder layer, mean over heads and the 10 query
  tokens, sink columns separated). Keep raw logs compressed (npz/HDF5) under `/data/guanchenhao/ts_bpp/runs/e0_*`.
- First measure and report the wall time of one clean 500-trial evaluation per suite.

### E0.2 Prompt perturbation sensitivity (HIGHEST PRIORITY)
Prompts must be transformed at FULL 20 Hz rate before BPP's chunking (find where the runner loads the prompt
demonstration and calls the chunker / `policy.prompt(...)`; insert a transform hook there). Conditions:
1. clean (another natural demo of the task, i.e. the default prompt sampling);
2. global time-warp ×0.5 (slower: repeat frames; split position deltas evenly, slerp rotation deltas; gripper = last value);
3. global time-warp ×2.0 (faster: subsample frames; sum position deltas, compose rotation deltas; gripper = last value);
4. piecewise random speeds: 3 segments, factors ~ LogUniform(0.5, 2.5), fixed seed per trial;
5. pauses: insert 2 pauses of 1.5 s (repeat the frame, zero position/rotation deltas, hold gripper) at random transit times;
6. delete transit chunks vs 7. delete event chunks (same number of chunks deleted, e.g. 30% of chunks). Event chunks = chunks
   within ±1 chunk of a gripper open/close change or a BDDL predicate change in the PROMPT demonstration (oracle, used only
   for this diagnostic). Implement deletion by removing chunks from the chunk sequence (positions re-indexed as BPP would
   see a shorter prompt) — document exactly how.
All actions handled in RAW (un-normalized) action space before the policy normalizer. Write unit tests for the warp
functions (round-trip ×2 then ×0.5 approximately recovers positions; final EEF displacement preserved).
Report success per condition and suite, paired differences vs clean with bootstrap 95% CI.
PASS signal for the method: any temporal or path perturbation (2–5) drops success by ≥10 pt.

### E0.3 Baseline recovery (HIGH PRIORITY)
Perturbations injected through the simulator state at a well-defined trigger (record the trigger step):
- P1 grasp slip: 0.3 s after the gripper first closes on the target object, force the gripper open for 10 steps.
- P2 target displacement: when the EEF is within 8 cm of the pick object, translate that object by 4 cm in a random
  horizontal direction (check it stays on the table and collision-free).
- P3 drop during transport: after the object is lifted 5 cm, teleport it to a random free table location and open the gripper.
- P4 (Chain only) effect reversal: after the first-step predicate becomes true for drawer tasks, set the drawer joint back
  to closed; for plate push, move the plate back to its initial pose.
Report recovery success rate RSR = P(final success | perturbation applied), time to recovery, and, using the attention
logs, whether the attention argmax after the perturbation moves back to the chunk(s) of the relevant earlier event.
Signal: RSR ≤ 60% => room for goal 2.

### E0.1 Failure taxonomy (clean condition)
Classify each failed clean trial automatically from the logs: wrong object grasped; correct object, wrong place;
grasp failure (closed without object / slip); place inaccuracy (released near but not satisfying the predicate); step
transition failure (Chain: only first step done, or second step attempted first); stall/timeout without contact;
knocked objects. Provide counts per suite and 3 example videos per category if available.
Purpose: decide whether failures are mostly low-level control (H0) or prompt reading/localization (H1–H3).

### E0.4 Attention statistics
From clean + time-warp runs: fraction of attention mass on transit vs event chunks (oracle labels), in successful vs failed
trials; correlation of the attention argmax with chunk index vs with task progress (number of satisfied predicates); how
attention argmax shifts under time-warp (index-following vs content-following).

### E0.5 Wrong-task prompt
Give each held-out task a prompt from a DIFFERENT held-out task of the same suite (20 inits × 10 tasks). Report success on
the intended task, success on the prompt's task, and mean L2 difference of the first predicted action chunk vs the
correct-prompt run. This is the baseline for the "prompt-sensitivity" health metric.

### E0.6 Engineering probes for the KSP implementation
1. Unit test, with the server's torch version and bf16 autocast: a FLOAT `memory_key_padding_mask` added to BPP's
   `TransformerDecoderWithAttn` (`need_weights=True`) — attention weight ≈ 0 for log(1e-6) entries, weights still sum to 1,
   non-zero gradient w.r.t. the gate values z for 0 < z < 1. Report torch version and any warnings.
2. Detour demo generation probe with `behavior_prompting/train_network/scripts/libero/generate_demonstrations.py` on 2 Chain
   and 2 Combination training tasks: multi-waypoint `intermediate_pose_overrides` with lateral offsets up to 0.25 m, lift up
   to 0.30 m, segment `max_pos_speed` in 0.2–1.2 m/s. Report seconds per successful demo, success rate, and whether the
   output (image resolution, camera keys, HDF5 layout) can be converted into exactly the canonical format used by our
   training data (generator default resolution is 128).
3. Memory/time of training forward+backward with prompts chunked at 2 Hz (10 actions per chunk) vs 1 Hz, batch 100, bf16.

### Deliverables
- Code: `tools/e0/` (+ tests), committed on `cvpr27-dev` with clear messages.
- Results: `docs/collaboration/results/E0_bpp_diagnostics.md` with tables (per suite, per condition), CIs, wall times, the
  failure taxonomy, attention statistics, probe results, and exact commands; raw JSON summaries under
  `docs/collaboration/results/E0/` (small files only; large logs stay on the server with paths and sha256 recorded).
- A short "signals" section: E0.2 pass/fail, E0.3 RSR, dominant failure category, attention index-vs-content verdict.
Priority if time is short: E0.2 → E0.3 → E0.1 → E0.6.1 → E0.4 → E0.5 → E0.6.2–3.
