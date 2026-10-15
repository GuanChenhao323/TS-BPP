# KSP9 implementation brief (for Opus 5.5, engineering lead) — 2026-10-15

Method spec (authoritative): `docs/collaboration/design/v9_spec.md`. Roles: `docs/collaboration/ROLES.md`.
Branch: `cvpr27-dev` only. Commits prefixed `ksp9:`. Do not modify `implementation/ksp7/` (frozen reference) or
`implementation/bpp_controls/` beyond what the eval runner needs. Do not run training locally; the user runs
experiments on the server from the runbook you write.

## 1. Deliverables
1. New package `implementation/ksp9/` implementing v9 (Task-Coordinate Behavior Prompting) on top of the upstream BPP
   policy (`behavior_prompting.train_network.policy.diffusion_unet_policy.DiffusionUnetPolicy`), mirroring how
   `ksp7/policy.py` subclasses it. Modules:
   - `data.py` — dataset over `canonical_256` (agentview/eye_in_hand 256 + `*_robot_mask`), low-data selection,
     task-grouped pairing (two demos of the same task per sample: prompt D and partner D′), prompt tempo augmentation
     (pause / speed / retry / mixed; reuse `implementation/ksp/eval/prompt_transforms.py` and `ksp.data.timewarp`),
     synchronized ColorJitter for raw and world images, mask dilation (7 px @256) + mean-color fill. Flag
     `prompt_proprio: none|absolute` (default none: prompt chunks carry images + delta actions only).
   - `world.py` — world vector w̄: shared agentview ViT on masked image → patch tokens → `Linear(LN(mean))` ⊕ `Conv(14×14→d_w/2)`
     → d_w = 256; patch-change magnitude map for `reg_k`.
   - `events.py` — boundary gates (hard-concrete; reuse `ksp.model.key_state_encoder.hard_concrete/expected_l0`),
     forced first/last boundary (K ≥ 2), soft count c_i, membership m_k(i), soft pre/post/reg descriptors, projection ρ_{ik},
     L_rec, L_gate; inference path with hard gates.
   - `match.py` — cross-demo Hungarian matching (scipy `linear_sum_assignment` on detached costs with dummy rows/cols,
     μ = 1.0), L_inv with soft-gate weighting, ordering (inversion) penalty.
   - `locate.py` — effect comparator f(w̄_t, e_k) → s_k, π_t, k*, ρ_t, EMA(3) at inference, distance d(τ_i, τ_t),
     learnable β (softplus, init 0), L_loc targets from the matched partner demo and from self-localization.
   - `pe.py` — PE(τ) = sinusoidal(k/K) + Fourier(ρ, 8 freqs) → Linear(768); config `prompt_pe: absolute|task`.
   - `policy.py` — `KSP9Policy`: BPP chunk embedding (unchanged attention-pool) + PE(τ) + logit bias in the 6-layer
     cross-attention decoder (keep the 4 attention-sink tokens; bias applies to chunk tokens only). Keep the diffusion
     head untouched. Config flags `bias: on|off`, `world_mask: on|off`.
   - `workspace.py` — training loop with the curriculum: Stage 0 (warm-up: L_rec+L_inv+L_gate+L_loc, ViT frozen, β=0,
     no diffusion forward) and Stage 1 (joint; w_diff 0.1→1.0 over first 20% steps; β frozen at 0 for first 10% then
     free). All other BPP training settings unchanged (lr 5e-5×nGPU, batch 100/process grouped by task, EMA, bf16,
     cosine 5% warmup, Chain 7 ep / Combination 13 ep, checkpoint by `unseen_test_mean_score`).
   - `diagnostics.py` — offline metrics: K histogram per suite, boundary recall/precision vs teacher events
     (teacher from `ksp7/world.py` WorldTrack/world_labels — metrics only, never a loss), boundary Jaccard under
     augmentation (map warped indices back), comparator k* accuracy and overshoot rate (train vs held-out tasks),
     attention mass on inserted chunks, β value, step time vs BPP. Write JSON + a markdown summary.
   - eval: extend the LIBERO runner used for KSP7/BPP evals so the env returns per-step robot masks (the SSH data256 task
     adds the env_wrapper switch; integrate it), renders at the dataset resolution, and logs τ_t / s_k / attention per step
     for the three insight figures. Keep the BPP protocol (10 held-out tasks × 50 init states), plus the E0 tempo
     conditions, P1–P4 perturbations, and a new object-relocation condition (objects shifted ±5 cm outside their BDDL region).
2. Config files under `implementation/ksp9/configs/`: `ksp9_chain.yaml`, `ksp9_combination.yaml`, `ksp9_stage0.yaml`,
   `bpp_r1_regression.yaml` (absolute PE + absolute proprio + bias off + mask off: must reproduce BPP R1 numerics).
3. Tests `implementation/ksp9/tests/` (CPU, tiny ViT like `ksp7/tests/test_ksp7_server.py`): gate forcing and K ≥ 2;
   membership sums to 1; ρ ∈ [0,1], ρ monotone along a synthetic straight path and reverting on a synthetic retry;
   L_rec increases when two synthetic events are forced into one segment; Hungarian with unmatched penalties and
   ordering; comparator targets; bias reduces to BPP when β=0; curriculum schedule values; eval mask plumbing.
4. Runbook `docs/collaboration/experiments/SSH_RUNBOOK_KSP9.md` (English, verbatim prompt for the SSH executor, same
   format as `SSH_RUNBOOK_KSP7.md`): Phase 0 tests + data checks on `canonical_256`; Phase 1 Stage 0 warm-up (Chain,
   Combination) → gate G-a numbers; Phase 2 Stage 1 Chain 2-ep smoke → G-b; Phase 3 main runs + eval matrix → G-c;
   baselines BPP R1 and BPP R1 + tempo augmentation (M0_tempo). Pass/kill criteria copied from spec §8.
5. Update `docs/collaboration/CORE.md` §4–§7 pointers if file names differ from what Fable wrote; append a worklog
   entry under `docs/collaboration/worklog/`.

## 2. Non-negotiables
- No simulator object state, no time index, no proprioception, no execution history as input to gates, descriptors,
  ρ, or the comparator. The only inputs are masked-agentview world vectors (and chunk adjacency for gates).
- All prompt chunks are kept; events only change PE and attention bias.
- `bpp_r1_regression.yaml` must be numerically equivalent to BPP R1 (same loss on a fixed batch within bf16 tolerance).
- Step time target ≤ 1.25× BPP; log it.
- If a spec detail is ambiguous or infeasible, implement the simplest faithful version, mark it `# FABLE-REVIEW` in code,
  and list it in the worklog — do not silently change the method.

## 3. Reuse map
`ksp.model.key_state_encoder.hard_concrete/expected_l0` (gates), `ksp.data.timewarp` (speed warps),
`ksp.eval.prompt_transforms` (pause/retry/mixed), `ksp7.world` (teacher events, metrics only),
`ksp7.data.KSP7CrossEpisodeBatchedByTaskDataset` (task-grouped batching pattern), `bpp_controls.libero_runner`
(eval loop), BPP upstream `AttentionPoolLatent` chunk embedding and `DiffusionUnetPolicy`.
