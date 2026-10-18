# KSP v7.4 — spec delta over v7.3.1 (Opus implementation of `v7_4_decision_fable.md`, 2026-10-13)

Why: Phase 1c — at the same real-schedule step BPP reads the prompt's goal (+52 % same-scene/other-goal, late, low t)
while v7.3 S2 reads +0.7 % and S1 +0.03 %. Diagnosis (Fable): KSP7 has no position channel on the current side (BPP
compares absolute prompt poses with absolute current poses; we removed absolute pose everywhere), the ×100 velocity token
is a goal-free shortcut, and the CF / necessity negatives came from a ~160-step-stale bank (staleness detector, fake
unlock). Rule: deepen, never fall back.

1. **Proprioceptive gap γ_i** (22-d; post and first configuration of key i vs the CURRENT EE pose, in the action frame:
   `gap_frame='base'` LIBERO, `'ee'` UMI; `geometry.pose_gap`): gp_i tokens in the composer key groups (+1 token per
   group, DONE group too), γ in the prior/posterior/m_head input g̃ (294-d), scaffold keys s_i + E + gp_i, ego token
   Lin(8 + 22)([Σ w̃ θ; Σ w̃ γ]); S1: γ in x_i, a per-sample gp column, Σ w̃ γ added to the progress token. Nothing absolute
   is tokenised. Flags `prop_gap`, `prop_gap_tokens`, `gap_dropout`.
2. **Velocity dropout** (`vel_dropout`, V3) on the current rel-pos/rot tokens.
3. **Raw-prompt bank**: uint8 images on the GPU, pre-filled with one prompt per task at the first step (from the live
   `KSP7CrossEpisodeBatchedByTaskDataset`), refreshed with each batch's prompt; the swap prompt is compiled FRESH every CF
   step under no_grad with the current weights (no M_c statistics).
4. **S_hard**: EMA (α = cf_every / (200 · hard_frac)) of the ratio of sums over late ∧ low-t samples of hard swaps; unlock
   at 0.10 (floor 0.1T, deadline 0.4T). The all_reduce runs on every CF step (non-hard ranks add zeros) — DDP safe.
5. **Static map from the prompt's own first → post pairs** of chunks that moved > 3 cm (`static_from_prompt`); the
   current→key update is off when it is on.
6. **τ in eval follows `enc.progress`** (deployment sets 1.0 via `KSP7Policy.prompt`); `KSP7Policy.probe_progress` sets
   the schedule position for checkpoint probes.
Variants: `S2` (= V2 candidate), `S1` (= V6), `S2_fresh`, `S2_veldrop`, `S2_gapdrop`, `S1_fresh`, `S1_abspose` (control
only), `S2_noaux`, `S2_gapmin`, `B22_propgap_only`. Matrix, criteria, decision table: Fable §3; runbook Phase 1d.
