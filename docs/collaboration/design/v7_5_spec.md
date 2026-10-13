# KSP v7.5 — spec delta over v7.4 (Opus implementation of `v7_5_decision_fable.md` incl. §6 round 2, 2026-10-13)

Why (Phase 1d, `results/K7_P1d_v74_matrix.md`): the proprioceptive gap is the right channel (H-B closed: V2 +66 %,
V2b +75 % under P-a′), but the read lived entirely in the training-only scaffold (deployment protocol +2.0 %); the
necessity head collapsed the agentview correspondence to uniform by ≈0.03T (V9 without it is healthy); the ×100 velocity
token lets the model fit without the goal (no pressure on the windowed path). Rule: deepen, never fall back.

1. **Scaffold off** (`scaffold=False`). Arms: C-B scaffold keys without gp (`scaffold_gp=False`); C-I′ scaffold with gp
   and p_drop 0 → 1 over [0.03T, 0.12T] (transfer test).
2. **Explicit velocity removed** (`vel_dropout=1.0`: pos/rot rows are learned null tokens in training AND at deployment).
   Motion is available as **gap history**: new query token `ego_prev` = Lin(22 → d)(Σ w̃ γ(t−1)) (S2: 21st composer query
   row; S1: extra cond token), next to ego = Lin(8 + 22)([Σ w̃ θ; Σ w̃ γ(t)]) — the composer must form the difference
   across tokens, as BPP does with two absolute-pose tokens. Arms: C-vel (×100 velocity on), C-veldrop (dropout 0.5).
3. **Necessity head = detached meter** (`necessity_weight=0`, `necessity_meter=True`: BCE on detached features trains the
   head only; `nec_acc_*` logged). Arm C-nec: weight 0.1 with the visual gap tokens detached in a separate layer-1 pass
   (`nec_detach_gap=True`).
4. **CF hinge on the compression clock** (`cf_clock='compression'`): β_cf = 0 until the S_hard unlock, then the v7.3.1
   ramp on pc. The fresh swap pass every 2nd step stays (S_hard meter).
5. **Arm H′** (`goal_unbiased=True`): the DONE / last-key group has bias 0 for every query row. B23 = H′ + window off.
6. Probe **P-a″** (executor tool): scaffold null, τ at the checkpoint's progress; PRIMARY with the q-window, prior-window
   Δ and the leak meter L_p/L_q − 1 reported (enforced at ≥ 0.4T in C0-full).
Variants: `S2` = C0, `S1` = C-S1, `C_B`, `C_I`, `C_H`, `C_vel`, `C_veldrop`, `C_nec`, `B23_goal_only`. Matrix, criteria and
decision table: Fable §4 + §6; runbook Phase 1e.
