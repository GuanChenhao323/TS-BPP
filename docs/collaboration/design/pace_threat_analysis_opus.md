# PACE (arXiv 2610.07917, 2026-10-06) vs KSP v4 — Opus threat analysis (2026-10-11)

Source: Chen, Shi, Chen, Zhou, Xiong (Zhejiang Univ.), "PACE: Stage-Consistent Long-Horizon Robot Manipulation via
Progress-Aligned Context for Execution". PDF provided by the user (8 pages, read in full).

## 1. What PACE does (facts from the paper)
- Problem: "stage confusion" = cross-stage observation aliasing + demonstration–execution temporal-scale mismatch.
- Prompt encoder: exactly BPP's 1 Hz chunks (K=20 steps), AttnPool over [CLIP CLS per camera, proprio, action MLP]
  + learned absolute temporal PE (Eq. 3). Fixed resolution.
- Dual-edge attention supervision (training only): hand-designed boundary detector on action patterns (local action
  spectrum, motion direction, mean, EEF speed, pauses, jerk, gripper), peak filtering, DP monotonic alignment of anchor
  sequences between execution demo and prompt demo; Gaussian (sigma 0.75 chunk) target on left/right stage boundary
  chunks; CE on decoder attention averaged and per query (Eq. 4). Plus an entropy "effective-support" regularizer.
  lambda_edge(u) ramps up during training.
- Stateful decoder: episode-local fast-weight MLP (TTT-style, d_m=64, h_m=128, 16,576 scalars) written after every
  executed segment of S=12 steps from (actions, start/end multi-camera features); readout added (gated residual) to
  observation queries BEFORE prompt cross-attention (Eq. 6). Truncated BPTT over <=16 writes.
- Action head: unified conditional 1D U-Net diffusion (BPP's head).
- Results (their protocol): LIBERO-Gen Goal Chain BPP 88.9 -> 94.0; Spatial Combination 79.1 -> 83.3; pi0.5 79.2 / 79.9.
  Block Routing (own sim, 12 tasks, 10 demos/task): 2-step 33.3 -> 73.3, 4-step 3.3 -> 37.8. Real Block Routing:
  2-step 40 -> 90, 4-step 3.44 -> 43.3. Ablation (2-step Block Routing, 30 rollouts): supervision-only variants do NOT
  help (3.3%, 10.0% vs BPP 16.7%); FWM is what helps (73.3%). Wrong-stage failures 14/30 -> 1/30.
- Their stated limitations: (i) boundary supervision relies on action-change cues and assumes monotone correspondence
  ("restrictive for optional, repeated, or reordered subgoals"); (ii) "fixed-duration prompt chunks can blur transitions
  shorter than the chosen temporal resolution"; (iii) fast-weight adaptation adds state management; future work: "learn
  boundary discovery end to end", "evaluate adaptive temporal resolutions".
- Small evaluation: 10 rollouts per task; no tempo-perturbation test, no prompt-surgery, no token-efficiency study, no
  infeasible/cross-embodiment prompts, no failure-injection recovery test (real robot mentions "action errors, stochastic
  interaction outcomes" but no state-regression protocol).

## 2. Overlap with KSP v4
| axis | PACE | KSP v4 | verdict |
|---|---|---|---|
| benchmark + baseline | LIBERO-Gen Chain/Comb + BPP | same | direct head-to-head; reviewers WILL compare numbers |
| "localization in the prompt" | central claim (progress-aligned context) | goal 2, K-way lookup readout (analysis only) | PACE owns the "progress alignment / stage confusion" narrative |
| tempo mismatch | handled by soft boundary windows + history | structural (ordinal key time) + B1 warp | KSP stronger in principle, PACE never tests it |
| what in the prompt matters | not addressed (all chunks, fixed 1 Hz) | central (learned gate, per-key price, detail) | KSP unique; PACE lists it as future work |
| boundary discovery | heuristic action-change detector + DTW (supervision) | learned from action loss only | KSP = their stated future work |
| memory / history | fast-weight memory (main gain source) | none (memoryless, 2 frames) | KSP cannot fix aliasing (Block Routing-type) |
| recovery after state regression | not evaluated | goal 2 (EC data, P1–P4) | open; history-based progress is EXPECTED to hurt here |

## 3. Opus position (for AC and Fable to attack)
1. KSP v4's first goal (what to keep / rate allocation) is NOT pre-empted; PACE's own limitations section asks for it
   (adaptive temporal resolution, end-to-end boundary discovery). This should become explicit positioning.
2. KSP v4's second goal is weakened: PACE already shows a large progress-localization gain on our benchmark. A memoryless
   K-way lookup is BPP-like on aliased states, so on Chain we may land below PACE's reported 94.0 (relative +5.1 over
   their BPP). Our current pass bar (+3 Chain) would look weak next to PACE.
3. Deeper observation (possible insight): aliasing and regression pull in OPPOSITE directions.
   - Aliasing (same state, different stage) needs history: state-only localization (BPP) fails.
   - Regression (failure undoes progress) needs state: history-only progress (PACE's FWM trusts realized history and
     pushes attention forward) should fail or be slow to re-localize.
   - Progress is a function of which keys are achieved AND still hold, not of elapsed demonstration time. Once the prompt
     is compiled to K ordinal keys, progress is a K-valued variable; a "key pointer" in key space could be advanced by
     history and corrected by state. That would unify PACE's problem and our goal 2 in one mechanism that only exists
     because of the compilation. Candidate: one pointer query token = ordinal-PE(E_q[rank]) from the previous decision
     step, trained with pointer corruption/dropout so state overrides it when they conflict (EC data supplies conflicts).
   - Engineering risk: BPP trains on single timesteps; a pointer needs the previous step's readout (extra no-grad pass
     on an earlier frame of the same query episode, roughly +30% compute) and a train/test recursion mismatch. Copycat risk
     (GMP / Big Picture Policies). Five weeks left, nothing has run yet.
4. Cheap, certain additions regardless of the final decision:
   - New heuristic control "changepointK": PACE-style action-change boundaries (speed / direction / jerk / gripper
     change scores) top-K at A1's retention. If learned keys beat it, PACE's supervision signal is shown to be a weaker
     notion of "key".
   - Cite PACE numbers as reported with the protocol caveat (their BPP 88.9/79.1 vs our R0 86.8/78.4); compare relative
     gains over BPP.
   - New evaluation: failure-injection re-localization where a history-trusting model should fail (P1 slip, P3 drop,
     P4 effect reversal) — this is where KSP can beat a PACE-like mechanism; we cannot run PACE itself unless code is
     released, but a "history pointer without state correction" ablation is the in-house analogue.

Questions for the review: keep KSP memoryless and position as complementary, or add the key pointer? Cut detail
tokens / symmetric reader to reduce the module count? What must the headline claim be so that PACE does not dominate it?
