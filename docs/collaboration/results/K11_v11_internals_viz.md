# v11 internals, visualised (method figure panels a / b / d) — ours vs BPP on the same task / init

Executor, 2026-10-20 22:00 PDT, for the advisor. Tool: `tools/ksp11/viz_method.py`.
- No model rerun: everything is read from the per-call traces of `--log-attention` evals.
- Current frames are exact replays of the logged actions.

**Models:** ours = Screen D ours-aug (`ksp11_chain_aux_v11D`, 2 ep on the aug mix). BPP = BPP R1@256 2 ep (epoch-2 EMA of
`k9_bppr1_256_chain`).

**Evals:**
- Small, logged evals: 2 held-out tasks × 5 inits, clean and relocation 5 cm, seed 2 (`audit/k11_viz`).
- Success: BPP 100 / 60 %, ours 90 / 50 % (clean / reloc 5 cm).
- The eval is not deterministic run to run, so a pair shares the scene, not the noise.

**Panels:**
- **(a) Progress.**
  1. Prompt strip: frame 20·c of each prompt chunk c, with the chunk's world coordinate p, interpolated from the
     compiled candidates; the border marks a candidate.
  2. Ours: attention over the prompt chunks at each policy call (heat map; white = argmax), plus **the Stage-0 HSMM
     progress p_t = k + ρ** (cyan, mapped onto the chunk axis).
  3. BPP: its attention over the prompt chunks for the same task / init. BPP has no explicit progress variable.
  4. Green dashes = sub-task predicates first true (simulator).
- **(b) Key-state candidates:** the prompt frame of each candidate, its kind and its gate g.
- **(d) Correspondence:** the current frame at six calls. A circle = a candidate's predicted location m (normalised,
  upright world view), its colour = the kind, its size ∝ the confidence κ.
  - Only the soft-argmax locations are logged. The full dual-softmax heat maps need a model rerun (offered).

![](K11_v11_internals_viz/1_clean_cabinet_both_ok.png)
![](K11_v11_internals_viz/2_clean_stove_ours_fail.png)
![](K11_v11_internals_viz/3_reloc5_cabinet_ours_ok.png)
![](K11_v11_internals_viz/4_reloc5_stove_ours_fail.png)

## What the pictures show

1. **The HSMM progress tracks the task.**
   - In fig. 1, p_t goes 0 → 1 about 25 steps after sub-task 1 is done (step 77), then → ≈ 2 near the end.
   - In fig. 4 it stays at 1 once the stove is on, which is correct: the policy is in sub-task 2 but never grasps the
     bowl.
   - It can jitter early (0 → 0.41 → 0).
2. **Neither policy's prompt attention follows the progress.**
   - Ours sits on one chunk (chunk 4) for most of fig. 1. BPP attends chunks 4–5 with a short excursion to 13.
   - So "where am I in the prompt" lives in p_t but is not what the action head's prompt attention reads.
3. **The gates are flat.** Every candidate of every kind has g = 0.119 ≈ sigmoid(−2), the initial bias. The learned
   per-kind weighting of panel (b) did not develop: all candidates enter with the same weight.
4. **The correspondence localises objects.**
   - In clean and relocated scenes the circles sit on the bowl, plate and cream cheese, and some move with the gripper.
   - In fig. 4 most candidates find the relocated bowl, yet the arm hovers and never grasps it. That failure is in
     execution, not in localisation.
   - Screen D's paired renders showed the same pattern: final-placement offset, not a wrong object.
