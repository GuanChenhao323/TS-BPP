# v8 (EKP) — implementation spec (Opus, 2026-10-14; design: `v8_insight_fable.md` §0–§H)

Implemented inside the KSP7 code base (one encoder, flag `v8=True`; plan mode `effect`), Tier 1:
* **A — effect-key compiler** `ksp7/effects.py` (numpy): contact pairs from the gripper command; persistence rule
  (closed ≥ 10 steps; no re-grasp within 4 cm of the close; §I: the "EE moved" rule is dropped, and a re-grasp within
  4 cm of the previous RELEASE merges the two pairs into one effect, holding = closed within either pair); keys = GRASP (close),
  RELEASE (open), FINAL (end, unless the last release is within 40 steps of it); pre/post frames = event ∓ 10 steps;
  `to_prompt_plan` maps keys onto the KSP7 prompt layout (frames = n pre, then n post; key actions = 20 steps from pre).
  Training prompts (`ksp7/data.py`, plan mode `effect`), eval prompts (`ksp7/eval_prompt.py`, `eval_run.py` passes
  full-rate ee pose) and query labels (`batch['ksp7_query']['eff_y' | 'eff_kinds' | 'eff_m']`, from each query demo's own
  effect timeline: GRASP = holding [c_k ≤ t < o_k] (revocable), RELEASE / FINAL = [t ≥ e_k]; `ksp8_partner` links a
  grasp to its release).
* **B — Relational Gap Reader**: unchanged v7.6 (L_eq on, H′ on); new: pre-frame coarse features `comp['coarse_pre']`.
* **C — effect function + progress** (`encoder._effect_logits`, `_v8_supersede`, `_v8_window_progress`, `_v8_window`): footprint
  F_k = softmax over cells of (1 − cos(pre, post)) / 0.1; r_post / r_pre = footprint-pooled best similarity of key cells
  to the current frame (per camera); g_k = σ(MLP([r_post, r_pre, r_post − r_pre, conf] × cams, gripper gap (masked
  p 0.3 in training))) — NO γ input (review: γ makes g solvable without vision on a fixed layout); a release
  supersedes its own grasp (g~_grasp = max(g_grasp, g_release)); j = Σ_k Π_{i≤k} g~_i; window over keys + DONE peaked at slot j (τ 0.5), next window at j + 1.
  Training window: label progress with p 0.5 (teacher), else the detached prediction. No prior / posterior / filter.
  Eval ablation `--v8-history`: running max of j (history-trusting, PACE-like).
* **D — head**: KSP7 biased composer + U-Net unchanged.
* **Loss**: L_diff + 0.5 · BCE(g, y) (rows whose query demo has the prompt's key kinds) + L_eq.
* Variants: `S8` (main), `S8_noprog` (window flat, no L_g). Ablation "keys = all chunks" = `S2_nc`. v8 runs require
  `--no-warp` (no tempo/pause augmentation: the claim is invariance without training on redundancy).
* Logs: `l_g`, `g_acc`, `j_mae`, `eff_valid` (fraction of labelled rows), `n_keys`. Eval traces: `effect` (B, n),
  `progress` (B,).
* Tier 2 (later, only if E1/E3 need it): candidates ∪ pauses/turns filtered by g; non-gripper effects (stove, plate).

## §J revision (after E1)
Compiler: weak no-motion rule (reject a non-final contact with < 1 cm travel and < 10° rotation: 'touch'); merge radius
10 cm (`merge_radius_m`); a terminal unreleased grasp always gets FINAL. `EffectPlan.inbound` (n, 4) = net EE
displacement (m) and rotation (rad) from the previous key's event (tempo/pause/detour invariant) → metadata
`ksp8_inbound` → optional `v8_inbound` arm (zero-initialised Linear added to the key's p token), variant `S8_path`.
G-E1's loss clause waived for v8 (memory of 2–4 keys vs all chunks).
