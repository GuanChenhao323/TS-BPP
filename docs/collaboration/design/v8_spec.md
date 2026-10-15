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

## §K revision (after E0)
v8.1 anchoring, `ksp_data.plan.effect.anchor: arc` (default `step` = v8): PRE / POST = the last / first step whose EE
pose is ≥ `anchor_dist_m` (4 cm) or ≥ `anchor_rot_deg` (20°) from the event pose, bounded by the neighbouring keys'
events (FINAL: anchored at the last step, POST = last step; its label event stays T−1−offset); the key's 20 actions
are sampled by arc length (translation + 0.05 m/rad × rotation) between PRE and POST (`EffectPlan.chunk_index`), steps
without motion when there is none. Pauses add no arc length and tempo only re-times it, so key frames and key chunks
are invariant by construction (test `test_v81_arc_anchors_are_tempo_and_pause_invariant`). Variants `S8_arc`,
`S8_path_arc`; used only if S8's own tempo drop is > 5 pt (§K.4).
Evaluation: v8 traces logged per env (`ksp8_t`, `ksp8_progress`, `ksp8_effect`); re-localisation source
`ksp8_pending` (pending key round(j), n = done → the key's event chunk → oracle stage, via `call_stage_hits`).
`--prompt-pool natural_mess` (`ksp.eval.natural_mess`): held-out prompt demos with rejected / merged contacts or a
≥ 2 s dwell away from the edges; model-independent selection from the stored demo. Baseline `M0_tempo --r1-protocol`
(tools/ksp/train_ksp.py): BPP from scratch as R1 + online prompt tempo augmentation covering the E3 test family.

## §M v8.2 (Fable, 2026-10-15) — one learned effect function E
See `v8_insight_fable.md` §M for the full spec. Summary for implementation:
* Candidates = 1 Hz grid ∪ gripper crossings (pre/post = b ∓ 10; grid frames shared); frames = grid {10 + 20 i} ∪
  crossings ∓ 10 ∪ final; MAX_CAND 32. Key record keeps the 20-step action chunk b − 10 … b + 9.
* E = learned cell attention over per-cell [dis, s_post, s_pre, s_post − s_pre] + pos/cam embeddings (d 64), per
  camera; z = [v_av, v_wrist, conf_av, conf_wrist, gripper gap (mask 0.3)]; heads h_change (dis/pos/cam only) and g.
  Replaces `_effect_logits`' hand footprint; no γ in E.
* Labels from an offline object-pose sidecar (object poses, articulation qpos, EE pos, gripper cmd): change (ε 1 cm /
  10° / 5 %), kind GRASP (holding = closed ∧ object ≤ 4 cm from EE flips on) / PLACE / NONE, persist (final pose
  within 2 cm / 10° / 10 % of post), partner = next release of the held object. Teacher keys = GRASP with persisting
  partner PLACE, persisting PLACE (dedupe 20 steps), FINAL. `effects.py` rules → UMI fallback only.
* L_g rows: query (teacher key k of the prompt ↔ query's k-th teacher key by kinds sequence; targets holding /
  within ε_f of post / t ≥ T − 10), self (prompt grid + final frames × all candidates), change. j* with
  ỹ_GRASP = max(y_GRASP, y_partner).
* Teacher forcing p = 1 → 0.5 over [0.2T, 0.5T]; compiled keys aligned to teacher keys (same kind, |Δb| ≤ 20);
  unmatched compiled keys carry no L_g; no gradient through selection.
* Compile: Changed = h ≥ 0.5; PLACE keys: g(final) ≥ 0.5; GRASP keys: g ≥ 0.5 on all grid frames until the next
  opening r and r is a PLACE key; merge PLACE keys ≤ 20 steps apart with footprint overlap ≥ 0.5 (earliest);
  terminal grasp kept iff g(final) ≥ 0.5 then FINAL; FINAL at T − 11 unless last PLACE key within 40 steps; MAX_KEYS 8.
* L = L_diff + 0.5 (L_query + L_self + L_change)/3 + 0.1 L_eq.
* Gates (S82 Chain 2 ep): g/self/change acc ≥ 0.95; key P/R ≥ 0.9 vs sidecar teacher keys on val demos and the 10 test
  tasks' prompt demos; compile Jaccard ≥ 0.95 under pause/speed/retry/mixed; l_diff ≤ 1.08× BPP@2ep. Variants S82,
  S82_rule (= S8), S82_nopersist, S2_nc; S82_arc only if the chunk's E3 tempo drop > 5 pt.

### §M implementation notes (coordinator, 2026-10-15; code in the v8.2 commit)
Code map:
- `ksp7/world.py` (numpy): candidates, frame layout, chunks, world labels / teacher keys, query / self targets,
  compile rule, alignment, sidecar reader.
- `ksp7/modules.py` `EffectDetector` / `effect_cells` (E).
- `ksp7/encoder.py` `_compile_v82` (+ v8.2 branch of `_effect_logits`).
- `ksp7/data.py` plan mode `world` (`world_prompt`, query targets).
- `ksp7/policy.py` `_v82_labels` + losses.
- `ksp7/eval_prompt.py` world branch.
- Variants: `tools/ksp7/train_ksp7.py` `S82` / `S82_nopersist` (`--world-sidecar`).
- Tools: `tools/ksp7/gen_k8_world_sidecar.py`, `checks/k8_world_stats.py`, `checks/k8_key_pr.py`.

Deviations from §M, all deliberate:
1. **No `conf` input to E.** It needs the IRLS association for every (scene, candidate) pair. The per-cell match
   statistics already carry it, and query, self and compile rows must see identical inputs.
2. **holding = the simulator grasp check** (`_check_grasp`, gaps ≤ 3 steps filled) instead of "closed ∧ ≤ 4 cm".
   Bowls are grasped at the rim, so their body centre is more than 4 cm from the EE.
3. **Place keys.**
   - Teacher and compile place keys come only from grid / opening candidates.
   - A grasp's partner is the place key nearest to its release, within one chunk, in both teacher and compile. The
     release frame may still show the object settling.
   - Merge groups keep the earliest member, as §M.5 specifies.
4. **Gripper crossings up to the last step are candidates.** Demos often end less than 0.5 s after the release. FINAL
   stays the last candidate.
5. **Key cap (> 8).** Drop the lowest score; ties go to the latest key. Never drop the goal (FINAL, or the last key
   when FINAL is not added). The teacher uses equal scores.
6. **The sidecar track may be one frame longer than the training segment** (R1 post-action protocol). Any other
   length mismatch is an error.

Training logs:
- `l_gq`, `l_gs`, `l_gc`
- `g_acc` (query rows), `self_acc`, `change_bacc` (balanced), `j_mae`
- `key_precision` / `key_recall` (keys E compiles vs teacher keys of the prompt, every logging step)
- `used_teacher`, `p_teacher`, `n_keys`, `n_cand`

Eval:
- `ksp_compiled.key_steps` / `key_kinds` per trial.
- The `ksp8_pending` re-localisation source falls back to them.
7. **Key action chunks are sampled by path length (§M.11)** after the E1 tempo measurement (S8 Chain: pause_long −3.2
   pt, speed_0.5 −14.8 pt); the §L "chunk-only" fix (v8.1 moving frames stays withdrawn).
   - Per delta action, ℓ_t = |dpos| + 0.05·angle(drot) + 0.01·|Δ debounced gripper sign| (a switch = 2 cm; a pause = 0).
   - The window is s_b ± W/2. W is the frozen per-suite median native-window path length at gripper crossings, clamped
     to [2, 6] cm (`k8_world_stats` `arc_window_m` → `--arc-window-m`).
   - The window is split into 20 equal path intervals. Each sample aggregates its deltas: position by overlap-weighted
     sum, rotation composed in time order, gripper = the last overlapping step (the `warp_actions` rule).
   - Frames stay at b ∓ 10 steps.
8. **After the Combination teacher-key check (failed: 59/164 tasks label-valid < 0.8; W at the clamp):**
   - **Action units.** Raw LIBERO actions are normalised OSC_POSE commands (robosuite `output_max`: 0.05 m and
     0.5 rad per unit). `step_lengths` now converts them, so ℓ_t = 0.05·|dpos| + 0.05·0.5·angle + 0.01·|Δsign| in m
     of commanded set-point path. The [2, 6] cm clamp is removed: it assumed the path was the real EE motion.
     W = the plain median; it only has to be the same constant at training and test.
   - **Kinematic holding.** 12 % of demos had no grasp key, depending on where the bowl started (on stove 41 %,
     on ramekin 28 %, in the top drawer 23 %), because the sim grasp check misses rim grasps. Now
     held |= "carried": inside a closed gripper span, from c + 10 on, the object keeps its offset to the EE within
     2 cm and is carried ≥ 2 cm (until the offset drifts). This is applied before both labels and targets
     (`kinematic_holding`), in data, `k8_world_stats` (which reports `kinematic_held_objects_added`) and `k8_key_pr`.
