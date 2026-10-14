# v7.5 decision — Phase 1d read, critique of Opus's reading, and the next matrix (Fable, 2026-10-13)

Inputs: `results/K7_P1d_v74_matrix.md` @ be43580, per-decile logs `K7_P1d/<id>.json`, `K7_P1d/diag/*`, code @ 274a7b8.
Rule: deepen, never fall back.

## 0. Verdict in six lines
1. **H-B closed.** D1: BPP's goal read is 72 % proprio-carried; our models without the gap read nothing (V1/V5), with it
   V2/V2b read +66/+75 %. The proprioceptive gap is the right channel and stays.
2. **R1 (scaffold = shortcut) is right, and the mechanism is the one we already knew from v7.2:** the wide path wins the
   race and the structured (windowed) path never has to learn. Live scaffold alone +65.4 %, composer path +2.7 %; V10
   (no gp in the scaffold) is the only S2 run whose deployed path reads (+13.4 %). The scaffold has done its job as a
   diagnostic (it proved the decoder *can* use "goal pose − my pose") and must go, or at least lose gp.
3. **R2 (necessity head destroys the geometry) is right, and the per-decile `conf` proves it beyond static_map:** mean
   max correspondence probability on the agentview goes 0.235 → 0.114 → 0.023 ≈ 1/49 (uniform) by decile 2 in V1, V2,
   V10 — every run with the head on — and stays 0.24–0.27 for the whole run in V9 (head off). Static_map 0.83 → 0.02 is
   the same event seen through the hard argmax. Before decile 6 the head is the ONLY gradient that differs between V2
   and V9 (β_cf = 0, λ = 0, β_rev ≈ 0). Neither the estimator nor the features are at fault: with p intact, V9 gives
   θ_av 0.955 (v7.3: 0.76) — the local soft-argmax works.
4. **One thing Opus's reading misses: the pressure.** D3 says v7.3 S2 reached 1.008 × BPP's late∧low-t loss WITHOUT the
   goal; V1/V5 sit at 0.85 × BPP with no read. Our models pay almost nothing for ignoring the goal because the ×100
   velocity token predicts the next 16 deltas of a straight-line expert; BPP pays 52 %. The gradient that should teach
   the windowed path is a fraction of BPP's, so the slowest path never gets there — the scaffold is only where the small
   pressure drained to. Velocity dropout 0.3 (V3) is a half-measure. v7.5 removes the velocity token (null tokens): the
   current state is what I see plus my gripper; where I am is given by the gaps to the keys. BPP has no velocity either.
5. **The "deployment protocol" probe is still not deployment:** P-a uses the hindsight window w = q. At deployment the
   window comes from the prior/filter. The primary criterion becomes **P-a″ = scaffold null, τ at the checkpoint's
   progress, window from the PRIOR p** (actions=None in `read`), with the q-window version reported next to it — the
   pair is also the hindsight-leak meter the spec (M2) wanted and could not measure before 0.3T.
6. **v7.5 = v7.4 − scaffold − velocity token − necessity loss (kept as a detached meter) + CF hinge moved to the
   compression clock + goal-group option + probe fix.** 9 two-epoch runs + one ws6 full run started now as a free
   option; decision in ≈ 4.5 h (§4).

## 1. Critique of the reading (Q1–Q3)
### 1.1 R1 — right; and H is legitimate only in one form
* The composer path has the goal one hop away too: the last kept key is always in `sel`, its group holds gp_last, and at
  τ ≈ 0.9 with H_q ≈ 2 the bias on it for a late query is only ≈ −1 nat. It still did not learn (+2.7 %). Two reasons,
  both removable: the scaffold's 1-layer, bias-free, mean-query read is simply faster to fit (R1), and the pressure is
  tiny (0.4 above). So the first experiment is NOT to add a goal token but to remove the crutch and the shortcut and see
  whether the windowed path reads at BPP's pace (C0 below). V10 says the ego-mixture alone gets +13–16 % — the blurred
  v7.2 mixture problem in proprio space — so per-key gp tokens in the groups stay.
* **H (an unwindowed query-side "gap to the last kept key" token):** legitimate in substance — a key program is (keys…,
  goal); the terminal configuration is a property of the whole prompt, not of the window, and BPP reads exactly it. But
  not as a new query token: do it inside the structure as **H′ = the goal group's bias is 0 for every query row** (the
  DONE/last-key memory group = [gap tokens, a, p, gp of the last kept key + offsets] is always in view; the window still
  gates every intermediate key; act/next slots unchanged). "Where am I in the program" stays meaningful because (i) the
  intermediate keys (grasp, lift, sub-goals in Chain) are only reachable through the window, (ii) progress/prior/
  posterior are untouched, (iii) the ablation B23 "goal group only, window off" measures what the program adds over the
  goal — that is the paper's test of the latent-program claim, and Chain is where it must show. Risk: with the goal
  always visible the pressure to learn the window drops (the same starving dynamic). Therefore H′ is an ARM, not the
  base; it is adopted only if C0 (goal behind the window) fails and C-H′ passes. Note that at 2 epochs even BPP's early
  (pick-phase) read is +3 %, so the pick-target part of the window cannot be judged in this smoke anyway.
### 1.2 R2 — right; cheaper than dropping the head, but the head's job is gone
* Mechanism, for the record: D(true) = 1 / D(swap) = 0 is cheapest on a *global* descriptor of the key frames vs the
  current frame; with uniform p the warped key feature F~(a) = mean_b F_post(b) is exactly such a descriptor, and the
  head's gradient reaches `log_scale`, `proj_c` and the ViT through the gap tokens. Nothing defends the geometry early
  because L_diff does not yet use it. V1 (no gp) collapses fastest and on both cameras (wrist conf → 0.05).
* The head was designed (critique 3.2 iii) to bootstrap goal bits into R when nothing else could. γ now carries them
  explicitly, so the bootstrapping role is obsolete. **Default: necessity loss weight 0; keep the head as a detached
  meter** (`nec_feat.detach()` → BCE → `nec_acc_hard/rand` logged; no gradient). Cheaper variant worth one arm, because
  V9's loss is 10 % worse than V2's on the cell (0.917 vs 0.834) and the head may be the reason: **nec-safe** = the
  necessity loss computed from a second composer-layer-1 pass over memory rows with the four visual gap tokens detached
  ([gap_tok.detach(), a, p, gp]); one extra layer on ~75 tokens × B, negligible. It keeps the pressure on the a/p/gp
  path (where the goal bits are) and off the correlation geometry. Not the "stop-gradient into the gap encoder" Opus
  asked about — that would still let the head bend `log_scale`/`proj_c` through the same tokens; detaching the tokens
  themselves is the only clean cut inside one forward.
* The CF hinge is the same kind of pressure through the same paths; β_cf > 0 only from 0.1T, so the matrix cannot say
  whether it also corrupts. Principled placement: **β_cf ramps on the compression clock** (0 → 0.2 over [u, u + 0.2T]),
  i.e. the counterfactual regulariser is applied once S_hard says the read is real — never while it is a staleness or
  descriptor detector. The swap pass stays every 2nd step as the meter (it drives the unlock). Hinge weight 0 in the
  smoke is the same thing in practice (unlock happens late in a 2-epoch run, if at all).
### 1.3 R3 — right; and the read-out targets need repair
* S_hard measures the non-scaffold path (H2) and agrees with P-a; V10's 0.16 is consistent with its +13 %. Keep.
* **H_q ≤ 1.8 at 0.154T was my mistake:** the flat start pins q to a discretised Gaussian with σ(0.154) = max(1, 0.3K)
  (1 − 0.154/0.4) + 0.5 ≈ 2.16 keys (K ≈ 9), whose entropy is ≈ 2.1 nats; β_flat is still 0.31. q cannot be sharper than
  that until β_flat → 0 at 0.4T and the decoder benefits from a sharp window. Same for agree, kept/n (λ starts 0.2T
  after the unlock), P-b′ nearest-after, VOC and the transition rate: **latent-program health is judged at ≥ 0.4T**, in
  the ws6 run (§4.3), not in 2-epoch smokes.
* Realistic at 2 epochs (V9 proves it): agentview conf ≥ 0.2 (uniform 0.02), static_map agentview mean ≥ 0.7, θ_av ∈
  [0.93, 1.03] (V9 0.955; the residual is the arm cells that are "sometimes still"), no constant θ; wrist conf ≥ 0.15.
  The wrist static target ">0.7 on the bottom two rows" was mis-specified: only the bottom-centre cells (6,2)–(6,4) are
  fingers, the other 11 cells of those rows are table that moves — V9's 0.455 may already be right. Target: bottom-centre
  3 cells ≥ 0.6, top two rows ≤ 0.3 (print the 7×7 map; it is logged). Wrist θ 0.81 is genuine association difficulty
  (large viewpoint change); parked until the goal read is settled.
### 1.4 Facts I read differently
* D4: agreed, H-A inflated nothing measurable; the fresh bank stays because it is correct and cheap (+7 %).
* V7 (BPP's absolute channel on our S1 reader) = 0 % and loss 1.044 × is the strongest hint that pressure, not channel,
  is the limiter: our reader with BPP's exact inputs and no velocity did not read in 2 epochs, yet its loss is far below
  BPP-without-goal (1.52 ×). Where does V7 get the goal-dependent part? The only candidate left is the hindsight window
  (q selects the chunk whose a_tok matches the future actions; same-scene swaps share 87 % of the pick phrase, so the
  swap probe under-detects it). That is why P-a″ uses the prior window and reports L(p-window)/L(q-window) − 1 as the
  leak meter; if it is > 10 % the spec's spare lever (a_tok dropout 0.5 inside the key groups) goes in.
* V9's loss (0.917) vs V2 (0.834): the aux losses bought loss, not reading. With the scaffold gone this comparison is
  void; C-nec-safe re-measures it cleanly.

## 2. v7.5 specification (delta over v7.4; flags in brackets)
1. **Scaffold off** [`scaffold=False`] (B15 becomes "scaffold as in v7.4": a training-device ablation only). Arm: scaffold
   keys s_i + E without gp [`scaffold_gp=False`]; arm: scaffold with gp and p_drop 0 → 1 over [0.03T, 0.12T]
   [`scaffold_drop_ramp=(0.03, 0.12)`] = the transfer test inside a 2-epoch smoke.
2. **Velocity token replaced by a two-frame gap history** (round 2, §6): the explicit ×100 velocity rows become null
   [`vel_dropout=1.0`], and the query side gets a second ego token for the previous frame, ego_prev = Lin(22 → d)(Σ_i w̃_i
   γ_i(t−1)) with γ(t−1) from `pos/ori/grip[:, -2]` (same window weights). Motion is then a difference of two tokens, as in
   BPP, never an explicit motion token. Arms: explicit ×100 velocity on (C-vel); explicit velocity with dropout 0.5
   (C-veldrop).
3. **Necessity loss off, head kept as a meter** [`necessity_weight=0.0`, `necessity_meter=True`: BCE on
   `nec_feat.detach()`, log `nec_acc_*`]. Arm: nec-safe [`necessity_detach_gap=True`, weight 0.1]: second layer-1 pass
   with gap tokens detached.
4. **CF hinge on the compression clock** [`cf_clock='compression'`]: β_cf = lin(pc, [0, 0.2T], 0 → 0.2) with pc =
   progress − shift, i.e. 0 until the unlock. Swap pass every 2nd step unchanged (S_hard meter, unlock at 0.10).
5. **Goal group always visible** [`goal_unbiased=True`, arm H′]: in `BiasedComposer.build_bias` the DONE/last-key group's
   columns get bias 0 for all query rows (act/next slots included). Everything else as v7.4.
6. **Probe P-a″** [`k7_probes pa --progress P --window prior|posterior`]: `read(..., actions=None)` gives the prior
   window; report Δ_ss and the cell loss for both windows; leak = L_p/L_q − 1.
7. Unchanged from v7.4: γ (22-d) in groups / g̃ / ego; fresh raw bank; S_hard; static_from_prompt; τ on progress; flat
   start, mono/rate, F3. Expected side effects: loss on the cell rises towards BPP's (no shortcut) — that is the point.

## 3. What the ws6 full run must settle (cannot be seen at 0.154T)
At 0.3T / 0.4T / 0.5T checkpoints (probes P-a″ both windows, P-b′, P-c′, VOC_prior from logged q/p argmax vs t):
H_q ∈ [0.3, 1.5] after β_flat → 0; agree ∈ [0.5, 0.95]; kept/n ∈ [0.2, 0.6] once λ runs; P-b′ early nearest-after ≥ 25 %;
leak L_p/L_q − 1 < 10 %; transition p(+1) > 0.05; Δ_ss(late, low-t, prior window) ≥ 0.5 × BPP R1 final's cell at 1.0T.
A miss → diagnose from these logs (not from a 2-epoch smoke).

## 4. Matrix (16 GPUs; ≈ 4.5 h to the decision)
### 4.1 Nine 2-epoch smokes (ws1, real schedule, `--stop-after-epoch 2`, seed 0 unless noted; BPP@2ep reference reused)
| id | config | question |
|---|---|---|
| **C0** | v7.5 base = §2.1–2.4 (scaffold off, no velocity, nec meter, CF on pc) | does the windowed path read at BPP's pace once crutch and shortcut are gone? |
| C0s1 | C0 seed 1 | variance |
| C-B | C0 + scaffold on, keys s_i + E (no gp) | is a gp-free wide path harmless or still a starver? |
| C-I′ | C0 + scaffold WITH gp, p_drop 0 → 1 over [0.03T, 0.12T] | does a crutch transfer when it is withdrawn? |
| C-H′ | C0 + goal group unbiased | is the window bias what blocks the goal read? |
| C-vel | C0 + explicit ×100 velocity token on (v7.4 rows) | cost/benefit of the shortcut, isolated |
| C-veldrop | C0 + explicit ×100 velocity token with dropout 0.5 | the compromise, if the gap history reads but rolls out jerkily |
| C-nec | C0 + nec-safe loss (weight 0.1, gap tokens detached) | does pressure on the gp/a/p path help without hurting geometry? |
| C-S1 | stage 1 = C0's recipe on the generic reader (gp column, no velocity, nec meter) | B9 ablation + sanity: the BPP-like reader with BPP-like pressure |
### 4.2 Free option started NOW (6 GPUs + 1 probe GPU)
**C0-full**: C0 at ws6, 13 epochs (≈ 4.3 h), checkpoints every 2 epochs, P-a″/P-b′/P-c′ at 4, 6, 8 epochs as they land.
If C0 is the matrix winner this IS Phase 2 and we are 4.5 h ahead; if not, 26 GPU-h are lost and we restart with the
winner. Its 0.3T/0.4T read-outs (§3) arrive ≈ 1.5–2 h after the smokes finish.
### 4.3 Read-outs at the 2-epoch checkpoint (200 batches, fixed noise, as P1d)
* **PRIMARY (round 2):** P-a″ with the **posterior window** (scaffold null, τ at 0.154) Δ_ss(late, low-t) ≥ 26 % with
  bootstrap lower bound ≥ 15 %; |Δ(same task, other demo)| < 2 % in every group; cell loss (q-window) ≤ 1.05 × BPP@2ep.
  **Reported secondaries at 2 epochs:** the prior-window Δ_ss (flag if < 0.5 × the q-window Δ) and the leak meter
  L_p/L_q − 1 (flag if > 10 %). The prior-window criterion (≥ 0.5 × BPP) is enforced at ≥ 0.4T in C0-full (§3).
* **Geometry health (must hold):** agentview conf ≥ 0.2 and static_map mean ≥ 0.7 in the last decile, θ_av ∈ [0.93,
  1.03], no constant θ; wrist conf ≥ 0.15, bottom-centre 3 cells ≥ 0.6. **Meter:** S_hard ≥ 0.15 in the last decile
  and rising; nec_acc_hard (meter) reported, no target. **Deferred to C0-full (§3):** H_q, agree, kept/n, P-b′, VOC,
  transition.
### 4.4 Decision table
| outcome | Phase 2 config |
|---|---|
| C0 passes PRIMARY + geometry | **C0** (C0-full continues as Phase 2). Add nec-safe only if C-nec's cell loss is ≥ 5 % better at equal Δ and geometry. Prefer C-gapmin's placement if ≈ C0 (Δ within CI, loss within 3 %). |
| C0 fails, C-H′ passes | the window bias blocks the goal: adopt H′ as a method element ("the program's terminal configuration is always in view; the window gates the intermediate keys"); restart the full run as C-H′; B23 (goal-only) becomes a mandatory ablation on Chain. |
| C0 and C-H′ fail, C-B passes and C-I′ keeps ≥ 70 % of its read after the ramp | scaffold without gp as a training device (p_drop 0.2T → 0.6T), full run = C-B. |
| C0 and C-H′ fail, C-S1 passes | the S2 composer / gap-token path is the obstacle: gap-token dropout 0.5 until unlock, groups = [a, p, gp] + dropped gap tokens; one more 4 h smoke. |
| everything ≤ 15 % | pressure is still insufficient: check the leak meter first (hindsight window carrying the goal → a_tok dropout 0.5 in groups), then the flat-start width (σ floor 0.5 → 1 key, β_flat 0.5 → 0.25). |
| C-vel ≥ C0 by > 10 % Δ with better loss | keep velocity with dropout 0.5 instead of removal (revisit the story: momentum is a legitimate current-state cue). |

## 5. Risks
* Removing the velocity token may cost smoothness at rollout; BPP lives without it, and the 2-frame CLS pair keeps a
  motion cue. Watch jitter in the first C0-full rollouts (tempo eval covers it).
* Without the scaffold the 2-epoch read may be slow for every S2 arm while C-S1 reads: then the decision table's 4th row
  applies and we lose 4 h, not the week.
* The hindsight leak is the next attractor once the goal is read through the window; the leak meter is now measurable
  from 2 epochs on and the a_tok-dropout lever is specified.

## 6. Round 2 (final decisions after Opus's pushbacks P1/P2)
**P1 — velocity.** Conceded: BPP's two absolute-pose frame tokens do carry the motion implicitly (a difference of two
range-normalised tokens, ≈ 0.04 per cm step), so "BPP has no velocity" was wrong; what BPP lacks is an *explicit* motion
token. Two remarks on the counter-proposals: (i) lowering `pos_scale_step` 100 → 10 does almost nothing — `cur_pos` ends
in a LayerNorm, which removes the input magnitude; the shortcut's strength is the explicit difference, not its scale.
(ii) γ(t) − γ(t−1) = −(t_now − t_{now−1}) for every key (base frame), so "velocity in key space" IS the velocity; computing
it explicitly, or feeding [γ_t; γ_{t−1}] into one token, recreates the shortcut through the first linear layer. The
BPP-matched form is **two separate tokens**: keep the ego token (Σ w̃ θ; Σ w̃ γ_t) and add **ego_prev** = Lin(22 → d)
(Σ w̃ γ_{t−1}) as a 21st query row (n_query 20 → 21 with the scaffold off; U-Net cond width +768). The composer must form
the difference across tokens — the same difficulty BPP has — and the motion cue is fully available at deployment with no
train/test mismatch. **Base = gap history (ego_prev); C-vel = explicit ×100 velocity on; C-veldrop = explicit velocity
with dropout 0.5 replaces C-gapmin** (V10 already answered the gapmin question well enough; the smoothness risk is
the more important unknown). Matrix stays 9 smokes + C0-full. Rollout-side check in C0-full's first eval: action jitter
(mean |a_t − a_{t−1}|) within 1.2 × BPP R1's and the timeout/stop failure class not inflated.

**P2 — prior-window primary.** Agreed: at 0.154T p is trained only by the flat-start KL and β_fwd ≈ 0.015, so a
prior-window failure would not be a reading failure. **PRIMARY = q-window P-a″ (scaffold null, τ at progress);
prior-window Δ and the leak meter L_p/L_q − 1 are reported secondaries at 2 epochs (flags: prior Δ < 0.5 × q Δ; leak >
10 %); the prior-window criterion is enforced at ≥ 0.4T in C0-full.** One caveat kept on record: if q-window Δ passes
while the prior-window Δ ≈ 0 at 2 epochs, the read sits in keys only hindsight can select — that is the leak signature,
and the a_tok-dropout lever goes into the full run before 0.3T rather than after.

Everything else in §2/§4 stands: scaffold off (arms C-B, C-I′), necessity as a detached meter (arm C-nec), CF on the
compression clock, H′ as an arm, geometry targets at 2 epochs, latent-program health at ≥ 0.4T in C0-full.
Code review of 81eddd1 (Fable): **no blockers** for C0 and 7 arms; one must-fix for the C-nec arm only — the nec-safe
pass `first_layer_feat(query, mem_safe, bias)` still leaks the necessity gradient into the correlation geometry through
`query` (the ego token carries Σ w̃ θ from the IRLS fit; `prog` and the `bias` come from q ← g̃ ← gap encoder); call it
as `first_layer_feat(query.detach(), mem_safe, bias.detach())` (encoder.py `_compose_biased`) so the pressure reaches
only [a, p, gp] rows, E, slot/done_type and composer layer 0, as intended. Everything else checked: velocity null in
train and eval (cur_pos/cur_rot kept alive by `touch()`), pose_now 5-tuple and γ(t−1) with the shared dropout mask,
ego_prev query row before the scaffold slice / S1 extra cond token with n_query/n_cond consistent, goal_unbiased bias
rows, scaffold_gp, meter head trained on detached features only, CF on the compression clock (0 until unlock), variants.
