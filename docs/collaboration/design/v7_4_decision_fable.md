# v7.4 decision — why nothing reads the goal at 0.15T, and what to run now (Fable, 2026-10-13)

Inputs: `results/K7_P1c_v73_smoke.md` (+ `K7_P1c/*.json`), `K7_P1b_probes.md`, `v7_3_spec.md` §8–9, my critique §5, code
`implementation/ksp7/{encoder,modules,policy,data}.py` @ cvpr27-dev, BPP upstream `prompt_obs_encoder.py` /
`libero_replay_image_dataset.py` / `sampler.py`, probe `tools/ksp7/checks/k7_probes.py`. Rule: deepen, never fall back.

## 0. Verdict in five lines
1. **H-B is the main cause, stated more sharply: KSP7 has no position channel on the CURRENT side at all.** BPP's current
   tokens are absolute `ee_pos` (range-normalised) / `ee_ori` / gripper at 2 frames and every prompt chunk carries the same
   absolute triple (first step of the chunk) inside its pooled token (`PairPromptTransformerTokenizer`, `prompt_type:
   proprioception`, `normalizer: ee_pos range, ee_ori identity`). "Target pose of the release chunk − my pose" is a
   subtraction of two tokens. KSP7 feeds velocity (`pos_t ⊖ pos_{t−1}` ×100) and gripper on the current side and
   within-chunk deltas on the prompt side: the place target can only be recovered from CLIP CLS tokens (scaffold, S1
   columns, s_i) or from the correlation maps (S2) — the hard channel — and "where am I" has no channel except CLS.
2. **The velocity token is the shortcut that lets our models match BPP's loss without the goal.** Expert transport is
   straight-line; `pos_scale_step = 100` makes the last-step displacement a unit-scale, high-SNR predictor of the next 16
   deltas for most late queries. BPP has only the (weak) difference of two range-normalised absolutes; it took the
   prompt-pose route instead (+52 % at late/low-t). That is why mean true losses agree (0.0206 / 0.0215 / 0.0233) while
   Δ_swap differs 40×. The shortcut cannot pick the direction at transport onset or decide when to stop → it will not
   generalise to held-out Combination tasks. Check D3 below (cheap) before believing it fully.
3. **H-A (stale bank) is real and must be fixed, and it is worse than "wrong metrics":** the necessity head (weight 0.1
   from step 0) and the hinge are trained against a token set produced by ~160-step-older weights; the cheapest
   discriminator is *co-drift* (fresh prompt tokens share the current tokens' ViT drift, stale ones do not), so the head
   actively teaches the reader a staleness detector, the hinge margin is satisfied for free, the curriculum unlocks on it.
   It does not explain why S1 reads nothing; (1)–(2) do.
4. **Two probe/training mismatches make P-a on KSP7 checkpoints pessimistic (not a reason to relax the verdict, but the
   probe must be corrected before judging v7.4):** (a) `KSP7ObsEncoder.tau()` returns `tau_end = 0.25` whenever
   `not self.training` (encoder.py:284) and `composer_tau()` returns 0.25 (encoder.py:293–297), while the checkpoints were
   trained at τ = 0.87 (S1) / 0.90 (S2 composer) (progress 17 712 / 115 128 = 0.154): the probe sharpens the window bias 3.5×
   relative to training, so keys at w̃/w̃_peak ≈ 0.35 (the last key for a t/T = 0.6 query under the flat-start q with σ ≈
   2.2) go from attention ratio 0.3 to 0.015. (b) `Scaffold.forward(training=False)` returns the learned null tokens
   (modules.py:457–459), which the composer has NEVER seen (p_drop = 0 until 0.2T, `if p_drop > 0.0`): the S2 probe
   feeds out-of-distribution scaffold tokens. The train-log S2 swap_ratio (< 0.03 for 9 deciles, even with the staleness
   inflation) says the gap path did not read regardless; the S1 picture (train 0.4–1.0 stale vs probe 0.03 %) is
   genuinely undetermined. D2 settles it in 30 min.
5. **v7.4 = proprioceptive gap (prompt key pose ⊖ current pose, in the action frame) + fresh swaps + S on fresh hard
   negatives + velocity dropout + prompt-internal static map + probe fix.** 11 parallel 2-epoch smokes + 5 diagnostic
   GPUs, decision in ≈ 4.5 h (§3).

## 1. Diagnosis (answers to Q1)
* **Scaffold wide path but no goal reading — why.** The scaffold keys are `s_i + E[r_i]`, s_i = AttnPool over [4 CLS, p_i,
  a_i]. The goal bits in s_i are (i) the agentview CLS of the release post frame — CLIP CLS is a global semantic summary
  and encodes table position weakly, (ii) a_i / p_i of transport chunks = displacement direction *from the pick*. Using
  (ii) needs "where am I relative to the pick", which the current tokens do not contain (velocity only). So the wide
  path carries weak visual goal bits and no comparison frame. BPP reads the same CLS tokens and does not need them: its
  goal is in the pose tokens (to be confirmed by D1). The scaffold also never faces the hinge (H2 reuses the true read's
  scaffold tokens in the swap pass), so nothing ever pressured it to carry the goal.
* **Prompt time-warp (p = 0.5).** A warp preserves the path and the post-frame contents; it only perturbs speeds in a_i /
  p_i and adds dwell keys. Not a cause; keep it (tempo claim). V8 checks it anyway.
* **Relative-only current proprio.** See 0.1–0.2: the design removed the *comparison frame*, not just an input. The fix
  is not to re-add absolute pose but to feed the *difference* to each key's post-configuration (translation-invariant in
  the shared frame; "no absolute pose anywhere" stays literally true).
* **Hard-negative bank feeding the scaffold.** No: the swap read reuses the true scaffold tokens (H2). What it does feed
  is the necessity head and the hinge (0.3).
* **P-b' spread 9.9 % with Δ_goal ≈ 0.** Consistent: key content that matters is goal-agnostic phase content (a_tok of
  "lift", p_tok widths of "release"), shared by all 164 pick-and-place tasks; 87 % of hard pairs even share the pick phrase.
* **Association / static map (secondary, kept separate from the goal question).** Agentview θ scale 0.76 (was 0.925 under
  v7.2 because the un-normalised Tikhonov hid the soft-argmax contraction; v7.3's `irls_normalize` exposed it); v7.3.1
  local soft-argmax is the fix — the running v7.3.1 re-smoke's P-c' will show scale ≈ 1. Wrist `static_map` 0.11: the
  current→key hard argmax of finger cells does not land on itself across phases (the gripper's appearance changes with
  open/closed/held object; penultimate CLIP tokens are contextual). The statistic should come from pairs with
  consistent appearance: the prompt's own `first_i → post_i` pairs (§2.5).
* **H-C items not supported by the evidence at 0.15T:** τ schedules are still ≈ 1 in training; sinks are 4 of ~330
  memory columns; the extra losses do not touch the decoder path. V9 (CF + necessity off) bounds their effect.

## 2. v7.4 specification (answers to Q2; everything not listed = v7.3.1)

### 2.1 Proprioceptive gap (new; both stages)
Frames. Prompt key i has post-configuration pose (R_i, t_i) and first-configuration pose (R_i^f, t_i^f) (absolute, from
`obs[pos_key] / obs[ori_key]` at `post_idx` / `first`, kept in `comp` as `pose_post`, `pose_first`, never tokenised);
widths w_i^post, w_i^first (already there). Current pose (R_now, t_now), width w_now from the latest obs frame (returned by
`_current` alongside `width_now`). Gap expressed in the **action frame** (`gap_frame`):
* LIBERO (OSC_POSE deltas in the base frame, `gap_frame = 'base'`): δt_i = t_i − t_now, δR_i = R_i R_nowᵀ.
* UMI (actions relative to the current EE, `gap_frame = 'ee'`): δt_i = R_nowᵀ (t_i − t_now), δR_i = R_nowᵀ R_i.

Per (query b, key i) feature vector, post and first configurations stacked:
    γ_i = [ δt_i · 10 ; (rot6d(δR_i) − I6) · 10 ; (w_i^post − w_now) · 25 ; ‖δt_i‖ · 10 ]  (11)  ⊕  same for first (11)  = 22
(scales = existing `pos_scale_chunk`, `rot_scale`, `grip_scale`; δt clamped to ±1 m; no learned normaliser). Token
gp_i = `gap_prop_tok` = mlp(22 → 768 → 768, LN) → (B, n, d). Cost: B·n·22 inputs, negligible.

Where it enters (all four; placement ablations later):
1. **Composer key groups (S2):** group = [4 gap tokens, a_tok, p_tok, **gp_i**] (`self.group = gap_tokens + 3`); DONE group
   = last key's tokens + offsets, `done_int` gets a third row for gp.
2. **Gap summary for prior / posterior / m_head (S2):** g̃_i = [mean H_1; mean H_2; v_i (16); **γ_i (22)**] → 294-d
   (`din = 2c + 38`). S1: x_i = [s_i + E[r_i]; φ; **γ_i**] (`din = 2d + 22`). This is what lets q and p become
   pose-aware ("which key am I nearest to") instead of clock-driven (H_q ≈ 2.0 = the flat-start Gaussian's entropy).
3. **Scaffold keys (S2):** keys_i(b) = s_i + E[r_i] + gp_i(b) (kv becomes per-sample (B, n, d)).
4. **Ego / servo token (S2):** ego = Lin(8 + 22 → d)([Σ_i w̃_i θ_i ; Σ_i w̃_i γ_i]) — the window-weighted gap to the current
   key is the lowest-dimensional "act on the gap" signal and the direct analogue of BPP's subtraction. S1: gp_i is a 36th
   column of each chunk (mem per-sample), and Σ_i w̃_i γ_i is concatenated to the progress token input.

Invariance / story. Nothing absolute is fed; the model only sees differences to key configurations, computed in the frame
the prompt and the execution share. LIBERO: the base frame. UMI: all demos of a scene are localised in one SLAM map, and
the map is registered to the robot base through the table tag (the same calibration the UMI→robot deployment already
needs); human-demo keys that are infeasible still have valid poses (gap defined; L_diff masked as before). Expected
division of labour: the proprio gap gives the coarse target (object placement noise of a few cm is not in it), the
relational visual gap gives the residual (which bowl, final alignment) — this is the ablation B22 (proprio gap only vs
both) and keeps the B1+B2 ≥ 2 pt alarm. "Same task, other demo" invariance holds (key poses of a task agree to the
placement noise). No hindsight leak (uses only the current pose and the prompt).

### 2.2 Velocity dropout (current proprio tokens)
Per sample with p_vel = 0.3 in training, the two current tokens `cur_pos` (rel pos) and `cur_rot` are replaced by learned
null tokens (the gripper token stays). Removes the shortcut of 0.2 as a free lunch while keeping velocity available at
test. Flag `vel_dropout`; V3 decides whether it is in the full run.

### 2.3 Stale-bank fix (F2 bank stores raw prompts)
* `_cf_bank[task]` = the raw prompt item: images as uint8 on the GPU (`(x·255).round()`; 13 frames × 2 cams ≈ 3.9 MB/task;
  Combination 0.65 GB, Chain ≈ 2 GB — CPU-pinned with non_blocking H2D if GPU memory is tight), low-dim raw, raw actions,
  metadata. Delete `_bank_pack / _bank_unpack / _BANK_KEYS`; `bank_mb` now reports image MB.
* **Pre-fill at start-up:** one pass over the task list through `KSP7CrossEpisodeBatchedByTaskDataset._prompt_item` (CPU,
  ≈ 1–2 min) so hard negatives exist from step 0 (`hard_used` ≈ 0.7 from the first decile; no same-task fallback).
* **Swap compile on every CF step with the current weights:** `with torch.no_grad(), autocast: swap = enc.compile_prompt(
  prep(raw))` in train mode (train transforms, stochastic gates, as the true prompt). Cost ≈ one prompt ViT pass (≈ 26
  images/cam) on every 2nd step ≈ +7 % wall. No gradient into A through the swap (as before).
* Same-scene negative draw unchanged (k = 3 CLIP neighbours, p = 0.7); a different demo of the neighbour task is not
  needed.

### 2.4 S, necessity head, curriculum (fresh)
* On hard-negative CF steps: S_step = Σ_b 1[t_b/T_b ≥ 0.4 ∧ τ_b < 0.2 T_diff] (ℓ_b^swap − ℓ_b) / Σ_b 1[…] ℓ_b (ratio of
  sums; ≈ 30 samples/step). S_hard = EMA_200 over hard steps; S_rand separately; `swap_ratio` (all samples) still logged.
  **Unlock u = first progress ≥ 0.1T with S_hard > 0.10** (BPP@2ep is 0.52 at the same point; 0.10 is 5× the probe's CI
  half-width); deadline 0.4T forced + flagged, as before. All compression ramps unchanged on the shifted clock.
* Necessity head unchanged in form (weight 0.1 from step 0 on CF steps) but now on fresh negatives. Expectation with the
  proprio gap: nec_acc_hard ≥ 0.7 by 0.15T for a real reason (the release key's γ differs by the target offset).
* Hinge weights / margins as v7.3.1 (ω = 1 + late + low, margin only late, random negatives ω = 1).

### 2.5 Static map from the prompt's own frames (F4 statistic)
M_c is updated from `first_i → post_i` pairs inside the compiled prompt (both frames are already encoded; one extra
n × 49 × 49 correlation per camera), restricted to chunks with ‖t_i − t_i^f‖ > 3 cm (`rel[:, :3]` is already in
`compile_prompt`): still_c = mean_i 1[|hard Δ(first_i → post_i)| < 0.08]. EMA 0.99 as now. Appearance is consistent
within an episode, so finger cells match themselves and background cells move ≫ 1 cell in the wrist view; agentview →
≈ 1 except the arm/object. Flag `static_from_prompt=True`; the current→key formula for r_att is unchanged. Targets at
0.15T: wrist bottom rows > 0.7, agentview mean > 0.8. Contraction: v7.3.1 local soft-argmax stays; read-out agentview θ
scale 1 ± 0.03. If the wrist field is still large after that, the next lever is the correlation features (fine-level
temperature / projection), not the fit.

### 2.6 Probe / schedule read at a checkpoint (code + protocol)
* `tau()` and `composer_tau()` read `self.progress` in eval too (`scaffold_drop()` already does); the policy sets
  `enc.progress = ksp_step / T` on load and `prompt()` keeps setting 1.0 for deployment. The probe sets the checkpoint's
  progress (0.154 for the P1c checkpoints).
* Probe protocol **P-a′** for mid-training checkpoints: training τ, scaffold in training mode with p_drop = 0
  (`enc.scaffold.forward` wrapped with `training=True, p_drop=0.0`), everything else as P-a. Report P-a (deployment
  protocol) alongside; the v7.4 criterion is on P-a′, the deployment gap (P-a vs P-a′) is a separate read-out that the
  scaffold ramp and the τ ramp must close by 0.6T.

### 2.7 Code map (for Opus / executor)
`geometry.py`: `pose_gap(R_now, t_now, R_i, t_i, frame)`. `encoder.py`: `compile_prompt` keeps `pose_post/pose_first`;
`_current` returns `pose_now`; `gap_prop_tok`, `vel_null`, `done_int` 3 rows, `group = gap_tokens + 3`, `ego_tok`
Lin(30 → d), `prior/posterior din += 22`, `_compose_biased` adds gp to groups and to the scaffold keys, `_read_s1` adds
the gp column and γ to x; `static_from_prompt` statistic in `compile_prompt`; `tau()/composer_tau()` on progress.
`policy.py`: raw bank + pre-fill + fresh compile in `_swap_prompt`; `_update_use` on S_hard; `enc.progress` on load.
`k7_probes.py`: `--progress`, `--live-scaffold`, P-e conditions (§3). Tests: gap = 0 when the current pose equals the key
pose; base/ee frame consistency; bank round-trip (uint8) reproduces the compile within bf16 tolerance; S_hard = 0 for a
same-prompt swap.

## 3. What to run now on 16 GPUs (answer to Q3)
All smokes: Combination, R1 selection, seed 0, world size 1, real schedule, `--stop-after-epoch 2` (17 712 steps, ≈ 3.8 h
with the fresh compile), code = v7.3.1 + §2 (per-variant flags). BPP@2ep reference exists (`k7_v73_bppref_comb_ep2`,
no new BPP run). Start everything at once; the diagnostics finish in ≤ 1 h and frame the reading of the smokes.

### 3.1 Diagnostics (5 GPUs, ≤ 1 h)
| id | GPUs | what | decides |
|---|---|---|---|
| **D1 P-e** | 2 (BPP R1 final; BPP@2ep) | 200 batches, conditions vs same-scene/other-goal prompt: full swap; **swap-only** proprio / images / actions; **keep-only** proprio / images / actions (swap the other two); plus **current-pose shuffle** (permute `ee_pos/ee_ori` across the batch, images kept). Late/low-t group. | H-B directly. Prediction: keep-only-proprio retains ≥ 50 % of the full-swap Δ and swap-only-proprio alone gives ≥ 20 %; keep-only-images < 20 %; current-pose shuffle ≥ 20 %. If instead keep-only-images carries it, BPP reads the target from CLS → our scaffold/S1 should have been able to, and V1/V5/V7 become the variants to read. |
| **D2 P-a′** | 2 (P1c S2, S1 ckpts; then the v7.3.1 re-smoke ckpt) | P-a with training τ (0.87 / 0.90) and live scaffold, 200 batches | Whether the 0.013 ratio is partly probe artefact. S1 Δ_ss(late, low-t) ≥ 10 % → the window-bias eval sharpening is a real deployment issue (τ ramp must be gentler, 0.25 → 0.5) and the stale-bank signal was not all staleness. |
| **D3** | CPU, 10 min | From the P1c `.npz` on the server: mean L_true on {late ∧ low-t} for BPP@2ep, S2, S1 (and early/low-t) | Velocity shortcut: S2 ≤ 1.05 × BPP there = shortcut confirmed (fits without the goal); S2 ≥ 1.3 × BPP = it simply lacks the goal and pays. Either way the gap is the fix; it changes whether V3 is mandatory. |
| **D4** | 1, 20 min | Resume the P1c S2 checkpoint for 300 steps logging `swap_ratio` with the bank entry AND with a fresh compile of the same task (both no-grad) | H-A magnitude. Expect bank ≫ fresh. |

### 3.2 Smoke matrix (11 GPUs, ≈ 3.8 h + 0.5 h probes)
| id | stage | config (on top of v7.3.1 + fresh bank + S_hard + static_from_prompt + probe fix) | purpose |
|---|---|---|---|
| V1 | S2 | fresh swaps only, no proprio gap | isolates H-A |
| **V2** | S2 | + proprio gap (entries 1–4) | **candidate** |
| V2b | S2 | V2, seed 1 | variance of the primary criterion |
| V3 | S2 | V2 + velocity dropout 0.3 | shortcut removal |
| V4 | S2 | V2 + proprio-gap dropout 0.3 (γ → 0 + flag, gp → null, per sample) | forces the visual gap to be learned too |
| V5 | S1 | fresh swaps only | H-A on the generic reader |
| V6 | S1 | + proprio gap (column + γ in x + progress input) | gap on the BPP-like reader |
| V7 | S1 | fresh swaps + **absolute** pose tokens exactly as BPP (prompt column `ee_pos/ee_ori/grip` range-normalised; current tokens absolute) | **control only, not a method candidate**: upper bound of the channel on our reader |
| V8 | S2 | V2 with p_warp = 0 | H-C: time-warp |
| V9 | S2 | V2 with CF + necessity off, adaptive off (v7.2 fixed ramps) | H-C: do the auxiliary losses hinder an easy channel? |
| V10 | S2 | proprio gap only in entries 2 + 4 (g̃ and ego token; no per-key gp tokens, no scaffold gp) | minimal placement; guards against the composer leaning on gp tokens alone |

When D1/D2/D4 GPUs free (≈ 1 h), optionally start V1-seed1 and V6-seed1 (they finish 1 h after the rest).

### 3.3 Read-outs per smoke (all at the 2-epoch checkpoint)
Probes: P-a′ (primary), P-a (deployment protocol), P-b′, P-c′, plus `static_map` / θ scale / `hard_used` from the log.
* **PRIMARY (pass):** Δ_ss(late, low-t) on P-a′ ≥ 26 % (= 0.5 × 52.1 %), bootstrap lower bound ≥ 15 %; |Δ(same task,
  other demo)| < 2 % in every group; true loss on {late ∧ low-t} ≤ 1.05 × BPP@2ep.
* **Health (all must hold for the chosen variant):** S_hard (fresh) ≥ 0.20 in the last decile and rising; nec_acc_hard ≥
  0.7; rank_phase_corr_p > 0.5; H_q ∈ [0.3, 1.8] (should drop from 2.0 once γ feeds q); argmax DONE < 1 % before the last
  chunk; `hard_used` ≈ 0.7 from decile 0; agentview θ scale 1 ± 0.03; wrist static_map bottom rows > 0.7, agentview mean >
  0.8; step time ≤ 1.25 × BPP (0.69 s); P-a′ vs P-a gap reported.
* **P-b′ (secondary):** early queries' argmin forced window = nearest-after key > 25 % (chance ≈ 10 %).

### 3.4 Decision rule (end of the 4.5 h)
| outcome | full S2 Combination run config |
|---|---|
| V2 passes | V2 (+ velocity dropout if V3 passes with Δ ≥ V2's Δ and true loss not worse by > 5 %; + gap dropout if V4 passes likewise and its P-b′ is better). Seed from V2 vs V2b: if they disagree on pass, run the full run with 2 seeds. |
| V2 fails, V1 passes | H-B wrong, H-A was it: full run = V2 anyway if Δ_V2 ≥ Δ_V1 (the gap is principled and cannot hurt), else V1 and rethink the gap placement from V10. |
| V2 fails, V7 passes (≥ 26 %) | the channel works on our reader but the *gap* formulation/placement is at fault → move γ also into the current tokens as "gap to the last kept key" and to every composer query row (one more 4 h smoke); never ship V7. |
| V2 and V7 fail, D1 says BPP reads via proprio | H-C on our reader path: next smoke = V2 with τ fixed at 1.0 to 0.3T, sinks off, hinge off (= V9-like) and the window source forced to the prior-free flat start; D2's P-a′ numbers decide between bias sharpening and composer depth. |
| D1 says BPP reads via images (keep-only-images retains ≥ 50 %) | goal = CLS content; then V1/V5 should already move; if they do not, the current side needs spatial tokens (4 × 4 grid of the current agentview in the composer, as the S1 memory has) — add to V2 as V2′ and re-smoke. |
| V10 ≈ V2 | prefer V10's placement for the paper (smaller), keep entries 1 + 3 as an ablation. |

GO to the full run is "V2 (or its approved sibling) passes PRIMARY + health"; the full run keeps the spec §5 0.5T
criteria (S > 0.05 → now S_hard > 0.10; kept/n ∈ [0.2, 0.6]; H_q > 0.3; agree ∈ [0.5, 0.95]; p(+1) > 0.05; VOC_prior > 0.5)
and adds Δ_ss(late, low-t) ≥ 0.5 × BPP R1 final (+504 %/+45 % early → use the late/low-t cell of the final R1 probe) at
0.5T on P-a′ and ≥ the same at 1.0T on P-a (deployment protocol, scaffold null, τ = 0.25).

## 4. Risks I would watch
* The composer may read the goal purely from gp tokens and leave the visual gap unused (V4 and B22 measure it; the
  kill rule B1+B2 < 2 pt stands — then the visual reader must be deepened, not dropped).
* Pre-filled bank memory on Chain (≈ 2 GB uint8): keep it CPU-pinned there.
* Fresh compile + 100-query batches: +7 % step time; if the step time exceeds 1.25 × BPP, compile the swap on every 3rd
  step instead (S EMA window in steps unchanged).
* UMI frame registration becomes a hard dependency of the proprio gap: schedule the tag calibration with the first data
  session (user), and keep V4-style gap dropout in the full run so the policy degrades gracefully when the registration
  is poor.

## 5. Code review of the v7.4 implementation (commit 261cd6e; Fable, 2026-10-13) — **no blockers**
Reviewed: `geometry.pose_gap`; `encoder.py` (`_prop_gap`, `_gp_tokens`, `_update_static_from_prompt`, `_current`
4-tuple + velocity dropout + abs control, `_read_s1` per-sample columns, `_read_s2` g̃/ego, `_compose_biased` gp + DONE gp
+ per-sample scaffold keys, `tau`/`composer_tau` on progress); `modules.Scaffold`; `policy.py` (raw bank, pre-fill,
fresh no-grad compile with `update_stats=False`, `_update_use` all-reduce on every CF step, S_hard on late ∧ low);
`data.py` live registry; `train_ksp7.py` variants; tests. The 11 variants are comparable (same bank / S_hard / static
statistic / schedule; only the intended flags differ; `touch()` keeps unused v7.4 parameters in the DDP graph).

Answers to the open points:
* (a) **rot6d convention — `'ee'` translation is transposed, `'base'` is right.** `rot6d_to_matrix` reproduces
  pytorch3d's `quaternion_to_matrix` (R[0,1] = 2(ij − kr)), i.e. the COLUMN convention v_world = R v_local; so the EE-frame
  vector is R_nowᵀ (t_key − t_now), and `einsum('bnj,bnkj->bnk', dt, Rn)` computes R_now dt. Fix geometry.py: the index
  string must be `'bnj,bnjk->bnk'` (and drop the "row vectors" remark in the docstring; `relative_pose`'s R0ᵀR1 and the
  `'ee'` dR = R_nowᵀ R_key are already column-consistent). LIBERO runs `gap_frame='base'`, so the matrix is unaffected;
  fix now anyway and strengthen the test: R_now = Rz(90°), t_key − t_now = (1, 0, 0) ⇒ dt_ee = (0, −1, 0) (the current
  test's norm check cannot distinguish R from Rᵀ).
* (b) **Pre-fill before the next epoch's worker fork — acceptable.** `tsbpp.hdf5_replay._FilePool.get` closes inherited
  handles on a pid change and `__getstate__` drops them on pickle; only the train batched dataset is of the KSP7 class,
  so `live()` returns the right one; `_prompt_item` restores the sampler hook. Cheap belt-and-braces: after pre-fill call
  the pool's `close()` if reachable (`ds.dataset.sampler.replay_buffer…`), and log `bank == number of tasks` at step 1
  (the runbook already asks for it). Add a warning when `live()` is None (an empty bank on one DDP rank would desync the
  `all_reduce`, since `_update_use` is only reached when `swap is not None`).
* (c) **DONE group gp = gp of the last key + `done_int[2]` — correct** ("hold the final configuration"); the group adds
  E[r_last + 1] as the other DONE tokens do.
* (d) **S1 gp column + E — correct** (the other columns receive E before the expand, gp adds it itself; `col_state` is
  built after the concat, so the bias covers the new column).
* (e) **Comparability — fine.** Dropout variants consume extra RNG (different noise streams), which does not matter at
  this effect size. V7 is `prop_gap=False` + absolute tokens, as intended.

Non-blocking fixes, in priority order (1–2 before the start if they take < 15 min, the rest during the runs):
1. **Share the gap-dropout mask between the true and the swap read (V4 only).** `_prop_gap` draws `drop` on every call,
   so on CF steps the true and swap passes see different masks and the hinge / S_hard / necessity head compare
   different conditions. Mirror review M1 (`_win_draw`): store the mask on the true read, reuse it in `mode='swap'`.
2. **Probe protocol P-a′ is not in the probe yet:** `k7_probes.ksp7_prepare` hard-codes `enc.progress = 1.0` (line 363) →
   τ = 0.25 and scaffold = null even on v7.4 checkpoints. Add `--progress` (set `enc.progress` and
   `policy.probe_progress`) and `--live-scaffold` (wrap `enc.scaffold.forward` with `training=True, p_drop=0.0`). Needed
   before the read-out, not before the start. For the P1c (v7.3 frozen-code) checkpoints set τ by monkeypatching
   `enc.tau` / `enc.composer_tau` to 0.87 / 0.90.
3. **Host syncs in the CF branch:** `num`, `den`, `ratio` are `float(...)` of GPU tensors plus `t.tolist()` → ~4 syncs per
   CF step. Build `t` from tensors and read once (`tolist()`); keep `ratio` on the device until the logging step. Check the
   start-up step time against the 0.69 s budget (fresh compile is +7 %); not a correctness issue.
4. **`abs_pose_control` fidelity (V7 only):** BPP range-normalises `ee_pos` / `gripper_states` to [−1, 1] from
   replay-buffer stats; the control uses `pos · 5` (world z ≈ 1 → 5) through an LN-terminated MLP. Learnable, but if V7 is
   later cited as "exactly BPP's channel", pass the normalizer stats (min/max) into the encoder config and normalise.
5. Gap dropout zeroes γ without a flag; "all gaps zero" is physically impossible so the model can infer the drop, but a
   learned null γ-vector would be cleaner. Leave for now (G = 22 must stay fixed across the matrix).
6. S1 DONE columns do not carry a gp column (only s, a, p + offsets); harmless because the DONE bias is log w̃_done/τ and
   DONE is masked for t < T − 20; add later for symmetry.

What to watch in the first 10 minutes of every run (abort early if violated): `bank` = 164 after step 1; `hard_used` ≈ 0.7
in decile 0; `bank_mb` ≈ 650; step time ≤ 0.86 s (1.25 × BPP); `static_map` wrist bottom rows rising from 0.5 within the
first 500 steps (EMA 0.99) and agentview mean > 0.8; `s_hard_step` finite on hard CF steps; no NaN in `l_cf`.
