# K7 P1b — collapse probes (P-a, P-b, P-c, P-d) + BPP R1 clean baselines

Executor run, 2026-10-12/13. Diagnostics only; no method code changed. Script `tools/ksp7/checks/k7_probes.py`
(subcommands `clip`, `pa`, `pb`, `pc`); diagnostic BPP launcher `tools/ksp7/checks/bpp_smoke.py` (P-d). Code at the
probe time: `cvpr27-dev` 4ea6948 + the probe commit (the v7.2 smoke checkpoints were trained at 5427e51).
Criteria: `design/v7_3_critique_fable.md` §4.

**Summary**
* **BPP reads the goal.** BPP R1 reads the goal from the prompt, not the particular demo. On Combination the prompt is necessary, so the strong form of D2 ("the goal is inferable from the frame") is refuted.
* **KSP7 v7.2 does not read the prompt at all** (|Δ| < 0.05 % in every condition). The posterior picks DONE for every training sample.
* **P-d confirms compression as a co-cause.** BPP at the same 2600-step compressed schedule does not read the prompt either.
* **The wrist IRLS weights sit on the gripper** (D3 confirmed).

## Common protocol
* 200 Combination **training** batches (100 queries each). Task, prompt and query draws come from a fixed numpy seed; prompt warp is off.
* Eval mode, saved checkpoint weights. BPP and KSP7 both save the EMA-copied weights as `model`; checked in `train_policy_workspace.py`, where `ema.copy_to` runs before `save_checkpoint`.
* bf16 autocast, as in training.
* Per batch, the diffusion noise, the input perturbation and the timesteps are drawn once from a seeded generator and reused for every condition.
* Δ = mean(L_cond) / mean(L_true) − 1, with a 95 % batch-cluster bootstrap (2000 resamples).
* Groups: early t/T < 0.4 (39.9 % of queries) vs late; low diffusion timestep (lowest 20 %, t < 10 of 50) vs high.
* **Condition (3), same scene / other goal** = the nearest training task by cosine of the mean frozen-CLIP (`vit_base_patch16_clip_224.openai`) CLS of the agentview first frames (20 train demos per task). 163 of 164 neighbour pairs have an identical BDDL `(:init …)` block; they are the same pick location with another place target. Table in `K7_P1b/clip_neighbours_pairs.json`.
* **Condition (4), other scene** = a random task with cosine rank > 20.

## P-a — prompt-condition sensitivity
Δ in % (95 % CI). Criterion for "prompt necessary": other scene ≥ 20 % and same scene / other goal ≥ 5 % on early
queries, with same task / other demo ≤ 2 %.

| model | condition | early | late | all | early, low t | early, high t |
|---|---|---|---|---|---|---|
| **BPP R1** (Combination `latest.ckpt` `768fd270…`) | same task, other demo | −0.02 (−0.06, 0.03) | 0.06 | 0.03 | −0.02 | −0.02 |
| | same scene, other goal | **+26.0 (18.9, 34.4)** | +504 | +298 | +45.0 | +13.5 |
| | other scene | **+361 (313, 408)** | +578 | +484 | +720 | +127 |
| **P-d: BPP, 2600 compressed steps** (`e070b35f…`) | same task, other demo | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 |
| | same scene, other goal | **+0.04 (0.01, 0.07)** | 0.03 | 0.03 | 0.04 | 0.05 |
| | other scene | **+0.11 (0.08, 0.15)** | 0.05 | 0.08 | 0.12 | 0.11 |
| KSP7 v7.2 S2 smoke (`34b70df8…`), supplement | same task / same scene / other scene | −0.02 / −0.03 / +0.03 | ≤ 0.03 | ≤ 0.01 | | |
| KSP7 v7.2 S1 smoke (`c1787a5b…`), supplement | same task / same scene / other scene | −0.01 / 0.00 / 0.00 | ≤ 0.02 | ≤ 0.02 | | |

Mean true loss: R1 0.0137, P-d 0.068, S2 0.062, S1 0.064.

**Reading.**
* **BPP R1 meets the criterion.** It reads the goal, not the demo (other demo ≈ 0). The effect is largest late in the episode and at low diffusion noise.
* **D2 in the strong sense is refuted on Combination.** The current frames do not give away the goal, so a reader can be used.
* **P-d meets the "co-cause" branch.** Δ(other scene) = 0.11 % < 2 % at 2600 compressed steps, so the compressed schedule is a co-cause and 3.2(v) is mandatory.
* **Important for every 2600-step smoke:** BPP's LR scheduler is built from `len(train_dataloader) × num_epochs` and ignores `max_train_steps`. At world size 1 that is 115 k steps with a 5 % warmup (5.8 k steps). **All 2600-step smokes (v7.2 S1/S2 and P-d) ran entirely inside LR warmup**, at most ≈ 45 % of the peak LR.
* **KSP7 v7.2 reads nothing goal-specific.** |Δ| < 0.05 % in all conditions; this is the same as P-d.

## P-b — forced one-hot windows (KSP7 v7.2 smokes)
`_window_source` is monkeypatched to return a one-hot w = w̃ on each kept key and on DONE, with the next window shifted by one (`_shifted_window`).

| | S2 | S1 |
|---|---|---|
| kept keys K (mean) / n | 1.98 / 9.4 | 9.4 / 9.4 |
| spread (max−min)/mean of L_diff over forced windows, all | **31.8 % (31.4, 32.3)** | **6.0 % (5.96, 6.13)** |
| spread, early / late | 29.5 % / 33.4 % | 6.2 % / 5.9 % |
| true-window loss vs best forced window | +1.6 % | +0.4 % |
| early queries: argmin forced window = DONE | **74 %** | **78 %** |
| early queries: argmin = key with the nearest post frame after t/T | 37 % (nearest is DONE in 42 %) | 3.5 % |
| posterior argmax on training batches = DONE | **100 %** | **100 %** |

**Reading.**
* The criterion "spread < 1 % → ignoring confirmed" is **not met**: the forced window does change the loss.
* But P-a shows that no prompt *content* is used. The forced window also changes the progress token (`interp_table(E, expected rank)`), the ego token (S2) and the intent tokens. The spread is therefore most likely the ordinal / progress channel, not key content.
* The best forced window for early queries is DONE in about ¾ of cases, matching the posterior choosing DONE everywhere. DONE is the preferred "read nothing" state (D1).
* A useful v7.3 re-check would be P-b with the progress and ego tokens held fixed. **Not done here: needs a method-side decision on what to hold fixed.**

## P-c — IRLS weight maps (KSP7 v7.2 S2 smoke)
39 600 (current, kept key) pairs over 200 batches; 7×7 grid, row 0 = top of the model input. Figure `K7_P1b/pc_S2.png`.

| | agentview | wrist (eye_in_hand) |
|---|---|---|
| weight share, bottom-centre 3×3 | 0.20 | **0.46** (single cell (6,3) = **0.24**) |
| weight share, bottom two rows | 0.34 | 0.50 |
| θ scale mean (p05–p95) | 0.925 (0.904–0.945) | 0.976 (0.937–0.995) |
| θ rotation mean (deg) | 1.07 | 0.04 |
| θ translation (tx, ty) mean | (−0.005, 0.009) | (0.001, −0.003) |
| mean |Δ| (cell displacement) | 0.1–0.8, largest at the right/top edges | 0.4–1.1, large everywhere except the centre |

**Reading.**
* **D3 is confirmed.** The wrist fit concentrates on the bottom-centre cells (the gripper fingers), so θ ≈ identity and all motion is assigned to objects.
* The wrist displacement field is large and converging, i.e. poor association; see the overlays.
* The agentview θ shows a nearly constant scale 0.93. This is consistent with the "fit locked by the Tikhonov prior" finding in v7.3.

## BPP R1 Combination clean baseline (needed for P2; independent of KSP7)
`eval_run.py --policy-kind bpp`, R1 `latest.ckpt` `768fd270…`, 50 inits × 10 held-out tasks, seed 2. Single GPU, shared with other users' jobs.

| prompt time domain | success | 95 % CI |
|---|---|---|
| `r0_native` | **321/500 = 64.2 %** | 60.8–67.6 |
| `r1_post_action` | **316/500 = 63.2 %** | 59.8–66.6 |

The formal R1 eval of the same checkpoint (`evaluate_formal_bpp.py`, a different runner and seeding) gave 60.6 %. Per the
P0 decision the higher one (64.2 %) is the paired baseline. Outputs: `runs/k7_r1_comb_clean50_{r0_native,r1_post_action}`.

## Other notes
* **Combination prompt oracle** (`runs/k7_oracle_comb.json`) needs `--asset-marker /chiliocosm/assets/`: the demos'
  MuJoCo XML references the original author's asset paths.
* **GPU-hours** ≈ 3.5:
  * probes ≈ 1.2 h;
  * P-d training 1.1 h (1.18 s/step, on a card shared with another user's job);
  * R1 evals ≈ 1.2 h.
* **Artifacts:**
  * results `K7_P1b/*.json`, `pc_S2.png`;
  * server `/data/guanchenhao/ts_bpp/k7/p1b/` (incl. per-sample `.npz`);
  * P-d checkpoint `runs/k7_pd_bpp_smoke_comb/checkpoints/latest.ckpt` (`e070b35f…`; its training state and top-k checkpoint were deleted).
* Phase 1c (v7.3) is running separately; it will be reported in `K7_P1c_v73_smoke.md`.
