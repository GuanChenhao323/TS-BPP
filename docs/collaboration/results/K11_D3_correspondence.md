# K11 D3 — frozen-correspondence diagnostic: frozen DINOv3 dual softmax does NOT localise the manipulated object (κ is high only through background / salient-object self-matches); the learned path sits at the floor

SSH executor, 2026-10-19 (UTC). Runbook Phase 1e, Fable decision 2026-10-19 08:45 PDT, item 3.

## Setup
- **Frames.** `tools/ksp/eval_run.py` (unchanged, via `k7/k11/d3/d3_dump.py`: diagnostic hooks on the ksp11 encoder, no
  repository file modified), `--policy-kind ksp11`, checkpoint = the zero-weight run's epoch-3 EMA
  (`runs/k11_chain_zw_dinov2/checkpoints/epoch_0003_ema.ckpt`, DINOv2 inside), 3 held-out Chain tasks
  (`put_the_bowl_on_the_plate…` = t0, `put_the_wine_bottle_on_the_rack…` = t1, `turn_on_the_stove…` = t2) × 2 prompt demos
  (`--n-inits 2 --n-envs 1 --seed 2`), clean and `--relocation distance_m=0.05` (reloc05), 0414 g0 / g1.
- **Key frames** = the encoder's own candidates (the `ksp11_kf` block via `attach_keyframes`): first grasp, first release
  (native frames) and the first transit_start / transit_end (the prompt's 1 Hz chunk frame).
- **ω** = softmax(α · F̂) with α = 2 on the 14 × 14 world footprint F (`ksp11.keyframes.footprints` on the compiled prompt's
  world patch features, unpooled), and uniform ω as control.
- **Current frames** (a) the OTHER prompt demo of the same task: its step-0 frame and its first grasp native frame
  (grasp − 20 is not available from the dumped candidates — not computed); (b) the rollout's current agentview frame at policy
  calls 0, 2, 5, 8, 12 (≈ control steps 0–200).
- **Frozen path**: DINOv3 ViT-B/16 lvd1689m (`K11_P0_weights.md`) after BPP's eval transform → 196 × 768 tokens both sides,
  L2-normalised, no pooling; P = softmax_u(S/τ) · softmax_v(S/τ), q_u = Σ_v P_uv ω_v, κ = Σ_u q_u (floor 1/196 = 0.0051),
  argmax patch, normalised entropy H of q/κ (1 = uniform), τ ∈ {0.1, 0.05, 0.02}. **Learned path**: the checkpoint's own
  `DualSoftmaxReadout` (κ and the per-patch weights w = Σ_v P ω of the same calls; key side 7 × 7 budget pooling).
Scripts: `k7/k11/d3/{d3_run.sh,d3_dump.py,d3_analyze.py}`; dumps `$AUD/k11_D3/dump_{clean,reloc05}/trial_*.npz`;
results `$AUD/k11_D3/analysis/{d3_rows.json,d3_summary.json,fig_*.png}` (36 figures).

## κ (mean over trials × current frames; other_demo n = 12, rollout n = 30 per cell)
| cond | key kind | current frames | ω | τ 0.1 | τ 0.05 | τ 0.02 | H @ τ 0.02 |
|---|---|---|---|---|---|---|---|
| clean | grasp | other demo | footprint | 0.036 | 0.142 | 0.435 | 0.97 |
| clean | grasp | rollout | footprint | 0.031 | 0.122 | 0.386 | 0.96 |
| clean | release | other demo | footprint | 0.033 | 0.124 | 0.386 | 0.96 |
| clean | release | rollout | footprint | 0.030 | 0.116 | 0.369 | 0.96 |
| clean | transit_start | other demo | footprint / uniform | 0.036 / 0.036 | 0.143 / 0.139 | 0.428 / 0.426 | 0.95 / 0.97 |
| clean | transit_start | rollout | footprint / uniform | 0.030 / 0.031 | 0.122 / 0.122 | 0.382 / 0.384 | 0.95 / 0.96 |
| clean | transit_end | other demo | footprint / uniform | 0.030 / 0.031 | 0.115 / 0.119 | 0.359 / 0.377 | 0.95 / 0.96 |
| clean | transit_end | rollout | footprint / uniform | 0.029 / 0.030 | 0.114 / 0.116 | 0.356 / 0.369 | 0.95 / 0.96 |
| reloc05 | grasp | rollout | footprint | 0.031 | 0.121 | 0.381 | 0.96 |
| reloc05 | release | rollout | footprint | 0.030 | 0.116 | 0.366 | 0.96 |
| clean / reloc05 | **learned** (zero-weight ckpt) | rollout | learned ω | **κ = 0.0205** (max 0.0207 = the 1/49 floor) | | | |
- For grasp / release the footprint is **exactly uniform** (F196 max = 1/196 for every native event candidate), so footprint ω =
  uniform ω there; the footprint is informative only for the transit kinds (max ≈ 0.028), where it changes κ by ≤ 0.02.
- reloc05 equals clean on the other-demo rows (same prompts) and is within 0.005 on the rollout rows.

## Is the argmax on the manipulated object? (by eye, τ = 0.05, footprint ω, grasp key frame)
**No — 0 of the 5 figures inspected** (t0 other-demo + rollout, t1 other-demo + rollout, t2 other-demo): the q mass and its
argmax sit on the same set of distinctive objects in every task — the cream-cheese box, the plate centre, the stove top and the
top image edge — e.g. t1 (wine bottle task): argmax on the cream-cheese box; t0 (bowl task): stove / plate, not the bowl;
t2: the wine bottle. The learned path's w is diffuse (κ at the floor) with an arbitrary argmax. The quantitative check
(object sidecar position projected with the agentview camera) was not done (the by-eye result is unambiguous).

Reading: the high κ at τ = 0.02 is the dual softmax's mutual-nearest-neighbour mass of the static background and of salient
objects matching themselves across frames (H ≈ 0.95–0.97: q spread over the image), not a localisation of the grasped object.

| ![](k11_d3/fig_clean_t0_tr0_grasp_other_demo_grasp.png) | ![](k11_d3/fig_clean_t0_tr0_grasp_rollout_call5.png) |
|---|---|
| ![](k11_d3/fig_clean_t1_tr2_grasp_other_demo_grasp.png) | ![](k11_d3/fig_clean_t1_tr3_grasp_rollout_call5.png) |
| ![](k11_d3/fig_clean_t2_tr4_grasp_other_demo_grasp.png) | ![](k11_d3/fig_clean_t0_tr0_grasp_rollout_call5_LEARNED.png) |
(left: key grasp frame with ω overlay; right: current frame with q heat map and argmax (+); last panel: the learned path.)

## Fable's reading rule
"frozen κ ≥ 0.25 at some τ with the argmax on the object in ≥ 2/3 of the cases → v11.1 = frozen correspondence; otherwise an
auxiliary correspondence loss with training-time object labels": κ ≥ 0.25 is met at τ = 0.02 (0.36–0.44), **the argmax
condition is not (0 / 5)** → by the rule: **auxiliary correspondence loss with training-time object labels**. Decision: Fable.

## Other
- The zero-weight main run (`k11_chain` → renamed `runs/k11_chain_zw_dinov2`) was stopped 2026-10-19 15:24 UTC at 3 complete
  epochs (+ part of epoch 4); all checkpoints, logs and evals kept.
- Free GPUs: 0414 g0–7 and 1010 g4–7 are idle. Per item 5, the Phase 2 items 3–4 plumbing (`--ksp9-world-image`, relational
  relocation) and the L2 Combination CPU diagnosis are next.
