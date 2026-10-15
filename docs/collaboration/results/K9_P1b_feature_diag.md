# K9 P1b: feature-level diagnostics before the Stage 0 re-run (v9.1 pre-check)

SSH executor, 2026-10-15 21:31–21:36 UTC, 0414 GPU 0. Script `tools/ksp9/checks/k9_feature_diag.py` (this commit),
code `cvpr27-dev` 14fb8c3. Output `/data/guanchenhao/ts_bpp/audit/k9_diag/` (per-demo tables `demos_<suite>.json`,
summary `k9_feature_diag.json`, plots); summary + plots also in `results/K9_P1b/`.

## Headline

**Both checks FAIL on both suites.**
* **Check 1**: with the frozen R1 ViT, the teacher event boundaries are **not** where the masked world features change
  most: recall@K_teacher of the largest changes is 0.40–0.49 (masked) — at or BELOW chance (random ranking 0.55–0.57) —
  and the boundary / elsewhere change ratio is 0.85–1.08 (required ≥ 2). The opposite ranking (the K_teacher SMALLEST
  changes, reference column) recalls 0.61–0.78: teacher boundaries sit at LOW-change chunks (the arm slowing / at rest
  around grasp and release), while the largest changes are the transport motions between events. Unmasked and wrist
  features behave the same way.
* **Check 2**: the variance-normalised reconstruction prefers *any* segmentation with the teacher's number of boundaries
  over K = 2 (teacher −58 % Chain, −40 % Combination vs K = 2, so the 30 % criterion holds), but it does **not** prefer
  the teacher boundaries: uniform segmentation reconstructs better than the teacher on average (Chain 0.192 vs 0.210,
  Combination 0.249 vs 0.366; teacher < uniform in only 42 % / 3 % of demos), random ≈ teacher on Chain and better on
  Combination (teacher < random in 75 % / 10 % of demos).

Interpretation is left to Fable / Opus (no action taken).

## Setup

* World vectors: the frozen CLIP ViT-B/16 of the BPP R1 Chain checkpoint (`runs/bpp_r1_chain311_7epochs_seed0_20261001/
  checkpoints/latest.ckpt`, EMA weights; all 302 ViT tensors loaded into the ViT of the Stage 0 run so the
  canonical_256 image path, eval transform and token layout are the ones v9 uses — strict key match checked). Masked
  agentview: canonical_256 mask flipped to the loader orientation, dilated 7 px, fill = the run config (`unmasked_mean`,
  FABLE-REVIEW default; the task text says "mean-color fill"). Patch tokens (prefix dropped) → (a) mean-pooled 768-d,
  (b) 14 × 14 × 768 grid. No trainable projection.
* Demos: 20 training tasks per suite (random, seed 0, demo 0 of the R1 training role) + the 10 held-out tasks × 2 demos
  = 40 demos per suite. Chunks of 20 steps at the BPP chunk starts (`chunk_identity`). Every demo has teacher
  boundaries (Chain mean 3.15, Combination 2.00 per demo; ksp7.world teacher via `ksp9.diagnostics.teacher_boundary_chunks`
  on the k8_world sidecar, as in `k9_gate_a.py`). Mean chunks per demo: Chain 14.9, Combination 9.8.
* Change index i (chunk i → i + 1) is aligned with boundary b = i + 1; tolerance ±1 chunk.

## Check 1 — events in the frozen features (all 40 demos per suite; mean ± std over demos)

| features | change | Chain recall@K | Chain low-K | Chain chance | Chain ratio | Comb. recall@K | Comb. low-K | Comb. chance | Comb. ratio |
|---|---|---|---|---|---|---|---|---|---|
| masked agentview | d_pool | 0.485 ± 0.18 | 0.610 | 0.567 | 1.08 | 0.475 ± 0.30 | 0.700 | 0.545 | 0.96 |
| masked agentview | d_patch | 0.467 ± 0.17 | 0.633 | 0.567 | 0.97 | 0.425 ± 0.31 | 0.713 | 0.545 | 0.85 |
| masked agentview | d_top8 | 0.492 ± 0.18 | 0.677 | 0.567 | 0.94 | 0.400 ± 0.32 | 0.775 | 0.545 | 0.87 |
| unmasked agentview | d_pool | 0.529 ± 0.20 | 0.706 | 0.567 | 0.91 | 0.475 ± 0.25 | 0.700 | 0.545 | 0.96 |
| unmasked agentview | d_patch | 0.537 ± 0.20 | 0.733 | 0.567 | 0.91 | 0.425 ± 0.26 | 0.725 | 0.545 | 0.82 |
| unmasked agentview | d_top8 | 0.402 ± 0.23 | 0.754 | 0.567 | 0.92 | 0.300 ± 0.33 | 0.762 | 0.545 | 0.84 |
| wrist | d_pool | 0.471 ± 0.27 | 0.515 | 0.567 | 0.98 | 0.475 ± 0.22 | 0.675 | 0.545 | 0.90 |
| wrist | d_patch | 0.377 ± 0.24 | 0.556 | 0.567 | 0.99 | 0.375 ± 0.22 | 0.675 | 0.545 | 0.88 |
| wrist | d_top8 | 0.454 ± 0.23 | 0.573 | 0.567 | 0.99 | 0.400 ± 0.28 | 0.713 | 0.545 | 0.96 |

recall@K = the requested metric (largest K_teacher changes); low-K = the smallest K_teacher changes (reference);
chance = mean over 200 random rankings; ratio = median(d at teacher boundaries) / median(d elsewhere), median over
demos. Training vs held-out tasks agree (Chain masked d_pool 0.492 / 0.479; Combination 0.600 / 0.350; full split
tables in `k9_feature_diag.json`). Pass rule (masked recall ≥ 0.6 and ratio ≥ 2 for one type): **fail** on both suites.

Plots `K9_P1b/feature_curves_{chain,combination}.png`: 8 demos each, curves normalised to their max, vertical lines =
teacher boundaries; the boundaries mostly fall in troughs of the masked / unmasked change curves.

## Check 2 — reconstruction landscape (masked features, hard memberships, last gate forced; mean ± std over demos)

| suite | space | K = 2 | teacher | uniform (same K) | random (same K, 5 draws) | teacher vs K = 2 | teacher < uniform | teacher < random |
|---|---|---|---|---|---|---|---|---|
| Chain | pooled 768 | 0.502 ± 0.16 | 0.210 ± 0.10 | 0.192 ± 0.07 | 0.220 ± 0.07 | −58 % | 42 % of demos | 75 % |
| Chain | patch 14×14×768 | 0.718 ± 0.09 | 0.319 ± 0.08 | 0.272 ± 0.06 | 0.324 ± 0.07 | −56 % | 12 % | 60 % |
| Combination | pooled 768 | 0.605 ± 0.16 | 0.366 ± 0.09 | 0.249 ± 0.07 | 0.302 ± 0.08 | −40 % | 3 % | 10 % |
| Combination | patch 14×14×768 | 0.661 ± 0.09 | 0.418 ± 0.09 | 0.292 ± 0.07 | 0.343 ± 0.07 | −37 % | 3 % | 10 % |

L_rec = `ksp9.events.recon_loss(..., normalize='variance')` with `descriptors` (mode and τ_s of the run config) on the
hard segmentation; the patch space is the flattened grid (no PCA: ≤ ~25 chunks per demo, so PCA-64 would keep all
variance anyway). Pass rule (teacher ≤ 0.7 × K = 2 AND below uniform and random): the 30 % reduction holds on both suites,
the ordering against uniform / random does not → **fail**.

## Notes / deviations
* Fill: the run config's `unmasked_mean` (per-image mean of the pixels outside the dilated mask), not the spec's literal
  image mean; dilation 7 px at 256 as in training.
* One R1 checkpoint (Chain) supplies the ViT for both suites ("any R1 ckpt").
* Two reference columns were added beyond the request (low-K recall, chance recall) to make the recall numbers
  interpretable; they do not change the pass rule.
