# K9 P1c: plateau diagnostics (v9.2 pre-check)

SSH executor, 2026-10-15 22:43–22:56 UTC, 0414 GPU 6 (GPUs 0–5 run the Chain M0_tempo baseline). Script
`tools/ksp9/checks/k9_plateau_diag.py` (this commit), code `cvpr27-dev` 02c707c. Output
`/data/guanchenhao/ts_bpp/audit/k9_plateau/` (per-demo tables `plateau_demos_<suite>.json`, summary
`k9_plateau_diag.json`, plots, example renders); summary + plots in `results/K9_P1c/`. No method code changed.

## Headline

**The robot-invisible world image (c) behaves exactly like the plateau model; the masked (a) and unmasked (b) images do not.**
* (c): static-phase |Δw| ≈ 1e-4 (the render is deterministic, nothing moves), changing-phase |Δw| ≈ 1.1–1.3 →
  change/static ≈ 4 000×. The plain detector (|Δw| < 2σ₀, runs ≥ 1) finds plateau edges at the teacher boundaries:
  **edge recall 0.935 / 0.859, precision 0.858 / 0.825** (Chain / Combination). Plateau reconstruction prefers the
  teacher segmentation over uniform / random by **89 % / 99 %** (teacher better in 97–100 % of the demos).
* (a) masked and (b) unmasked: change/static ≈ 0.86–1.15 (no separation at all); edge recall 0.10–0.41; plateau
  reconstruction does not prefer the teacher (a: −44 % Chain, +13 % Combination; b: +4 % / −15 %).
* Gate "(c) K_detected median = K_teacher median": depends on how K_teacher is counted (details below) — with the
  teacher boundaries as grasp / release pairs, **K_teacher = 3 / 2 and K_detected = 3 / 2** (per-demo exact match 68 % /
  87 %); with the sidecar 1 cm motion phases, K_teacher = 2 / 1 (the final plateau is missing because the demos end
  while the placed object is still settling: last interval "changing" in 78 % / 97 % of demos).

Pass status (report only): (c) edge recall ≥ 0.8 **yes** (both suites); plateau reconstruction teacher better than
uniform and random by ≥ 30 % **yes** (both); K medians equal **yes with the teacher-pair count, no with the sidecar
1 cm phases** (the script's built-in flag uses the sidecar count and says False).

## Setup

* Same 40 + 40 demos (20 training tasks + 10 held-out × 2 per suite; Combination has 39: one demo was dropped by the
  script's filter, i.e. fewer than 6 chunks or no sidecar entry), same frozen CLIP ViT-B/16 (BPP R1 Chain checkpoint weights, 302 tensors) and image path as P1b.
* (a) canonical_256 rgb, robot masked (loader orientation, dilated 7 px, run-config fill `unmasked_mean`);
  (b) canonical_256 rgb unmasked; (c) the stored MuJoCo state (frame t ← states[t+1], data256 path) rendered at 256 with
  every robot0_* / gripper0_* geom set to rgba alpha 0 (the static mount stays), area-resized to the loader's 224 px,
  rendered for these demos only (example strips `invisible_<suite>_*.png`: top robot-visible, bottom invisible).
  Alignment check: the robot-VISIBLE render of the same frames vs the dataset image: PSNR 35.2 / 35.8 dB (the
  data256 renderer difference), i.e. same frames and orientation.
* Pooled 768-d patch-token mean; |Δw| between consecutive chunk starts (20 steps).
* Phases: an interval is CHANGING if any object moved ≥ 1 cm (or an articulation joint ≥ 0.01) in it, from the
  object-state sidecar (the source of the ksp7.world teacher).
* σ₀ = median |Δw| of the first 2 and last 2 intervals, as specified. Caveat: the LAST interval is a changing one in
  78 % (Chain) / 97 % (Combination) of the demos (the demo ends right after the release), so σ₀ is inflated by motion:
  for (c) σ₀ ≈ 0.38–0.40 while the true static |Δw| is ≈ 1e-4. Static/σ₀ ≈ 0 for (c) therefore means "static is
  flat", not a calibration. The 2σ₀ threshold (≈ 0.8) still separates most changing intervals (median 1.1–1.3).

## 1–2. Phase statistics (medians over demos)

| suite | image | σ₀ | static |Δw| | changing |Δw| | changing / static | static / σ₀ |
|---|---|---|---|---|---|---|
| Chain | (a) masked | 1.40 | 1.51 | 1.57 | 0.98 | 1.15 |
| Chain | (b) unmasked | 3.49 | 3.91 | 3.90 | 1.00 | 1.16 |
| Chain | (c) invisible | 0.40 | 0.0001 | 1.32 | 3 860 | 0.000 |
| Combination | (a) masked | 1.28 | 1.35 | 1.52 | 1.15 | 0.99 |
| Combination | (b) unmasked | 3.97 | 4.52 | 3.61 | 0.86 | 1.12 |
| Combination | (c) invisible | 0.38 | 0.0002 | 1.06 | 3 816 | 0.000 |

## 3. Plateau detector (static iff |Δw| < 2σ₀)

| suite | image | runs ≥ 1: K_det median (hist) | edge recall | edge precision | runs ≥ 2: K_det median | recall | precision |
|---|---|---|---|---|---|---|---|
| Chain | (a) | 2 ({1:15, 2:12, 3:5, 4:6, 5:1, 6:1}) | 0.344 | 0.687 | 1 | 0.338 | 0.765 |
| Chain | (b) | 1 ({1:23, 2:7, 3:8, 4:2}) | 0.204 | 0.755 | 1 | 0.196 | 0.716 |
| Chain | (c) | **3** ({2:7, 3:27, 4:6}) | **0.935** | **0.858** | 2 | 0.640 | 0.858 |
| Combination | (a) | 1 ({1:26, 2:10, 3:3}) | 0.154 | 0.436 | 1 | 0.103 | 0.308 |
| Combination | (b) | 1 ({1:30, 2:5, 3:3, 4:1}) | 0.154 | 0.621 | 1 | 0.115 | 0.591 |
| Combination | (c) | **2** ({1:4, 2:34, 3:1}) | **0.859** | **0.825** | 1 | 0.487 | 0.908 |

Edges = both ends of every detected plateau (a plateau ending = the world starts changing, e.g. an object lifted; a
plateau starting = it stops, e.g. an object placed), the demo's own first / last chunk excluded; matched to the
ksp7.world teacher boundaries (±1 chunk). Training and held-out tasks agree for (c): Chain recall 0.950 / 0.921,
Combination 0.868 / 0.850.

K_teacher: teacher boundaries per demo Chain {2: 12, 3: 10, 4: 18}, Combination {2: 39} → plateaus implied by
grasp / release pairs (⌈n_b / 2⌉ + 1): Chain median 3 ({2: 12, 3: 28}), Combination 2 (all) — equal to the (c)
K_detected medians; per-demo exact match 68 % / 87 %. Sidecar-phase plateaus (1 cm): Chain median 2 ({1: 8, 2: 25,
3: 7}), Combination 1 ({1: 38, 2: 1}) — undercounts the final plateau (see σ₀ caveat).

## 4. Plateau reconstruction (static chunks by their plateau mean, changing chunks ignored; residual / total variance)

| suite | image | teacher | uniform (same K, lengths) | random (5 draws) | teacher vs uniform | teacher vs random | teacher < uniform / random |
|---|---|---|---|---|---|---|---|
| Chain | (a) | 0.512 | 0.356 | 0.402 | −44 % | −27 % | 28 % / 20 % of demos |
| Chain | (b) | 0.500 | 0.522 | 0.557 | +4 % | +10 % | 60 % / 65 % |
| Chain | (c) | **0.040** | 0.353 | 0.354 | **+89 %** | **+89 %** | 97 % / 100 % |
| Combination | (a) | 0.563 | 0.646 | 0.657 | +13 % | +14 % | 56 % / 56 % |
| Combination | (b) | 0.745 | 0.646 | 0.629 | −15 % | −19 % | 36 % / 41 % |
| Combination | (c) | **0.010** | 0.779 | 0.718 | **+99 %** | **+99 %** | 100 % / 100 % |

Teacher plateaus here are the sidecar-phase static runs (the counting caveat above applies; uniform / random use the
same number and lengths of plateaus).

## Notes
* `k9_feature_diag.load_encoder` now instantiates the model from the run's config and loads only the R1 ViT weights
  (the v9.1 code changed the ksp9 head layout, so the v9.0 Stage 0 heads no longer load strictly; the diagnostics never
  used them). P1b results are unaffected.
* (c) is a simulator-only image; the static noise in (c) is ~0 because rendering is deterministic — a real camera will
  have a nonzero floor, which the calibration on clean static frames must measure.
