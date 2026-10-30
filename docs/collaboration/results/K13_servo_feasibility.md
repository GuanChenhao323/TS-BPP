# K13 v13 servo feasibility study (executor, 2026-10-30)

Runbook e9eb0de / eefd16f. Tool `tools/ksp11/servo_feasibility.py` (code `BPP_cvpr_k13` = cvpr27-v11 @ 3c6acd7), CPU, 0414.
`--labels-root $AUD/k11_labels/chain_train --canonical-root /data/guanchenhao/ts_bpp/data/canonical --save-steps` (H 16, stride 2,
task split 0.2 seed 0, grip_thr 0.06). Smoke first (`--max-demos 300`, rc 0); server h5py test `test_servo_feasibility.py` 12 passed.
Output: `$AUD/k13_servo_feas/` (json, steps npz, 2 pngs; copies in `results/data/k13_servo_feas/`).

## Data
- 6 187 / 6 220 demos used (33 skipped: `no_kept_step`); 645 828 steps (train 512 130 from 248 tasks; held-out 133 698 from 62 tasks).
- Skipped steps: `open_no_next_grasp` 55 686, `closed_no_hold` 25 068, `ee_not_visible` 128; `object_unknown` / `key_not_visible` / `nan_position` 0.
- Held-out: closed_frac 0.506; distance to the next key state p10 / p50 / p90 = 5.8 / 17.7 / 30.6 cm; bins <5 cm 8.5 %, 5–10 cm 14.5 %, >10 cm 77.0 %.
- **`in_hold_open_frac` = 3.6 % (train) / 4.6 % (held-out)** — below 10 %: the 0.06 m raw-width threshold does not need raising.

## Held-out results (oracle key state and correspondence)

| model | R² all | **R² xy** | cos open | **cos closed** |
|---|---|---|---|---|
| zero | −0.056 | −0.016 | — | — |
| ridge_pix | 0.252 | 0.333 | 0.417 | 0.729 |
| ridge_phase_pix | 0.286 | 0.352 | 0.453 | 0.733 |
| ridge_phase_world | 0.375 | 0.452 | 0.605 | 0.816 |
| **mlp_pix** | 0.390 | **0.491** | 0.573 | **0.744** |
| mlp_world | 0.490 | 0.602 | 0.691 | 0.814 |
| mlp_world_xy | 0.429 | 0.563 | 0.655 | 0.830 |

R² xy by phase: mlp_pix open 0.452 / closed 0.534; mlp_world open 0.549 / closed 0.665.

**Cosine by phase × distance (mlp_pix vs mlp_world):**

| phase | <5 cm | 5–10 cm | >10 cm |
|---|---|---|---|
| open | 0.267 vs 0.318 | 0.288 vs 0.539 | 0.648 vs 0.752 |
| closed | 0.130 vs 0.103 | 0.452 vs 0.557 | 0.811 vs 0.881 |

**Oblique-camera cost (mlp):** world − pix R² xy +0.111, cos +0.094; world_xy − pix R² xy +0.072, cos +0.084.

## Reading against the runbook rule
- mlp_pix R² xy = **0.491**, just under the 0.5 bar.
- Closed-phase cosine = **0.744**, which passes ≥ 0.6.
- So the premise holds on the cosine but is marginal on R². The direction signal is strong far from the key state (>10 cm: 0.65 / 0.81) and weak near it (<5 cm: 0.27 / 0.13), which is where relocation errors are corrected. The screen runs as planned.
