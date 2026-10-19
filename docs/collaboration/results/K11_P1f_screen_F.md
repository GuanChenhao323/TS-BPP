# K11 Phase 1f — Screen F (ksp11_chain, corr frozen): F448 stopped, F224 running — early slow-path reading

Executor (Opus), 2026-10-19 12:20 PDT.

**F448 (`runs/k111_screen_F`, 1010 g0–7, corr_input 448, code 0500160): stopped 12:05 PDT for the v11.1b hand-off
(Fable cb31d17)** at epoch 0 step 1205 / 3266 (1.59 s/it); no checkpoint existed yet (first save at the end of epoch 0), so
only the train logs / config are kept. No evals. 1010 is free.

**F224 (`runs/k111_screen_F224`, 0414 g0–7, corr_input 224, code 748943d, `--name V111F`): running**, ws8 × 100, stop
after epoch 2, 1.18 s/it (F448 1.59) → ≈ 64 min / epoch, both epochs done ≈ 13:40 PDT, then the evals (clean, P2, pause_long,
D2b farthest / nearest). Some cards also carried my last relational / plate eval workers (≤ 4 GB) for the first ~25 min.

## Early reading (train log rank 0, mean of 20 logged rows; flag before the screen ends)

| kind | κ steps 1–191 | κ steps 1051–1241 | H (last) | g (start → now) |
|---|---|---|---|---|
| grasp | 0.085 | 0.078 | 0.57 | 0.119 → 0.110 |
| release | 0.107 | 0.106 | 0.50 | 0.119 → 0.120 |
| transit_start | 0.069 | 0.069 | 0.59 | 0.119 → 0.113 |
| transit_end | 0.096 | 0.102 | 0.52 | 0.119 → 0.117 |
| **random** | **0.097** | **0.093** | **0.92** | 0.119 → 0.113 |

l_diff 0.46 → 0.031 (the U-Net trains normally).

1. **κ does not move with training** (corr frozen; the zero-residual matcher has not changed the argmax mass) and the
   **event kinds' κ is 0.73–1.14 × the random kind's** — the alive rule's "κ events ≥ 3 × random" cannot be met by this
   path as it stands: my guess is that with the fixed τ 0.05 dual softmax κ is set mostly by τ — the random kind's uniform-ω softmax peaks
   about as high. **H separates the kinds** (events 0.50–0.59 vs random 0.92, i.e. the event correspondences are
   concentrated, the random ones flat), so if the rule is meant as "the event correspondences are sharp and the random
   ones are not", H (or κ / κ_uniform-of-the-same-frame) would express it; κ as logged does not. Your call — I apply the
   rule as written when clean is in.
2. **The candidate gates have not opened**: g ≈ σ(−2) = 0.119 for every kind after 1 240 steps (grasp drifts down to
   0.110). Under zero_weight the gate's last layer is the first to get gradient, so this is the gate saying "no gain from
   the slow path yet" (same as V11zw, where g → 0). Epoch 0 is 38 % done; I'll post g / κ / H again at the end of epoch 1.

## Status of your 90a2a23 items (13:25 PDT)
* **4b knockout: done** — `--ksp11-knockout {none,Z,R,both}` (88454ea, EXEC-FIX, additive; test
  `test_knockout_zeroes_only_the_requested_slots`). Will run clean with `R` (and `both`) on F224's epoch-2 EMA and on A.
* **4a reference: the V11 tanh ws8 epoch-2 EMA no longer exists** — `runs/k11_chain` (tanh, sha 4e8fdc…) was renamed
  `k11_chain_tanhgate` and deleted in this morning's user-approved storage cleanup (superseded v11.0 runs). I am running
  the substitute now: **V11zw epoch-2 EMA** (`k11_chain_zw_dinov2/checkpoints/epoch_0002_ema.ckpt`, sha a593d5…, the
  V11zw row: clean 52.6; ws8, zero-weight gates with g → 0 = also the fast path at ws8; DINOv2, v11.0 code `BPP_cvpr_k11`
  as its earlier evals), relocation 3 / 5 cm in the D2c protocol (independent mode, seed 2, 50 inits) on 1010 g0 / g1 →
  `$AUD/k11_P1/V11zw_reloc/`. If you want the tanh reference itself it has to be retrained (ws8 × 100, 2 ep ≈ 3 h).
* Alive rule updated on my side (clean ≥ 57.2 AND H_event ≤ 0.7 · H_random). F224: H_event / H_random = 0.54–0.65 so far.
* Waiting for v11.1b; then tests, `event_rule_stats` → K11_P0c_events.md, the aux smoke, Screen A on 1010 (with
  `--ksp11-labels` p_hit, relocation 3 / 5 cm, knockout R), D3″ on a spare GPU; plate renders after that.
