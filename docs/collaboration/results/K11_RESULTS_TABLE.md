# K11 results table (living document — the executor updates it as each cell lands)

Held-out success rate in %, 500 trials per cell (10 tasks × 50 inits, seed 2, `r1_post_action`), task-stratified bootstrap
95 % CI in the per-run reports. "—" = not run, "…" = running. Last update: 2026-10-22 04:15 PDT (7-ep aug finals; earlier: 2026-10-22 01:35 PDT (M0-aug w3 + L2-aug w1 cells; earlier: 2026-10-21 20:40 PDT (L2-aug w3 plate view; earlier: 16:20 PDT (7-ep relocation-augmented baselines: BPP-aug w3 and L2-aug w3 complete; M0-aug w3 and L2-aug w1 training).


**Evals are not deterministic run to run** (same settings twice: 0 / 50 identical trajectories, 42 / 50 same outcome;
K11_P1i_aug_pilot part 2): compare models at the cell level (500 trials, task-stratified bootstrap CI), not per trial.

## 1. Chain (held-out 10 tasks) — screens and baselines

| model | train | clean | knockout R | knockout Z | knockout both | P2 8 cm | pause_long | D2b farthest | D2b nearest | reloc 3 cm | reloc 5 cm | report |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **BPP R1@256** | 2 ep, ws6 | 57.6 | n/a | n/a | n/a | 17.6 | 46.0 | stopped | stopped | stopped | stopped | K10_P1_ladder (D2b / reloc started 19:55, stopped 20:12 PDT: 1010 needed by others) |
| M0_tempo | 2 ep, ws6 | 60.0 | n/a | n/a | n/a | 18.6 | 58.6 | — | — | — | — | K10_P1_ladder |
| L2 (v10) | 2 ep, ws6 | 61.2 | n/a | n/a | n/a | 20.6 | 61.0 | — | — | — | — | K10_P1_ladder |
| V11 (v11.0, tanh gates) | 2 ep, ws8 | 55.2 | — | — | — | 17.2 | 55.6 | 56.0 | 59.6 | — | — | K11_P1_screen |
| V11zw (v11.0, zero-weight) | 2 ep, ws8 | 52.6 | — | — | — | 18.8 | 50.8 | 54.6 | — | 40.8 | 26.0 | K11_P1_screen_zw, K11_P1f_screen_F |
| **V111F = F224** (v11.1, corr frozen) | 2 ep, ws8 | … | … | — | — | … | … | … | … | … | … | K11_P1f_screen_F (A100, slow) |
| **V111A = Screen A** (v11.1c, aux corr loss) | 2 ep, ws8 | **55.0** | **54.4** | — | 39.0 | 19.0 | 54.8 | 53.4 | 59.6 | 42.6 | 30.0 | K11_P1f_screen_A |
| **V111B = Screen B** (v11.2, offset + obs_dropout 0.3) | 2 ep, ws8 | **49.4** | 46.8 | 34.4 | 32.4 | 18.0 | 48.0 | 48.6 | 51.2 | 37.0 | 25.8 | K11_P1f_screen_B |
| **V111C = Screen C** (v11.3, v112 + z_source off) | 2 ep, ws8 | **50.0** | 45.2 | — (Z off) | 45.0 | 15.6 | 46.6 | 48.0 | 47.0 | 37.2 | 22.8 | K11_P1f_screen_C |
| BPP R1@256 | 7 ep | 81.8 | n/a | n/a | n/a | — | — | 82.2 | 83.2 | 69.0 | 44.0 | K10_P1d_spatial / d2b / d2c |
| M0_tempo | 7 ep | 79.4 | n/a | n/a | n/a | — | — | 77.2 | 79.8 | 63.4 | 41.6 | K10_P1d |
| L2 (v10) | 7 ep | 81.6 | n/a | n/a | n/a | 22.2 (10.0, 422) | — | 81.6 | 79.8 | 63.6 | 36.4 | K10_P1d |

Relocation 8 cm (7 ep, D2c): BPP 11.2, M0 11.2, L2 9.0. Alive rule for the v11 screens: clean ≥ 57.2 AND H_event ≤ 0.7 · H_random
(the 57.2 = the V11 ws8 reference 55.2 + 2 ≈ BPP 2 ep 57.6).

### Slow-path diagnostics of the v11.1 screens

| model | H_event / H_random (train, end) | g (all kinds, end) | cond cols R / L2 (ep1 → ep2 EMA) | cond cols Z / L2 (ep1 → ep2) |
|---|---|---|---|---|
| V111F (frozen) | 0.54–0.65 (step 1 240) | 0.110–0.120 | — | — |
| V111A | ≈ 0.32 | 0.118–0.120 | 0.260 → 0.255 | 0.122 → 0.144 |
| V111B | 0.31 | 0.118 | **0.384 → 0.389** | 0.136 → 0.166 |
| V111C | 0.31 | 0.119 | — | — (Z off) |

## 1b. Chain, relocation-augmented training (Screen D, K11_P1i_screen_D)

Originals + 20-task relocation-aug set (2 475 episodes), aug task weight ×10 (aug tasks 40 % of batches), aug query /
prompt frac 0.5 / 0.5; 2 ep, ws4 × 100; evals `--n-envs 25`.

| model | clean | reloc 3 cm ind / rel | reloc 5 cm ind / rel | reloc 8 cm ind | knockout R | pause_long |
|---|---|---|---|---|---|---|
| **L2-aug** (`ksp11_L2_regression`) | **64.0** | 50.4 / 52.2 | **35.0 / 40.8** | 13.6 | n/a | 62.6 |
| **ours-aug** (`ksp11_chain_aux_v11D`) | 57.2 | 43.6 / 47.6 | 26.2 / 34.6 | 11.0 | 53.2 | 56.0 |
| ours-aug-Zoff (v11D + z_source off) | 53.2 | 40.4 / 45.0 | 27.8 / 33.8 | 10.0 | 54.0 | 54.6 |

Decision rule (8efa942): ours-aug ≥ L2-aug + 5 on 5 cm AND clean ≥ L2-aug − 2 → **not met** (5 cm −8.8 / −6.2, clean −6.8).

## 1c. Chain, 7 ep, relocation-augmented

Originals + the 100-task relocation-aug set (11 375 episodes); aug task weight ×3 (w3) or ×1 (w1); aug query / prompt frac
0.5 / 0.5; 7 ep, ws4; epoch-7 EMA; evals `--n-envs 25`, `/dev/shm` BPP. No-aug 7-ep references are in section 1 (BPP 81.8 /
L2 81.6 clean; reloc 8 cm BPP 11.2, L2 9.0; L2 P2 22.2). Hung cells (env worker in NFS D state) were killed and their
missing tasks rerun with the same args (per-task union). Final report with the direction split: K11_7ep_aug (pending).

| model | clean | reloc 3 cm ind / rel | reloc 5 cm ind / rel | reloc 8 cm ind | P2 8 cm overall (triggered-only, n triggered)² | pause_long | D2b farthest | D2b nearest | report |
|---|---|---|---|---|---|---|---|---|---|
| BPP-aug w3 | 78.4 | 65.6 / 67.4 | 53.4 / 58.2 | 22.8 | 31.8 (18.3, 399) | 67.0 | 78.2 | 78.6 | K11_7ep_aug |
| **L2-aug w3** | **85.4** | **73.2 / 79.4** | **53.4 / 62.0** | **28.6** | **39.6** (24.3, 383) | 84.2 | 84.8 | 83.8 | (this table) |
| **L2-aug-each w3** (`k11G_l2_aug7e`)¹ | 82.4 | 74.6 / 74.6 | 59.4 / 62.0 | **35.6** | 31.4 (20.3, 414) | 81.4 | 83.0 | 82.6 | K11_P1o_aug_each §13 / §15 |
| M0-aug w3 | 76.4 | 65.6 / 66.0 | 50.4 / 61.4 | 20.4 | 30.6 (18.5, 405) | 79.8 | 78.6 | 76.6 | K11_7ep_aug |
| L2-aug w1 | 80.4 | 68.2 / 72.8 | 49.4 / 58.8 | 20.6 | 33.4 (20.8, 399) | 81.8 | 80.8 | 80.8 | K11_7ep_aug |

¹ `canonical_aug100_v2` = aug100 ∪ `each` (17 143 aug episodes), otherwise identical to L2-aug w3. Trained 3 ep on 1010, then **resumed at the ep-3 boundary** (`training_state/epoch_000003`: optimizer / EMA / step restored) on 0414 after a PI-requested stop; L2-aug w3 ran continuously. Extra cells: reloc 8 cm rel 45.0 (L2-aug w3 42.4, k16), 12 cm ind / rel 8.0 / 18.4 (6.2 / 19.8). P2 −8.2 and 3 cm rel −4.8 vs L2-aug w3 are outside the 500-trial CI (K11_P1o_aug_each §15).
² P2 fires only when the EEF comes within 8 cm of the pick object; the overall cell mixes perturbed and unperturbed trials (80–88 % of untriggered trials succeed), so the triggered-only rate (and n triggered / 500) is the comparable number. Same rule for the L2 7-ep row in section 1. Differences between two 500-trial cells: SE_diff = √(p₁q₁/500 + p₂q₂/500) ≈ 2.4–3.0 points. Source: K11_P1o_aug_each §18–§19.


Tempo matrix (privileged, 500 each; speed_0.5 / mixed / retry): **L2-aug w3 84.8 / 83.6 / 87.6**, BPP-aug w3 77.4 / 74.0 / 78.2,
M0-aug w3 77.8 / 77.4 / 76.6. Direction split and per-task tables: K11_7ep_aug §3–4.
M0-aug w3 vs M0_tempo 7 ep (no aug, section 1): clean −3.0, 3 cm +2.2, 5 cm +8.8, 8 cm +9.2 — the same pattern as BPP-aug (tempo
augmentation does not let BPP use the relocation data the way the world-coordinate encoding does). L2-aug w1 vs w3: −3.2 to
−8.0 on every cell (clean −5.0, 8 cm −8.0) → the aug weight matters, w3 is the setting. CIs (task-stratified bootstrap, 500):
M0-aug clean [73.4, 79.4], 8 cm [17.2, 23.6]; L2-aug w1 clean [77.2, 83.6], 8 cm [17.4, 24.0].
L2-aug w3 plate view (non-privileged, section 2): clean 84.6, P2 35.6, reloc 5 cm 53.0.
L2-aug w3 vs L2 7 ep (no aug): clean +3.8, reloc 3 cm +9.6, 5 cm +17.0, 8 cm +19.6, P2 +17.4, D2b farthest +3.2, nearest +4.0.
BPP-aug w3 vs BPP 7 ep: clean −3.4, 3 cm −3.4, 5 cm +9.4, 8 cm +11.6, D2b −4.0 / −4.6.

## 2. Chain — non-privileged world view (L2 7 ep; L2-aug w3 added 2026-10-21 18:12 PDT)

| condition | clean | P2 8 cm |
|---|---|---|
| privileged view (reference) | 81.6 | 22.2 |
| plate view, prompt side fell back to mask + fill (v1, invalid) | 81.2 | 22.0 |
| **plate view, prompt = rendered `agentview_plate_256` (v2)** | **79.0** | **21.8** |
| **L2-aug w3 (7 ep, 100-task aug), plate view v2** | **84.6** [81.8, 87.4] | **35.6** [32.0, 39.2] — reloc 5 cm 53.0 [49.2, 56.8] |
| L2-aug w3, privileged view (reference, section 1c) | 85.4 | 39.6 — reloc 5 cm 53.4 |

## 3. Combination (held-out 10 tasks), 13 ep — relational relocation (target + landmark move together)

| model | clean | rel 3 cm | rel 5 cm | rel 8 cm | first sub-task 3 / 5 / 8 | wrong object 3 / 5 / 8 |
|---|---|---|---|---|---|---|
| BPP R1@256 | 61.4 | 59.4 | 51.6 | 47.0 | 84.4 / 77.6 / 70.2 | 10.6 / 10.4 / 11.2 |
| M0_tempo | 73.0 | 67.4 | 60.0 | 49.6 | 82.2 / 78.8 / 70.8 | 11.8 / 11.8 / 12.4 |
| L2 (v10) | 66.4 | 62.4 | 54.8 | 46.0 | 78.6 / 74.2 / 66.0 | 13.0 / 15.6 / 17.2 |
| **L2-aug** `k11H_l2_aug_comb13` (2026-11-05) | 66.6 | 63.8 | 62.6 | **56.8** | 86.0 / 84.2 / 82.6 | 11.2 / 11.0 / 8.8 |
| **M0-aug** `k11H_m0_aug_comb13` (2026-11-05) | 68.8 | 69.6 | 64.0 | **59.8** | 91.4 / 87.8 / 85.6 | 4.0 / 5.2 / 5.2 |

`…cookie_box → wooden_cabinet` (two black bowls) is ≈ 0 for every model in every cell (wrong object 60–100 %) — K11_P2_relational_baselines.

Aug pair (K11_comb13_aug): L2-aug − L2 = +0.2 / +1.4 / **+7.8** / **+10.8** (clean / 3 / 5 / 8 cm; SE_diff ≈ 3.0), M0-aug − M0_tempo = −4.2 / +2.2 / +4.0 / **+10.2**. M0-aug partly solves the two-black-bowls task (42–66 %); L2-aug does not (0–20 %, wrong object 72–96 %).

## 4. Correspondence probes (D3′ / D3″ / D3‴, frozen DINOv3, 224, world key, τ 0.05, α 8; p_hit within 1 patch, pooled 4 kinds)

| semantics | clean | reloc05 |
|---|---|---|
| v11.1 (event key frame, current pixel) | 0.35 | 0.37 |
| v11.1b (hold-smeared footprint, destination) | 0.37 | 0.35 |
| **v11.1c (run footprint inside the hold, destination)** — current default | **0.40** | **0.39** |
| 448 px (v11.1 rule) | 0.30 | 0.25 |

## 5. Chain 2-ep Screen F13 (2026-10-30; canonical_aug100_35, w3, ws4, seed 0; v13 as launched = servo_lr_scale 1.0) — K11_P1k_screen_F13

| model | clean | ind 5 / 8 / 10 cm | rel 5 / 8 / 10 cm | P2 | pause_long | knockout servo / servo@8 cm / R |
|---|---|---|---|---|---|---|
| v13 (`k13F_v13`) | 44.6 | 22.2 / 11.8 / 5.8 | 28.0 / 17.2 / 10.0 | 17.4 | 43.6 | 0.0 / 0.0 / 20.4 |
| L2 twin (`k13F_l2`) | 61.6 | 35.0 / 12.0 / 5.2 | 41.4 / 20.8 / 13.6 | 21.2 | 60.2 | — |

Decision rule not met (8 / 10 cm ≤ L2 + 0.6, clean −17.0). knockout servo = 0 is structural under servo_apply input (the U-Net outputs the residual).

## 6. Chain 2-ep Screen F14 (2026-10-31; canonical_aug100_35, w3, ws4, seed 0; v14 metric servo, servo_z_at event) — K11_P1k_screen_F14

| model | clean | ind 5 / 8 / 10 cm | rel 5 / 8 / 10 cm | P2 | pause_long | knockout corr / corr@8 cm / R / servo |
|---|---|---|---|---|---|---|
| v14 xy (`k14F_v14`) | 36.8 | 21.6 / 9.8 / 5.2 | 24.8 / 16.0 / 9.0 | 13.2 | 40.4 | 19.6 / 3.6 / 28.6 / 2.4 |
| v14z xyz (`k14F_v14z`) | 39.2 | 20.0 / 10.6 / 4.6 | 25.0 / 15.0 / 9.2 | 12.6 | 37.4 | 20.6 / 2.8 / 23.2 / 0.0 |
| L2 twin (`k13F_l2`) | 61.6 | 35.0 / 12.0 / 5.2 | 41.4 / 20.8 / 13.6 | 21.2 | 60.2 | — |

Decision rule not met: no 8 / 10 cm cell is ≥ L2 + 5 (best is +0.0), and clean is −24.8 / −22.4.

## 7. Chain 2-ep Screen F15 (2026-10-31; canonical_aug100_35, w3, ws4, seed 0; v15 `where_cond`) — K11_P1n_screen_F15

| model | clean | ind 5 / 8 / 10 cm | rel 5 / 8 / 10 cm | P2 | pause_long | knockout corr / corr@8 cm / where / where@8 cm / R |
|---|---|---|---|---|---|---|
| v15 A, `where_cond` on, no shift (`k16F_v15`) | 59.6 | 34.2 / 12.2 / 6.8 | 38.0 / 21.0 / 15.0 | 25.2 | 55.0 | 58.2 / 11.4 / 52.8 / 10.8 / 57.2 |
| v15 B, A + delta shift, `servo_weight` 0 (`k16F_v15s`), decision cells only | 53.6 | — / 12.2 / — | — | — | — | — / 11.4 / — / 11.8 / — |
| L2 twin (`k13F_l2`) | 61.6 | 35.0 / 12.0 / 5.2 | 41.4 / 20.8 / 13.6 | 21.2 | 60.2 | — |

Decision rule not met: 8 cm is +0.2 vs L2 (needs +5); clean is −2.0 (exactly on the boundary); A − knockout corr is +0.8 (needs ≥ 5). B is A to within a 1 mm shift, so the A − B spread (clean +6.0, 8 cm 0.0) is the eval noise floor. No 10 cm cell is ≥ L2 + 5 (ind +1.6, rel +1.4).

Oracle diagnostics (simulator-privileged, analysis only; rel 8 cm):

| cell | A | L2 |
|---|---|---|
| plain rel 8 cm (n_envs 25) | 21.0 | 20.8 |
| `--ee-shift oracle` (current ee − true offset, n_envs 25) | 18.4 | 22.2 |
| plain rel 8 cm, n_envs 1, 5 tasks × 50 | 28.4 | 32.0 |
| `--prompt-ee-shift oracle` (prompt ee + true offset), n_envs 1, same 5 tasks | 30.4 | 31.6 |

7-ep L2-aug (`k11G_l2_aug7` epoch-7 EMA), k16 code, n_envs 25:

| cell | plain | `--ee-shift oracle` |
|---|---|---|
| ind 8 cm | 27.0 | 12.6 whole-episode / 23.0 stage-aware / **30.8 key-state-wise** (`oracle_ks`) |
| rel 8 cm | 42.4 | 23.8 |
| ind 12 cm | 6.2 | — |
| rel 12 cm | 19.8 | — |
