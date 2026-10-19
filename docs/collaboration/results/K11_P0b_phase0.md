# K11.1 Phase 0′ (runbook Phase 1f) — items 1–4 done, item 5 waits for the labels

Executor (Opus), 2026-10-19 (PDT). Code: `cvpr27-v10` ee5cd11 + EXEC-FIX **0500160** (below). Machine 0414 g7 (A100-80GB),
DINOv3 `vit_base_patch16_dinov3.lvd1689m` via `KSP11_SPATIAL_WEIGHTS`. v11.1 defaults untouched (corr frozen, corr_input 448,
corr_key_view world, corr_tau 0.05, corr_alpha 8, matcher_init zero_residual, readout_gate_input off, gate_init zero_weight).

**Headline: items 1–4 pass; one engineering flag — step-time ratio 2.41× (> 1.8×). Screen F launched on 1010 g0–7
(ws8 × 100, 2 ep, `runs/k111_screen_F`) right after item 4.** Screen A waits for item 5 (labels: 5.9 k / ≈ 6.2 k chain_train
episodes at 18:00 UTC, then held-out).

**D3′ landed 18:16 UTC, after Screen F's launch (runbook: the screen continues)** — see `K11_D3b_correspondence.md`:
world key / τ 0.05 / α8 supported; **corr_input 448 is worse than 224** at an equal physical radius (p_hit 0.31 vs 0.44).

## (1) Tests — 420 passed, 2 failed → both EXEC-FIX (engineering / test-only), commit 0500160
Command: `pytest -q ksp11/tests ksp10/tests ksp9/tests ksp/tests/test_eval_run_ksp11.py ksp/tests/test_eval_run_world_image.py
ksp/tests/test_eval_ksp7.py ksp/tests/test_eval_pipeline.py ksp/tests/test_eval_libero_state.py` (server, torch 2.8.0+cu128,
the 448 real-backbone test ran).

| test | cause | fix |
|---|---|---|
| `test_ksp11_server::test_a_v11_0_checkpoint_into_a_v11_1_encoder_names_the_remedy` | torch's `load_state_dict` calls every load pre-hook with `strict=True` (hard-coded, `module.py` `load()`), and raises on any `error_msgs` entry even when the caller passed `strict=False`. So `_corr_checkpoint_hint` fired on the non-strict load and turned it into an error. | `ksp11/policy.py`: `_outer_load_strict()` reads `strict` from the outermost `nn.Module.load_state_dict` frame (unknown → strict = old behaviour); the hint now only fires on strict loads, as its docstring says. Warm start (`strict=False`, L2/Stage-0 state without `ksp11_slow.*` keys) was never affected. |
| `test_data_eval::test_world_like_prompt_matches_torch_and_the_ksp9_reader_flip` | max \|numpy − torch bilinear\| = 2.8e-5 > 1e-5: torch computes the source index in float32 (ulp ≈ 1.5e-5 at 255). | tolerance 1e-4 (= 0.026 of a uint8 level). `world_like_prompt` unchanged. |

Both pass after the fix (rerun of the two; the other 420 unchanged).

## (2) `k11_regression --check l2` — PASSED (P7 exact)
Fresh `ksp11_chain` (`runs/k111_smoke`) vs ksp10 twin `ksp10_L2_B_pooled` (`runs/k111_twin`), same Stage 0
(`k9_s0v92c_chain`), 3 batches, `--tol-fp32 1e-5` (the accepted Phase 1e exception, recorded in the JSON).

| batch | mode | cond_rel_maxabs (L2 part) | slow/explicit maxabs | loss_rel_diff | rng equal |
|---|---|---|---|---|---|
| 0 | fp32 / bf16 | 0.0 / 0.0 | 2.031 / 2.031 | 6.2e-6 / 1.2e-4 | ✓ |
| 1 | fp32 / bf16 | 0.0 / 0.0 | 2.062 / 2.062 | 2.1e-6 / 2.4e-5 | ✓ |
| 2 | fp32 / bf16 | 0.0 / 0.0 | 2.040 / 2.047 | 4.1e-6 / 7.5e-5 | ✓ |

new U-Net cond columns maxabs **0.0** (12 cond layers zeroed); twin differences none; cond layout l2 16896 / slow 3072 /
explicit 7680 (v11 cond 27648); `problems: []`. JSON: `$AUD/k111_p0/regression/k11_regression.json`.

## (3) 5-step smoke ws1 (448) — OK except the step-time flag
* **Peak memory** (`peak_cuda_allocated_bytes`): ksp11_chain **41.1 GB**; L2 twin 41.9 GB (same card, batch 100).
* **Step time** (regression protocol: compute_loss, train mode, bf16, median of 3 after warm-up, same device):
  L2 0.338 s, v11.1 0.816 s → **ratio 2.41×** (per batch 2.42 / 2.23 / 3.34) — **ENGINEERING FLAG (> 1.8×)**.
  Smoke profile (step 1): `t_phi_corr` 0.419 s (the 448 Φ passes), `t_phi` 0.161, `t_corr` 0.126, `t_matcher` 0.086,
  `t_readout` 0.004; t_fwd 2.56 s (first step incl. warm-up). So ≈ 70 % of the extra time is the frozen backbone at 448
  (two Φ passes per prompt + two per step, as specified), not a bug I can see. Options for Fable (I change nothing):
  cache the prompt-side 448 Φ tokens per prompt (they're frozen), or a smaller corr_input. Consequence now: Screen F
  ws8 × 100 2 ep takes ≈ 2.4× the L2 ws8 time.
* `warm_start.json`: Stage 0 sha b6d4e4e4…; new keys ksp10 9 / ksp11_slow 103 / ksp11_spatial 162; reshaped = U-Net cond
  tensors only; `unexpected []`; DINOv3 weights_loaded true.
* Train-log keys (step 1): **κ above the floor 1/784 = 0.00128** for all explicit kinds — grasp 0.0279, release 0.0384,
  transit_start 0.0272, transit_end 0.0385; H 0.645–0.665; g 0.1192 (= σ(−2), cand_gate_bias0) for every kind;
  `ksp11_C_corr` 10, `ksp11_C_corr_wrist` 4, **`ksp11_corr_world_frac` 1.0** (all world-view key frames used the
  prompt world view; the per-call `corr_key_view_used` lists are summarised by this key); **`l_corr` absent** (no labels). ✓
* Smoke rc = 1 for an unrelated reason: the end-of-epoch state save hit the runs/ storage guard (388 GB used, cap 400 −
  16 reserve). The 5 steps and `latest.ckpt` had completed. Freed 128 GB of superseded v11.0 runs (user-approved:
  k11_regression_l2, k11_regression_l2_twin, k11_chain_tanhgate, k11_chain_zw_dinov2/training_state; zw_dinov2
  checkpoints kept for D3′/labels). runs/ now 260 GB.

## (4) Eval plumbing (1 held-out Chain task, 2 inits, `--log-attention`) — OK
rc 0; trial json `ksp11_summary` has `kappa_by_kind`, `kappa_last_by_kind`, `H_by_kind`, `g_by_kind`, `m_hard_change_frac`,
`kappa_wrist_mean`, `attn_mass_by_kind`, `g_inserted / g_not_inserted`; `ksp11_kf.has_world` = [true, true], world_key
agentview_world_256. (0 / 2 success — a 5-step checkpoint.)

Values on this untrained model (for the alive rule's reading later): κ grasp 0.022, release 0.023, transit_start 0.028,
transit_end 0.019, **random 0.036**; H grasp 0.67 … random 0.94; m_hard_change_frac 0.52; κ wrist 0.013. Note that at
init the random kinds' κ is *higher* than the event kinds' — the "event κ ≥ 3× random κ" condition has to be created by
training (or by the frozen matcher's selectivity), it is not there at step 0.

## (5) Labels check + aux smoke — pending
`gen_k11_labels.py` chain_train: 5 905 npz at 18:03 UTC (≈ 50 / min). Then `labels.py check --strict`, `K11_labels.md`, the
`ksp11_chain_aux --labels-root` 5-step smoke, then Screen A on the next free 8-GPU set.

## Other (Free GPUs, for the record)
* Relational cells (Combination 13 ep, 500 / cell): BPP 0.03 **59.4** [55.8, 63.0], 0.08 **47.0** [43.0, 51.2];
  M0 0.03 **67.4** [63.8, 71.0], 0.05 **60.0** [56.0, 64.0]; L2 0.03 **62.4** [59.0, 65.8], 0.05 **54.8** [51.0, 58.6],
  0.08 **46.0** [42.2, 49.8]. Running: BPP 0.05, M0 0.08 (both restarted, see below). Full table →
  `K11_P2_relational_baselines.md` when complete.
* L2 7-ep plate-view evals (`--ksp9-world-image masked_plate --ksp9-plate-dilate-px 7`, clean + P2 8 cm): running on 0414.
* Infrastructure: 0414's NFS client intermittently hangs a fresh process in `openat` on a robosuite / LIBERO asset file
  (D state, no progress for > 30 min, the same file opens in 6 ms from another process). Hit 3 eval cells; each was
  killed and rerun (M0 0.08: tasks 1–5 kept, tasks 6–10 rerun separately → merged; seeds are per task, paired keys
  unchanged). I check every 20 min.
