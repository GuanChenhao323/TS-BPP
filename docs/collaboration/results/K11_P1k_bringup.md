# K11 Phase 1k bring-up — v13 server tests, DDP smoke, Screen F13 launch (executor, 2026-10-30)

Runbook eefd16f. Code `BPP_cvpr_k13` = cvpr27-v11 @ 3c6acd7 plus one EXEC-FIX re-applied: `servo` added to `--ksp11-knockout` in
`tools/ksp/eval_run.py`, the same 2-line diff as in `BPP_cvpr_k12`. 0414.

## 0. Feasibility study
Done before everything else; see `K13_servo_feasibility.md`.
- mlp_pix R² xy 0.491, just under 0.5.
- Closed-phase cosine 0.744 (≥ 0.6).
- in_hold_open_frac 4.6 %.

## 1. Server tests

| file / selection | result |
|---|---|
| `test_servo_feasibility.py` (h5py) | 12 passed |
| `test_ksp11_server.py -k "v13 or servo or next or matcher or every_shipped or knockout or warm_start or optimizer"` | 55 passed, **3 failed** |
| `test_ksp11_server.py` (whole file) | 146 passed, **3 failed** (the same 3) |
| `test_figs.py` | 22 passed |

All 3 failures are **test-side**; I changed nothing in the repo.

1. `test_servo_state_dict_is_the_old_set_plus_w_optimiser_ema_and_deep_copy` (:2319), `test_v13_servo_apply_input_pre_hook_feeds_the_residual_and_leaves_the_output` (:3048) and `test_v13_state_dict_is_the_old_set_plus_servo13_optimiser_ema_and_deep_copy` (:2621) all fail on the same error: `TypeError: equal(): argument 'input' must be Tensor, not NoneType`.
   - Cause: BPP's policy `state_dict()` carries a non-tensor entry `_extra_training_split_info = None`, in servo off and on alike (1 286 / 1 290 entries), and `all(torch.equal(so[k], sn[k]) ...)` hits it.
   - The same pattern is at :2084, :2141, :2576 and :2767 (those tests' dicts evidently lack the entry or never get there).
   - With a None-tolerant compare (in a scratch copy of the test file, `_eq_sd(a, b)` = both None or `torch.equal`), :2319 and :3048 **pass**.
2. :2621 then fails further down, at `validate_optimizer_parameters(opt, p_on)`: `optimizer has 772 parameters, but model has 847`.
   - The 75 missing are all `normalizer.prompt_normalizer.params_dict.*` (6 × each obs / action key), `requires_grad=False`.
   - Servo off misses exactly the same 75 (974 model / 899 optimiser in my direct check, whose counts differ from the test's because the normaliser is fitted there), so this is not v13.
   - In real training the check passes: both DDP smokes below ran 250+ steps with no optimiser error.
   - Suggested test fix: compare state dicts with a None-tolerant helper; call `validate_optimizer_parameters` on a policy whose normaliser is set the way the training workspace sets it (or skip frozen normaliser params).

## 2. DDP smoke
- Setup: 2 GPUs each, Screen F13 data (`canonical_aug100_35`, w3, labels `chain_train` + `chain_aug100_35`, corr camera), stopped by PID at step 250.
- Both configs passed every runbook check.

| check | v13 | v13_R0 |
|---|---|---|
| unused-parameter / runtime error | none | none |
| optimiser validation | passes (training runs) | passes |
| warm_start missing, servo keys | exactly the 4 `servo13.{fc1,fc2}.{weight,bias}`; no `servo.W`; unexpected 0 | same |
| servo_closed_frac (window samples) | 0.28–0.56 (mean ≈ 0.43) | same |
| servo_closed_cmd_agree | 0.85–0.96 (mean ≈ 0.92) | same |
| servo_phi_valid_frac | 1.0 | 1.0 |
| step ~250: l_servo vs l_servo_zero | 3.128 < 3.148 | 3.078 < 3.096 |
| servo13_W_norm | 0 → 0.010 | 0 → 0.0088 |

The warm-start "missing" list has 302 keys because the source is Stage 0, which has no ksp10 / ksp11 modules at all. Among servo keys it is exactly the four.

**Worth your attention:**
- **`l_servo` is still far above the best-constant baseline.** `l_servo_const` ≈ 1.0–1.1 against `l_servo` ≈ 3.0–3.1. At step 250 the head has removed only about 0.6 % of the zero-baseline loss (0.02 / 3.1).
- **The servo is still nearly inactive.** `servo_gain` is 0.005 and `servo_shift_rms` 0.003.
- **Likely cause: learning rate.** The head moves at the shared LR (5e-5 with warm-up), and its last layer starts at zero.
- **What to watch in F13:** whether `l_servo` reaches `l_servo_const` within 2 ep. That is the runbook's risk (b).
- `servo_eps_rms` is logged as None in training (as M7 states for `servo_apply input`).
- `l_servo` is identical in v13 and R0 up to step 241. The servo path does not read the explicit slots; only `l_diff` differs (0.4161 vs 0.4414 at their last logged steps).

## 3. Screen F13: launched 2026-10-30 14:58 UTC (07:58 PDT)
- Both runs: ws4, 2 ep of the 7-ep schedule, seed 0, v92c Chain Stage 0 init, `canonical_aug100_35` (5 233 aug episodes), w3, aug query / prompt 0.5 / 0.5.
- `k13F_v13` (`ksp11_chain_aux_v13`), GPUs 0–3. Encoder as resolved: kf_select next, servo v13, servo_apply input, matcher off, z_source off, readout_offset off, gate_mode v11, explicit_readout on, grip_thr 0.06.
- `k13F_l2` (`ksp11_L2_regression`, the twin), GPUs 4–7.
- Evals after TRAIN_DONE (epoch-2 EMA, 10 × 50, seed 2, r1_post_action, n-envs 25, labels):
  - clean;
  - reloc 5 / 8 / 10 cm, independent and relational;
  - 8 cm direction split;
  - P2 8 cm;
  - pause_long;
  - knockout servo and knockout R (v13 only).

## 4. Figures
Five of the six figures are done; `corr` waits for F13. See `K11_paper_figs.md`.
