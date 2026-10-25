# K11 Phase 1j — v12 bring-up: D1 part 2, server tests, DDP smoke, Screen E launched (executor, 2026-10-25 02:05 PDT)

## 1. D1 part 2 — gradient reaching the candidate gate (Screen A config, 1 GPU, 1 000 steps)

**Setup.**
- Config `ksp11_chain_aux` (= Screen A, v11.1c), Chain originals, v92c Stage 0 init, labels `chain_train`, ws1.
- Gradient norms are logged every 100 optimizer steps, before clipping. The logger is a global optimizer step pre-hook in
  `k7/k11/d1probe/sitecustomize.py`, loaded only by this run (no code file changed).
- Raw data: `results/data/d1_gradprobe.jsonl`.

| step | ‖∇‖ gate last W | ‖∇‖ gate b | gate b | matcher b0 cross.out | matcher b1 cross.out | matcher b1 ffn.fc2 | Perceiver attn1 out | cond mid0 L2 (last 6 blk) | cond mid0 Z | cond mid0 R |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | −2.000 | 0 | 0 | 0 | 0 | 4.4e-3 | 1.8e-3 | 3.5e-4 |
| 100 | 2.2e-9 | 1.4e-9 | −2.000 | 7.8e-5 | 7.8e-5 | 7.4e-5 | 1.7e-4 | 3.2e-3 | 1.4e-3 | 2.0e-4 |
| 200 | 4.6e-8 | 2.3e-8 | −2.000 | 2.8e-4 | 2.9e-4 | 2.6e-4 | 7.4e-4 | 5.3e-3 | 4.1e-3 | 3.8e-4 |
| 400 | 2.9e-8 | 1.6e-8 | −2.000 | 6.9e-5 | 7.3e-5 | 6.7e-5 | 4.0e-4 | 7.1e-3 | 1.4e-2 | 4.3e-4 |
| 600 | 1.2e-8 | 6.9e-9 | −2.000 | 2.8e-5 | 3.1e-5 | 2.8e-5 | 2.0e-4 | 5.4e-3 | 1.6e-2 | 2.9e-4 |
| 800 | 4.2e-10 | 2.8e-10 | −1.999 | 8.5e-6 | 9.7e-6 | 1.9e-5 | 1.2e-4 | 3.7e-3 | 1.5e-2 | 1.3e-4 |
| 1000 | 3.2e-9 | 1.9e-9 | −1.999 | 1.4e-5 | 1.6e-5 | 1.5e-5 | 1.3e-4 | 3.1e-3 | 1.5e-2 | 1.3e-4 |

**Reading (facts).**
- At step 0 the matcher residual projections and the gate get exactly 0, as the zero-init chain predicts.
- From step 100 on, the matcher residual projections get 1e-5 – 3e-4 and the Z columns grow to 1.5e-2.
- **The gate's last layer gets 1e-10 – 5e-8**: 4–6 orders of magnitude below every other module on the slow path. Its bias
  moved by 1e-3 in 1 000 steps.
- So the chain is not strictly zero after step 0, but the gradient that reaches `log g` through the matcher's attention bias
  is negligible. This matches part 1: with Z on, the matcher residuals grow while the gate stays at init. It is consistent
  with your point 3 (Perceiver pooling × σ′(−2)) and supports v12-B giving g a direct path.

## 2. Server tests on 83aa169 (Phase 1j step 1)

`test_ksp11_server.py`: subset (`-k "v12 or servo or every_shipped or knockout or optimizer or warm_start"`) 28 passed / 1
failed; full file 120 passed / 4 failed. Logs: `k7/k11/v12_pytest_{subset,full}.log`. **Nothing was changed.**

| test | what fails | executor's reading |
|---|---|---|
| `test_learned_aux_loss_from_the_label_rows_and_its_log` | resolved train cfg has an extra `gate_weight: 0.1` vs the expected dict | stale expectation: the new train key was not added to the test |
| `test_v12_gate_loss_matches_the_numpy_twin_on_a_toy_prompt` | `y == [[0,1,0],[0,0,1]]` fails at row 2 (`[0,0,0]`); the l_gate vs numpy twin check passed before it | stale expectation after your radius change 1.0 → 0.5: p_t 8.2 vs candidate at 9 is 0.8 > 0.5 |
| `test_servo_state_dict_is_the_old_set_plus_w_optimiser_ema_and_deep_copy` | `all(torch.equal(so[k], sn[k]))` is False | **66 `model.*` (U-Net) tensors differ between servo off and on at the same seed** (first: `model.mid_modules.0.blocks.0.block.0.weight`, max \|Δ\| 0.156); every `obs_encoder.*` tensor is equal, key order is equal. Something on the servo-on path draws random numbers before the U-Net is built (ServoHead itself uses `skip_init`). Model / policy code, so reported, not changed |
| `test_servo_step0_loss_equals_off_and_w_moves_after_one_step` | step-0 loss 1.2013 (on) vs 1.1916 (off) | the same root cause (different U-Net init), so the bit-identical step-0 loss does not hold; the W-moves part of the test was not reached |

Step 2 (EXEC-FIX): `servo` added to `--ksp11-knockout` choices in `tools/ksp/eval_run.py` (k12 worktree only).

## 3. DDP smoke (Phase 1j step 3)

Setup: ws2, ~250 steps each, `canonical_aug100_35` w3. Runs are scratch and deleted; train logs are in
`k7/k11/k12_smoke_*_trainlog.jsonl`.

| check | v12 (GPUs 2,3) | v12_zoff (GPUs 4,5) |
|---|---|---|
| unused-parameter / DDP errors | none | none |
| warm_start `missing` vs v11D's | + exactly `servo.W.weight`, `servo.W.bias` | + exactly the same 2 |
| servo_W_norm (step 31 → 251) | 6e-5 → 8.9e-4 | 6e-5 → 1.06e-3 |
| servo_shift_rms | 2e-5 → 4.6e-4 | 2e-5 → 3.6e-4 |
| gate_active_frac | 0.38–0.68 | 0.38–0.64 |
| g_active_mean / g_inactive_mean (step 251 / 261) | 0.1219 / 0.1217 | 0.1234 / 0.1234 |
| l_diff | 1.21 → 0.43 | 1.21 → 0.45 |

The hook fires under DDP and W grows from step 1. **g has not separated yet at ~250 steps:** both means rose together
0.1176 → 0.122. gate_active_frac is sometimes above 0.6.

## 4. Screen E launched (Phase 1j step 4), 2026-10-25 01:59 PDT

- `k12E_v12` = `ksp11_chain_aux_v12` on GPUs 0–3.
- `k12E_l2` = `ksp11_L2_regression` on GPUs 4–7.
- Data: `canonical_aug100_35` (5 233 aug episodes), w3, aug query / prompt 0.5 / 0.5, ws4, `--stop-after-epoch 2` of the
  7-ep schedule (as Screens A–D), v92c Chain Stage 0 init, code `BPP_cvpr_k12` (83aa169 + the knockout choice).
- Evals after training: clean / reloc 5, 8, 10 cm (ind + rel) / knockout R / knockout servo (v12) / pause_long. The reloc 10 cm
  feasibility check (collision-free draws on the 10 held-out tasks) runs before the evals.
- Decision rule as in e886628.
- The Combination 13-ep pair (data ready: `canonical_aug_comb_f`, 12 090 episodes) waits for 8 free GPUs, unless you order
  otherwise.

## 5. Update 03:25 PDT — reloc 10 cm feasibility; Screen E training curve so far

**Reloc 10 cm feasibility.** Run with the real eval machinery on the L2-aug w3 7-ep checkpoint, 5 inits × 10 tasks per mode,
`audit/k12E_feas/`:
- Collision-free relocation was **applied in 50 / 50 trials in both modes, on all 10 tasks**. The 10 cm cell is valid.
- Rough success, 50 trials only: independent 10 / 50, relational 19 / 50.

**Screen E training at about 1 / 3 of epoch 1** (v12 step 2 211):

| step | g_active_mean | g_inactive_mean | gap | l_gate | servo_W_norm | servo_shift_rms |
|---|---|---|---|---|---|---|
| 231 | 0.1382 | 0.1381 | 0.000 | 0.83 | 0.0027 | 0.0010 |
| 1 231 | 0.466 | 0.455 | 0.010 | 0.67 | 0.016 | 0.0040 |
| 2 211 | 0.494 | 0.460 | 0.034 | 0.66 | 0.021 | 0.0050 |

g now moves (0.12 → ~0.48), and the active / inactive gap is opening slowly.

**Evals are armed.** `k7/k11/screenE_evals.sh` starts when both runs print TRAIN_DONE. Cells, epoch-2 EMA:
- both runs: clean, reloc 5 / 8 / 10 cm (ind + rel), pause_long;
- v12 only: knockout R, knockout servo.
