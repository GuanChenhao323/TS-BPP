# K15 — `servo_point` probe (Phase 1m, executor, 2026-10-31)

Runbook 2b2dec1 Phase 1m / 5021bfa item 3.
- Code: `BPP_cvpr_k15` @ 14a5ab6 (the M12 merge).
- GPUs 2 and 4 on 0414. GPU 3 was skipped: ≈ 2.3 GB held by a process not visible from our container.
- Run after both F14 epoch-2 states were written, alongside nothing of F14 on those GPUs.

## 1. Server tests

- `pytest -q implementation/ksp11/tests/test_ksp11_server.py -k "v14 or every_shipped"`:
  - first run: **2 failed / 42 passed**;
  - after the EXEC-FIX below: **44 passed**.
- The whole file: **172 passed** (RC 0, 5 min, GPU 2).

**EXEC-FIX (test-side only, one line).** `test_v14_point_rule_diagnostics_with_and_without_label_rows[soft|local5]` failed at `test_ksp11_server.py:4265`:

```
far = vm & (out['dist'].cpu().numpy() > KF.SERVO14_FAR)
RuntimeError: Can't call numpy() on Tensor that requires grad
```

- `out['dist']` carries grad in training mode. The test's numpy recomputation needs `.detach()`, as its later lines already do for `target` / `m_hard` / `g`.
- Changed to `out['dist'].detach().cpu().numpy()`. No diag or method code touched.
- The 0.5 m shift assumption was fine.
- Uncommitted diff in `BPP_cvpr_k15`; please carry it into the branch.

## 2. Probe `k15_probe_point`

**Setup.**
- Config: `ksp11_chain_aux_v14` as prepared for F14:
  - same data, labels and aug mix (`canonical_aug100_35`, w3, 0.5 / 0.5, `chain_train` + `chain_aug100_35` labels), seed 0;
  - `servo_point soft`;
  - `train.log_every 1`, via a probe-only yaml copy in `k7/k11/k15/`.
- ws2, warm start = `k14F_v14` **epoch-2 EMA**.
- **EMA unwrap.** The EMA file holds `state_dicts = {'ema_model': …}` only, while `warm_start_ksp11` reads `state_dicts['model']`; the first launch died with `KeyError: 'model'`.
  - I wrote an unwrapped copy `{'model': ema_model}` (same 1427 tensors, same `cfg` / `epoch`) to `/data/guanchenhao/ts_bpp/tmp/k15_probe_init_k14F_v14_ep2ema_unwrapped.ckpt`, outside runs/.
  - `warm_start.json`: **missing [] / unexpected []**; new keys ksp10 / ksp11_slow / ksp11_spatial all 0.
- Training mode with the label rows on: the oracle keys are present.
- Stopped by PID at step 39 (the 15 s poll overshot 30). **No checkpoint written.** I read rank-0 log rows 1–30 only.
- The scratch run dir was deleted after reading.

**Table** (rank-0 rows 1–30; means unless marked).

| key | value |
|---|---|
| `servo_cos_far` (= `_soft`, configured) | **0.483** |
| `servo_cos_far_hard` | 0.486 |
| `servo_cos_far_local3` | 0.484 |
| `servo_cos_far_local5` | 0.484 |
| `servo_cos_far_prior5` | 0.500 |
| **`servo_cos_far_oracle`** | **0.500** |
| `servo_pt_err_soft` (median of row medians, m) | **0.027** |
| `servo_pt_err_hard` | 0.027 |
| `servo_pt_err_local3` | 0.026 |
| `servo_pt_err_local5` | 0.027 |
| `servo_pt_err_prior5` | 0.028 |
| **`servo_wrong_mode_frac`** | **0.012** |
| `servo_oracle_rows` (sum over 30 rows) | 1716 |
| `servo_prior_frac` | 1.00 |
| `servo_pt_mass_mean` | 1.00 (soft: by definition) |
| `servo_kappa_mean` | 0.063 |
| `servo_frac_far` | 0.572 |
| `servo_valid_frac` | 1.00 |
| `servo_ratio_far` (median) | 1.29 |
| `servo_g_far` | 0.148 |
| `servo_zc_event_frac` | 0.767 |

**`soft` reproduces F14 ep 2** (cos 0.48 / κ 0.059 / frac_far 0.61 in §8–10): cos 0.483, κ 0.063, frac_far 0.57. ✅

**Reading (by your rule; report, not act).**
- Every rule is within 0.02 of the oracle on the same rows: `local5` 0.484, `prior5` 0.500, oracle 0.500. So formally "local5 / prior5 ≥ oracle − 0.05".
- But the informative part is that **the oracle itself is only 0.50**. With the label's own point, the head's g and the normalised target, the far cosine on these rows is the same 0.48–0.50 as `soft`.
- The matcher lands on the object in the training distribution:
  - the point error is ≈ **2.7 cm** for every rule;
  - the argmax is > 2 patch spans from the label on only **1.2 %** of rows.
- So **no point rule can lift the direction.** The ≈ 0.5 ceiling is set by the target / chunk-mean geometry plus g, not by where the correspondence lands.
- That ceiling is consistent with K14 §8d: the label-geometry oracle with all rows in is 0.61 / 0.63. It counts slow rows differently and has no g or normaliser. So it is the same order, not the same number.

## 3. Odd / for the record

- The probe overshot to step 39 (my 15 s poll). Rows 31–39 exist, but I did not use them.
- GPU 3 was held by an unseen ≈ 2.3 GB process at 17:45 UTC, so I used GPUs 2 and 4. The same pattern was seen on GPU 6 earlier today.
- **Eval vs train.** At eval (K14 reloc §2c), v14's X_target is ≈ 4.5 cm from the nearest object centre (median, before the first close). In training it is 2.7 cm from the labelled semantic point.
  - Part of the gap is the reference: object centre vs the label's grasp point.
  - Part may be the eval distribution (relocated objects).
  - Either way it is the same order as the 8 cm relocation's 2 cm undershoot.
- The unwrapped init copy (3.6 GB in `ts_bpp/tmp`) is kept in case you want another probe. I will delete it on request or before the next storage pinch.
