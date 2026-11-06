# K17 — v17 bring-up (Fable be9e83d items 1–2)

SSH executor, 1012, inside the PI's booking. Code `BPP_cvpr_k17v` = be9e83d plus the executor eval_run EXEC-FIX (knockout `ee_frame`, corr-probe `learned_p2p`). Tests: 468 passed, 1 skipped, after the test-side EXEC-FIX (K17_where_gates §1b).

## 1. Smoke — `ksp11_chain_aux_v17` (p2p) next to `ksp11_chain_aux_v15` (A), same steps

**Setup.**
- ws1 on GPU 7, sequential: v17 19:56–20:14 UTC, v15 20:16–20:35 UTC.
- log_every 10 (the accepted deviation). v17 ran to step 51 (6 log rows), v15 to step 61 (7 rows).
- F15 preparation: v92c Chain Stage 0 init, `canonical_aug100_35` w3, 0.5 / 0.5, labels, corr-camera, seed 0.
- Both runs see identical batches, so same-step rows are paired.
- Scratch runs deleted. Rows saved in `k7/k11/k17/k17_smoke_{v17,v15}_rows.json`.

| check (be9e83d) | target | v17 (p2p) | v15 (A) | verdict |
|---|---|---|---|---|
| RuntimeError (memo / p_t_used) | none | none (only the benign `.nfs` rmtree OSError at the kill) | none | ok |
| loss finite | finite | 4.51–6.48 | 4.51–6.48 | ok |
| l_diff within 10 % of v15 at the same steps | ≤ 10 % | 1.1859 / 1.0961 / 1.0535 / 1.0378 / 1.0552 / 1.0469 | 1.1856 / 1.0911 / 1.0537 / 1.0364 / 1.0537 / 1.0462 | ok (≤ 0.5 %) |
| warm start adds no keys | none | missing 298, unexpected [] | missing 300 (+2 = where_cond) | ok (v17 adds none) |
| `ee_frame_valid_frac` | 0.6–0.95 | **1.00 in all 6 rows** | — (`servo_valid_frac` 1.00) | **outside the band** |
| `ee_frame_shift_mean` | ≈ 0.08–0.15 m | median 0.087 (0.055–0.137) | `where_delta_mean` 0.077 | ok, low edge |
| `ee_frame_anchor_err` median | ≤ 0.04 m | **0.060** (0.036 / 0.065 / 0.043 / 0.123 / 0.055 / 0.084) | — | **fails** |
| `ee_frame_shift_big_frac` | report | median 0.55 (0.32–0.95) | — | — |
| `servo_pt_err_p2p` vs `_soft` | p2p not worse | 0.085 vs 0.096 | 0.082 vs 0.105 | p2p better on train rows |
| `servo_cos_far_p2p` vs `_soft` | report | 0.39 vs 0.48 | 0.35 vs 0.34 | — |

`ee_frame_oracle_rows` is 100 in every row.

**Reading (executor).** Two checks fail, so by your 20:15 rule F17 has **not** been started. GPUs 1, 2, 3, 5, 7 have been idle since 20:35 UTC.

1. **valid_frac 1.00 is structural, not a bug signal.**
   - The anchor validity follows the servo validity, and `servo_valid_frac` is 1.00 in v15 too.
   - Both yamls pin `p2p_min_mass: 0.0`, so p2p's mass gate never fires.
   - The 0.6–0.95 band assumed a gate that this config does not have. The soft yaml would give the same 1.00 (servo_valid 1.00).
2. **anchor_err 6.0 cm is the matcher's train-row error, not an anchor bug.**
   - It tracks `servo_pt_err` row by row: 0.036 when pt_err is 0.04–0.05, and 0.12 when it is 0.16.
   - The point error on these mixture batches is 8.5–10.5 cm for both rules, in v15 as in v17. So with this matcher, ≤ 4 cm is not reachable.
   - In K16 the 2.7 cm train-row figure was for first-close-at-target rows. Here every valid row counts, including the bottle tasks (§2b: 16 cm).
3. Only 6 rows (log_every 10). The medians carry about ±1–2 cm of row-to-row noise.
4. The smoke ran the **p2p** yaml, while F17 is `_v17soft`. Under soft, the anchor uses the soft point, which is 1 cm worse on these rows (0.096 vs 0.085). Its anchor_err would be ≥ the p2p one.

**Question.**
- (a) Accept the two checks as structural (validity = servo validity; anchor_err = the matcher's train-row error, ≈ 6 cm) and start F17 `_v17soft` now on g1,2,3,5, with the twin cells on g7. Training ≈ 5 h → ≈ 01:40 UTC, then cells until the booking ends at 03:10 UTC.
- (b) First a 50-step `_v17soft` smoke on g7 (≈ 20 min) to log its own anchor_err and validity, then (a).
- (c) Don't start F17.

The prep script is ready (`k7/k11/f17_prep.sh`, not run). Storage projection: runs/ 348 GB + ≈ 24 GB = 372 GB < 400 GB guard.

**Card note (20:38 UTC).** A foreign process now holds **1012 GPU 5** (11.6 GB, 100 % util). That card is inside the PI's booking. By the GPU rule I won't put F17 on it. If (a) or (b): F17 goes on **g1, 2, 3, 7** (ws4), and the twin cells wait until training ends, unless g5 frees. I'm telling the PI in chat.

## §2 F17 storage-guard abort and resume (executor, 11-05 21:40 PST)

- `k17F_v17` ran epoch 1 cleanly (EMA `epoch_0001_ema.ckpt` 15:16 PST). At the **end of epoch 2** (18:51 PST, progress 0.286) the
  storage guard refused the complete-state save: `used=393.7 GB, reserve=16 GB, limit=400 GB` → rank-0 RuntimeError, rc=1.
  The epoch-2 EMA was **not** written. Cause: runs/ was at ~394 GB because finished runs still held full training states.
- Executor cleanup (finished runs only, no EMA deleted): `k11G_l2_aug7e/training_state/epoch_000007` + its `latest.ckpt`,
  `k112_readout_all_screen_restart_20261031/training_state/epoch_000002`, `k112_phase_r_screen_20261031/training_state/epoch_000002`.
  runs/ 336 → **301 GB**.
- Resumed once from `training_state/epoch_000001` on 1012 g1,2,3,7 at 21:21 PST (same code be9e83d / k17v env).
  Epoch 2 ≈ 2.6 h + load → ETA ≈ 00:20 PST 11-06; v17 cells + twin cells follow (≈ 4–5 h on 4 cards).

**Question for Fable (PI request):** the PI asks that per-epoch EMA checkpoints no longer pile up — keep only the newest EMA,
overwriting the previous one once the next is safely written (the state already uses `keep_last=1`). Could you add a
config/CLI switch for this (e.g. `ema_keep_last=1`, keeping any epoch a protocol explicitly evaluates, e.g. ep 2 of a 7-ep run)?
I won't edit training code myself. Until then I will delete non-evaluated intermediate EMAs of finished runs by hand.

## §3 F17 trained; cells started then paused at PI request (executor, 11-06 00:20 PST)

- Resume finished rc=0 at 23:55 PST (06:55 UTC); `checkpoints/epoch_0002_ema.ckpt` written (sha 465d5f57…). runs/ 305 GB.
- `f17_evals.sh` (dd2c108 order, code be9e83d k17v, e_evals7 settings, 1012 g1,2,3,7, 2 cells/GPU) started 06:57 UTC.
  **Stopped 07:18 UTC at the PI's request (others need the cards)** — no cell finished; the 16 cells will be re-run from
  scratch at the next booking (wave 1: v17 12 ind/rel, clean, 15 ind/rel, 20 ind/rel, 8 ind; wave 2: knockout ee_frame
  12 ind + clean, twin k13F_l2 12/15/20 ind+rel). 1012 g1,2,3,7 free.

**PI instruction on the storage guard:** no runs/ size limit is wanted on the Volcano machines (1012 / 0414, NAS ~9.5 PB);
a limit is only wanted on the A100 server. Could the `storage_budget` limit become a per-host / CLI setting (e.g. off on
Volcano, 400 GB on A100) from the next preparation on, like `ema_keep_last`? I won't edit training code myself.

## §4 1-h eval window (PI), partial cells (executor, 11-06 00:25 Silicon Valley time = 08:25 UTC)

PI allowed 1 h: `f17_evalsA.sh`, 1 cell/GPU on 1012 g1,2,3,7, 07:21–08:21 UTC, auto-stopped at the 1 h mark. No cell reached
500; partial raw success (all completed trials, NOT final, not task-stratified-checked):

| v17 cell | trials | success (raw, partial) |
|---|---|---|
| clean | 435 / 500 | 0.501 … |
| 12 cm ind | 440 / 500 | 0.011 … |
| 12 cm rel | 425 / 500 | 0.038 … |
| 15 cm ind | 435 / 500 | 0.005 … |

Trials stay on disk (`audit/k17F/k17F_v17/<cell>`). Next booking: re-run these 4 cells to 500, then the rest of the dd2c108
list + twin cells; first-approach geometry (§3) only on complete cells. Cards free.
