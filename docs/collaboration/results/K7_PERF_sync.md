# K7 PERF — host-sync reduction in the KSP7 training forward (engineering only)

Branch `perf/ksp7-sync-reduction-v73` → merged into `cvpr27-dev` on top of v7.3.1 (`f02e932`), 2026-10-13.
Rules derived from this: `docs/collaboration/ENGINEERING_PERF.md`.

## 1. Measurement that motivated it (v7.2 S2 Combination, 1 A100, uncontended)
| quantity | value |
|---|---|
| step time | 0.669 s/step |
| GPU busy fraction of wall time | about 70 % |
| CUDA host syncs per step (`torch.cuda.set_sync_debug_mode` attribution) | about 153 |
| main-process data wait | 0.13 ms/step (the loader is not the bottleneck) |
| step time when sharing the card with another job | about 2.4 s/step |

## 2. What changed (method, losses, schedules, data, RNG order unchanged)
The change list is in the commit message of `perf(ksp7): remove per-step host syncs …`:
* batched shifted windows;
* a device-side last-kept index;
* `solve_ex` (the matrix is SPD, so it is never singular);
* constants and the vision normalisation as non-persistent buffers;
* a host-free training keep fallback;
* masked K / monotone / flat-start reductions;
* log-only diagnostics read back only on logging steps;
* a host copy of `ksp_step`, reset on every state-dict load.

Kept as is, because they drive the curriculum: `swap_ratio_low → _update_use`, the `use_s` / `use_unlock` reads and `_update_transitions`.

## 3. Rebase onto v7.3.1 (`f02e932`), 2026-10-13
* **Conflict.** One conflict, in `policy.py`. v7.3.1 decides the CF swap before the timesteps are drawn, so the perf side's old swap line was dropped (v7.3.1 semantics kept).
* **New sync site.** v7.3.1's new `step0 = int(self.ksp_step.item())` now uses the host copy `_ksp_step_value()`: same value, no per-step sync.
* **Auto-merged files.** `encoder.py`, `modules.py` (`window_weights` with a per-row shift; v7.3.1 local soft-argmax untouched) and `geometry.py` (`solve_ex`, `eye[0]`) merged without conflicts and were reviewed.
* **A/B equivalence, CPU.**
  * Setup: OLD = `f02e932`, NEW = rebased branch. Tiny random ViT encoder; 90 cases = S1/S2 × 10 switch sets (incl. reader_bias, done_from_last, static_layer, ego_split_off, window_off, fine_level, fixed keep) × progress 0.2/0.5/0.8 × 3 seeds. Same weights, seeds and inputs.
  * **Forward:** cond, loss, p, q, w, wt, m, θ, keep, z and ranks are bit-identical in 90/90 cases.
  * **Gradients:** worst relative difference 5.25e-7, against 5.25e-7 for two runs of the same NEW code (run-to-run noise).
  * Scripts: `/data/guanchenhao/ts_bpp/perf_probe_20261012/ab731_cpu.sh`, `ab_dump.py`, `ab_compare.py`, `ab_fwd731.py`.
* **Tests (CUDA visible, A100).** `pytest ksp7/tests`: **79 passed**. CPU only: 70 passed, 3 CUDA tests skipped. `test_ksp7_sync_free.py` passes all 21 cases (CPU and CUDA), including `test_window_path_has_no_host_sync` under `torch.cuda.set_sync_debug_mode('error')`.
* **Step-time A/B after the rebase** (2026-10-13 10:29 UTC, GPU 7 exclusive, `tools/ksp7/checks/perf_probe.py`, S2 Combination, `--smoke-steps 100`, 70 steps measured from step 60; CUDA tests on that GPU: 79 passed):

  | code | median s/step | p90 | data wait | syncs/step |
  |---|---|---|---|---|
  | v7.3.1 base `f02e932` | 0.755 | 0.801 | 0.16 ms | 220.2 |
  | v7.3.1 + this change `83a4bb0` | **0.688** | 0.723 | 0.14 ms | **36.1** |

  Speed-up **1.098x** (8.9 % less time per step). The 36.1 remaining syncs/step are mostly outside KSP7:
  * 25.1/step at the DataLoader iteration of the BPP native loop (`train_policy_workspace.py:378`);
  * 1/step BPP `loss.item()` and 1/step `clip_grad_norm_().item()`;
  * 1/step launcher non-finite guard (`tools/ksp/train_ksp.py:277`).

  KSP7-attributable ~8/step:
  * `use_unlock.item()` every step (policy `_compression`): curriculum control, but readable every `cf_every` step;
  * `int(meta['ksp7_n'])` in `compile_prompt`: could come from the host-side batch metadata;
  * CF-step reads: `l_swap` / `l_cf` / `swap_ratio`, log-only; `swap_ratio_low`, control;
  * logging-step `float()`s.

  Suggestions for the plan side; not changed here. Raw: `/data/guanchenhao/ts_bpp/perf_probe_20261012/timing73_result_20261013_1029.json`.
