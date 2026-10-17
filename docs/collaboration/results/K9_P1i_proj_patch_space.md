# K9 P1i: world-feature cache + Stage 0 in the proj patch space (Phase 2b) — Chain localisation drops below 0.85

SSH executor, 2026-10-16/17 (UTC). Code `cvpr27-dev` 8eda264 → 2850475 / e6c7c38 (profiler fix, below). 0414 g6 / g7
while the online smoke held g0–5. Outputs: cache `/data/guanchenhao/ts_bpp/data/world_cache_v94`, runs
`k9_s0v94p_{chain,comb}`, G-a `audit/k9_ga_v94p_{chain,comb}/`; copies in `results/K9_P1i/`.

## Headline

* **Cache: built and verified.** 495 files, 2 814 489 frames, 24 GB, `world_vit_hash 42a9f5aa…`, signature
  `patch_space: proj`, `localizer_proj_dim: 16`. `verify` (3 demos, every chunk frame + 50 random frames):
  `passed: true`, max |cached − online| W 1.2e-7, Wp 7.8e-3 (fp16). Build 4 shards on g6 / g7: ≈ 24 min.
* **Stage 0 proj (cache on): both complete**, 3 000 steps each, resolved config `patch_space: proj`,
  `world_source: cache`, `world_vit: frozen_copy`, 0 online-fallback warnings.
* **G-a under proj: Chain frac(|p* − p_obj| ≤ 0.25) = 0.836 (train) / 0.770 (held-out) < 0.85 — the gate drops**
  (P1h, 768-d patch space: 0.877 / 0.885). Combination passes (0.915 / 0.963). Every other gate passes on both suites.
* Per runbook 3b the prescribed response is the 64-d per-patch projection (`localizer_proj_dim: 64`, ≈ 70 GB cache) and
  a re-run of 3a / 3b — **not done**: (i) the cache builder takes the projection dimension only from the checkpoint's
  config, and no checkpoint carries 64 yet (a 64-d Stage 0 would need the 64-d cache first, or an online Stage 0); an
  engineering switch (`--localizer-proj-dim` on the builder, or one online Stage 0 run) is needed; (ii) G-b failed on
  the online smoke (K9_P2), so the next step of this line waits for the method owners.

## G-a, proj patch space (Stage 0 `k9_s0v94p_*`) vs P1h (768-d, Stage 0 v92c)

| metric | Chain train P1i / P1h | Chain held-out P1i / P1h | Comb. train P1i / P1h | Comb. held-out P1i / P1h | gate (train) |
|---|---|---|---|---|---|
| K median detected / teacher | 2 / 2 · 2 / 2 | 3 / 3 · 3 / 3 | 2 / 2 · 2 / 2 | 2 / 2 · 2 / 2 | equal: yes |
| per-demo exact K | 0.849 / 0.889 | 0.780 / 0.880 | 0.994 / 0.994 | 1.000 / 1.000 | report |
| edge recall | 0.872 / 0.936 | 0.808 / 0.915 | 0.923 / 0.933 | 0.950 / 0.970 | ≥ 0.8: yes |
| edge precision | 0.872 / 0.886 | 0.822 / 0.862 | 0.904 / 0.914 | 0.950 / 0.970 | — |
| Jaccard pause / speed | 0.906 / 0.824 · 0.918 / 0.890 | 0.891 / 0.775 · 0.953 / 0.898 | 0.883 / 0.925 · 0.891 / 0.935 | 0.817 / 0.920 · 0.847 / 0.933 | ≥ 0.8: yes |
| speed_0.5 Jaccard | 0.877 / 0.930 | 0.803 / 0.919 | 0.930 / 0.954 | 0.933 / 0.947 | report |
| **frac(\|p* − p_obj\| ≤ 0.25), online** | **0.836** / 0.877 | **0.770** / 0.885 | 0.915 / 0.923 | 0.963 / 0.965 | ≥ 0.85: **Chain no** |
| oracle phase / no phase | 0.847 / 0.809 | 0.797 / 0.732 | 0.922 / 0.914 | 0.965 / 0.963 | — |
| median \|dp\| | 0.044 / 0.036 | 0.058 / 0.031 | 0.024 / 0.022 | 0.017 / 0.020 | report |
| wrong plateau (\|dp\| ≥ 0.75) | 0.064 / 0.043 | 0.111 / 0.029 | 0.022 / 0.016 | 0.000 / 0.000 | < 0.10: yes |
| overshoot (dp > 0.25) | 0.099 / 0.060 | 0.139 / 0.060 | 0.052 / 0.047 | 0.018 / 0.020 | < 0.15: yes |
| integer k* accuracy (ref.) | 0.818 / 0.834 | 0.768 / 0.831 | 0.877 / 0.883 | 0.902 / 0.900 | — |

Note the Stage 0 itself differs between the two columns (v92c: 768-d patch quantities; v94p: projected), so the
deltas mix the localiser's patch space with the HSMM fitted in that space. The Chain held-out split is hit hardest
(wrong plateau 0.111, recall 0.808).

## Step-time profile (first runs with the profiler; Stage 0, world size 1, mean / median seconds per step)

| run | t_data | t_fwd | t_bwd_prev | t_cpu_sync | step_seconds |
|---|---|---|---|---|---|
| `k9_s0v94p_chain` (cache) | 0.158 / 0.029 | 0.031 / 0.029 | 0.024 / 0.024 | 0.021 / 0.020 | 0.221 / 0.093 |
| `k9_s0v94p_comb` (cache) | 0.124 / 0.028 | 0.027 / 0.025 | 0.019 / 0.019 | 0.018 / 0.017 | 0.177 / 0.083 |
| `k9_s0v92c_chain` (online, no profiler) | — | — | — | — | 0.327 / 0.129 |

* `t_cpu_sync` ≈ 20 ms (< 50 ms): pinned memory / batching of the two chains not indicated by this run.
* `t_data` is heavy-tailed (mean ≈ 5× median): occasional data stalls dominate the mean step time.
* Cache vs online Stage 0 (Chain): median step 0.093 vs 0.129 s (−28 %).
* These are single-GPU Stage 0 numbers; the Stage 1 numbers (where the 1.35–1.44× gap was measured) need the first
  cached Stage 1 run.

## Engineering fixes in this step
* `2850475`, `e6c7c38`: the step-time profiler assigned `self._bwd_hook_param = p0` (an `nn.Parameter`), which
  `nn.Module` registers as a policy-level alias of the first trainable parameter; parameters() changed order after BPP
  built the EMA and the first EMA step paired shadows with the wrong parameters (both first Stage 0 proj runs died at
  step 1: "size of tensor a (768) must match … b (0)"; a probe showed the same 826 parameters with index 1
  `obs_encoder._dummy_variable` → `_bwd_hook_param`). Now a plain dict `_prof_state = {param, handle}`, the hook
  handle is removed at the end of `run()`, and `test_profiled_step_keeps_parameter_order_and_ema_steps` (one profiled
  training step on a KSP9Policy: same named_parameters, no `_bwd_hook_param`, EMA steps, hook removed) fails on the
  pre-fix code at exactly that index. ksp9/tests 122 passed.

## Not done
* runbook 3b response (64-d projection) — blocked as above; needs a decision and an engineering switch.
* runbook 2 cross-check (G-a on the v92c checkpoints with `--world-cache` vs online `--patch-space proj`) — not run.
