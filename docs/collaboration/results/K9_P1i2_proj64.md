# K9 P1i′: proj line with the 64-d per-patch projection — Chain localisation still below 0.85

SSH executor, 2026-10-17 03:04 → 05:48 UTC, 0414 g6 / g7. Code e7bc722 (`--localizer-proj-dim` CLI).

* **Cache** `world_cache_v95_p64`: built (4 shards), manifest, `verify` passed (`--localizer-proj-dim 64`).
* **Stage 0 proj-64** `k9_s0v95p64_{chain,comb}` (`ksp9_stage0`: `patch_space: proj`, `localizer_proj_dim: 64`,
  `world_source: cache`, `world_cache_root …v95_p64`): both complete, 0 online-fallback warnings.
* **G-a** (`--world-cache …v95_p64 --dp-ref object`, online phase):

| metric | Chain train | Chain held-out | Comb. train | Comb. held-out | gate (train) |
|---|---|---|---|---|---|
| **frac(\|p* − p_obj\| ≤ 0.25)** | **0.839** | **0.782** | 0.923 | 0.973 | ≥ 0.85: **Chain no** |
| (16-d proj, P1i) | 0.836 | 0.770 | 0.915 | 0.963 | |
| (full 768-d, P1h) | 0.877 | 0.885 | 0.923 | 0.965 | |
| wrong plateau | 0.065 | 0.115 | 0.019 | 0.000 | < 0.10: yes (train) |
| overshoot | 0.095 | 0.136 | 0.046 | 0.016 | < 0.15: yes |
| edge recall | 0.872 | 0.802 | 0.923 | 0.950 | ≥ 0.8: yes |
| Jaccard pause | 0.903 | 0.897 | 0.883 | 0.817 | ≥ 0.8: yes |

Widening 16 → 64 dims moves Chain by +0.003 / +0.012: the projected patch space loses something the 768-d space keeps
that is not the projection width. Per runbook: not passing → report, no tuning. The main runs were to use proj-64 (cache);
the online `full` space (P1h, 0.877) is what the v9.6 smoke used. Decision for Fable / Opus.
