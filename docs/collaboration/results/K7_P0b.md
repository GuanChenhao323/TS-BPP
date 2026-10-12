# K7 P0b — re-check after the P0 decisions (KSP v7.2)

Executor run, 2026-10-12, source `cvpr27-dev` @ `33ded91` (server `$CODE=/home/guanchenhao/BPP_cvpr`, env as K7_P0).
**Status: ALL PASS → continuing with Phase 1 (smoke).**

| check | command (in `$CODE/implementation` unless noted) | result |
|---|---|---|
| pure KSP | `pytest -q ksp/tests ksp7/tests -k "not server"` | **193 passed** (was 190; +3 prompt-plan tests) |
| KSP7 server + tagged subset | `pytest -q ksp7/tests/test_ksp7_server.py ksp/tests/test_tagged_subset_server.py` (1 GPU) | **27 passed** = 24/24 server (incl. `test_cumulative_link_properties`, `test_bf16_cuda_end_to_end`) + 3 |
| eval | `KSP_BPP_ROOT=$BPP_ROOT pytest -q ksp/tests -k eval` | **92 passed** |
| data check c (R1 domain) | `tools/ksp7/checks/k7_p0_data_checks.py --run runs/k7_p0check_S2_comb --skip a,b,d` (default `--c-time-protocol r1_post_action`) | **PASS** on 3 demos: actions, `ksp7_n` / `post_index` / `event_index`, changepoint and all obs equal |
| data check a | same script `--skip b,c,d` | **PASS** on 5 batches (table below) |
| frame uniqueness scan | `plan_prompt` on 300 random Combination training prompts (identity) | **0 prompts with a duplicate frame**; 2848 chunks, 689 events, 104 events reuse the chunk's first frame |

Check a after the fix (same 5 batches as K7_P0; F = n + new event frames (+1 last step)):

| batch | n | event frames (P0 → P0b) | F (P0 → P0b) |
|---|---|---|---|
| …wooden_cabinet → next_to_plate_3 | 12 | 4 → 2 | 16 → 15 |
| …stove → next_to_cookie_box | 9 | 5 → 4 | 14 → 11 |
| …cookie_box → next_to_plate_2 | 11 | 10 → 8 | 21 → 16 |
| …next_to_cookie_box → on_stove | 12 | 3 → 2 | 15 → 15 |
| …wooden_cabinet → on_ramekin | 14 | 6 → 6 | 20 → 17 |

(The prompt warp is random per item, so n / events of a batch are not strictly comparable between the two runs; the
uniqueness scan above is the deterministic check.)

Artifacts: server `/data/guanchenhao/ts_bpp/k7/{logs/p0b_*.log, p0b_a/, p0b_c/}`. GPU ≈ 0.01 h. No code changes in P0b.
