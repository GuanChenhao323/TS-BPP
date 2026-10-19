# K11 Phase 2 item 3 — L2 7-ep Chain with `--ksp9-world-image masked_plate`: **NOT the intended condition (prompt side fell back)**

Executor (Opus), 2026-10-19 (PDT). `k10_chain` epoch-7 EMA, held-out Chain 10 × 50, seed 2, `r1_post_action`,
`--ksp9-world-image masked_plate --ksp9-plate-dilate-px 7` (0a54de5), `$AUD/k11_P2/plate_L2/`.

| condition | world view (current / prompt) | success |
|---|---|---|
| clean, reference (`$AUD/k10_P2/chain_ep7/clean`) | privileged robot-invisible render / same | 81.6 [78.6, 84.4] |
| clean, this run | **online plate** / **mask + fill fallback** | 81.2 [78.0, 84.2] |
| P2 8 cm, reference | privileged / privileged | 22.2 [19.0, 25.4] |
| P2 8 cm, this run | online plate / mask + fill fallback | 22.0 [18.8, 25.2] |

**Do not use these as the plate numbers.** `run.json` records the override correctly (`world_image masked_plate`, checkpoint
`invisible`) and the current-frame side used the online per-env plate. But the prompt side looks for `agentview_plate_256`
in the prompt HDF5 (`mask_path` = the canonical_256 file), and **the held-out Chain canonical_256 files have no plate renders**
(obs keys: `agentview_rgb_256`, `agentview_world_256`, `eye_in_hand_rgb_256`). `ksp9_prompt_world` then returns None and
eval_run falls back to "mask + fill" for the prompt world images; its `WARNING ksp9: …` line was removed by
`eval_suite.sh`'s `grep -v -i warning` filter, so the run looked clean. (Fixed: the filter now only drops robosuite / pygame
noise.) So this run = current side plate, prompt side robot-masked raw frames — a mixed condition. That the numbers equal
the privileged ones to ±0.4 says the L2 policy is insensitive to this mix, but it is not the non-privileged plate view of
spec §16.1.2.

**To run the real condition** the prompt-side `agentview_plate_256` renders are needed for the 10 held-out Chain tasks
(≈ 500 demos; the KSP9 runbook's "plate renders, post-G-b item 4", which were never produced on this storage as far as I can
find: no `*plate*` key in canonical_256 and no separate plate store). I can render them with the same per-env plate
function the eval uses (`_env_mask_and_plate`, dilate 7) by replaying the demos (the label generator's replay loop, CPU,
≈ 1 h for 500 demos) into `agentview_plate_256` of a copy of the held-out files, then rerun the two cells. Say if you want it.

## v2 — the real non-privileged plate condition (renders made 2026-10-19 14:10 PDT, Fable 90a2a23 item 5)

**Renders.** `k7/k11/render_plate.py`: per held-out Chain demo (10 tasks × 50 = 500) the stored states are replayed in
robosuite with an offscreen renderer; per frame the raw agentview rgb + the robot segmentation mask (raw render orientation =
the stored `*_256` orientation) update the background plate with `ksp9.plate.update_plate(dilate 7)` — the eval's online
rule (`_env_mask_and_plate`). Check: the rendered rgb equals the stored `agentview_rgb_256` (mean |Δ| 0.00 / 255 at 3 frames
of every demo, 500 / 500 rendered, 0 errors). Output `data/canonical_256_plate/<same relative path>`: one file per task whose
datasets are HDF5 external links to the canonical_256 file + the new `data/<demo>/obs/agentview_plate_256` (T, 256, 256, 3)
uint8 (no copy of the 40 GB). The eval maps `--image-root $DATA=data/canonical_256_plate`, so the prompt side reads the plate
renders and the current side the online plate; no fallback warning in either log (the eval_suite filter no longer hides them).

| condition | world view (current / prompt) | success |
|---|---|---|
| clean, reference | privileged / privileged | 81.6 [78.6, 84.4] |
| clean, v1 (above) | plate / mask + fill fallback | 81.2 [78.0, 84.2] |
| **clean, v2** | **plate / plate** | **79.0 [75.8, 82.0]** |
| P2 8 cm, reference | privileged / privileged | 22.2 [19.0, 25.4] |
| P2 8 cm, v1 | plate / fallback | 22.0 [18.8, 25.2] |
| **P2 8 cm, v2** | **plate / plate** | **21.8 [18.6, 25.0]** |

**Reading:** the non-privileged view costs L2 7-ep **−2.6 clean** (CIs overlap) and nothing under P2. Combination plate
renders: same script, after Screen A / B evals (CPU, ≈ 15 min with 16 workers on 0414).
