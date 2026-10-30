# K11 paper figures — M9 generators run on the server (executor, 2026-10-30)

- Code: `BPP_cvpr_k13` (3c6acd7), `tools/ksp11/figs/paper_figs.py`.
- Server output: `$AUD/paper_figs/`. PNG + PDF copies are in `results/figs/paper/`.
- Each figure comes in 1-column (3.25 in) and 2-column (6.875 in) widths.
- Server test: `test_figs.py` 22 passed (h5py present).

## Fonts
- The server has no Times New Roman / Nimbus / TeX Gyre Termes / Liberation, so every PDF falls back to **STIXGeneral-Regular**, embedded as a subset (`CZRBLR+STIXGeneral-Regular`).
- **Type 3 fonts: 0** in all 12 PDFs.
- `pdffonts` is not installed on 0414. I checked with a byte scan of `/BaseFont` and `/Subtype /Type3`.

## Printed counts

| figure | input | counts |
|---|---|---|
| `reloc` | `results/data/K11_7ep_aug_cells.json` | independent: 4 lines, 4 bands, 3 no-aug refs, points 0 / 3 / 5 / 8 cm for all 4 runs; relational: 4 lines, 4 bands, 0 refs, points 0 / 3 / 5 cm; nothing skipped |
| `direction` (ind) | `K11_7ep_aug_split.json` | 5 cm: 12 bars, n toward / sideways / away = 108 / 289 / 103; 8 cm: 12 bars, n = 92 / 300 / 108 |
| `direction_rel` | same, `--mode rel --distances 0.03 0.05` | 3 cm: 12 bars, n = 121 / 263 / 116; 5 cm: 12 bars, n = 112 / 291 / 97 |
| `tempo` | `K11_7ep_aug_cells.json` | 17 bars; blank `k11G_l2_aug7_w1`: speed_0.5 / mixed / retry (cells not run, as expected) |
| `progress_wine_top_drawer` | L2-aug vs BPP-aug, reloc 5 cm, `open_the_top_drawer_and_then_put_the_wine_bottle_on_top_of_the_cabinet`, init 10 (L2-aug success, BPP-aug failure; same prompt `…selected_view/…::demo_0`) | 16 chunks, 46 calls, `p_src` = `ksp10_p_t`, `p_map` = `ksp_compiled.p` (as M9 expects), sub-task completion at env steps 57 / 170 / 272, 2 heat rows, compare p line off (BPP has none) |
| `aug_bowl_stove_wine` | source `canonical_256/…/put_the_bowl_on_the_stove_and_then_put_the_wine_bottle_on_top_of_the_cabinet_demo.hdf5` demo_0, child `canonical_256_aug100/…` `demo_0_aug04` | caption "relocated akita_black_bowl_1 by 8 cm (Δx = −7.0 cm, Δy = +3.8 cm), toward the robot, independent"; 1 arrow, 2 rings, 2 zoom insets, 0 arrows too short; blank `Source:320` (the source ends at t = 314) |
| `corr` | — | after F13 (needs a v13 trial + its heat file) |

## How the pair for `progress` was chosen
- At reloc 5 cm, 82 task / init pairs have L2-aug succeeding and BPP-aug failing with the same prompt. I took a short one.
- In this trial, L2-aug's p_t falls back to ≈ chunk 4.5 at env step ≈ 185 (right after sub-task 2 completes) and climbs again to chunk 14.5 by ≈ 290.
- BPP-aug's attention argmax stays on chunk 2 for almost the whole episode.
