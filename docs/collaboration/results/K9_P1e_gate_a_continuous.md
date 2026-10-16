# K9 P1e: G-a with the continuous task coordinate (spec §15.9, runbook Phase 1 addendum)

SSH executor, 2026-10-16 09:58 → 12:04 UTC (02:58 → 05:04 PDT). Code `cvpr27-dev` a87cc83 (continuous p = k + ρ,
threshold-free nearest-path localiser). **No retraining**: the v92c Stage 0 checkpoints of `K9_P1d_gate_a_v92.md`
(addendum). One G-a process per suite (g6 Chain, g7 Combination), then `k9_loc_errors.py` on the same runs. Outputs
`audit/k9_ga_v92c_p_{chain,comb}/`, `audit/k9_loc_v92c_p/`; copies in `results/K9_P1e/`.

## Headline

**Not passing: Chain frac(|dp| ≤ 0.25) = 0.807 (train) / 0.789 (held-out) < 0.85. Every other criterion passes on
both suites; Combination passes everything (0.907 / 0.928).** Per runbook: STOP, no tuning, Phase 2 not started (the
Stage 1 smoke `k9_s1_chain_smoke` and the BPP 2-epoch reference `k9_bpp2ep_chain` are prepared, not launched).

* The continuous coordinate removes the one-sided lag: Chain overshoot / undershoot (|dp| > 0.25) are now balanced,
  0.099 / 0.094 (integer k*: −1 errors were 83 %). Wrong plateau (|dp| ≥ 0.75) is 4.8 % / 4.9 %.
* Where Chain's far rows (|dp| > 0.25) lie: **edge band 60 %, mid transition 22 %, plateau interior 18 %** (train;
  held-out 51 / 27 / 22 %). Per class, the far fraction is edge 20 %, **mid 27 %**, plateau 14 % (train).
* K, edge recall and Jaccard are identical to v92c (same checkpoints).

## Localisation, §15.9.4 criteria (dp = p* − p_target)

| metric | Chain train | Chain held-out | Comb. train | Comb. held-out | criterion (train) | pass |
|---|---|---|---|---|---|---|
| median \|dp\| | 0.091 | 0.110 | 0.065 | 0.057 | report | |
| frac(\|dp\| ≤ 0.25) | **0.807** | **0.789** | 0.907 | 0.928 | ≥ 0.85 | **Chain no**, Comb. yes |
| wrong plateau frac(\|dp\| ≥ 0.75) | 0.048 | 0.049 | 0.022 | 0.000 | < 0.10 | yes |
| overshoot frac(dp > 0.25) | 0.099 | 0.076 | 0.059 | 0.049 | < 0.15 | yes |
| undershoot frac(dp < −0.25) (report) | 0.094 | 0.134 | 0.035 | 0.023 | — | |
| integer k* accuracy (reference) | 0.769 | 0.695 | 0.890 | 0.898 | — | |
| integer overshoot (reference) | 0.035 | 0.034 | 0.009 | 0.004 | — | |
| rows | 18 297 | 798 | 7 746 | 512 | | |

## Other G-a parts (unchanged from v92c, §15.8 K definition)

| metric | Chain train | Chain held-out | Comb. train | Comb. held-out | criterion | pass |
|---|---|---|---|---|---|---|
| K median detected / teacher | 2 / 2 | 3 / 3 | 2 / 2 | 2 / 2 | equal | yes |
| per-demo exact K | 0.889 | 0.880 | 0.994 | 1.000 | report | |
| edge recall | 0.936 | 0.915 | 0.933 | 0.970 | ≥ 0.8 | yes |
| Jaccard pause / speed | 0.918 / 0.890 | 0.953 / 0.898 | 0.891 / 0.935 | 0.847 / 0.933 | ≥ 0.8 | yes |
| Jaccard speed_0.5 | 0.930 | 0.919 | 0.954 | 0.947 | report | |

Each suite ran in its own G-a process, so each `gate_a.json` shows the other suite's K check as False (n/a); the verdict
above combines the two files. Chain's file: K, jaccard, recall, dp_wrong_plateau, dp_overshoot True; **dp_within
False**. Combination's file: all its own checks True.

## Where |dp| > 0.25 falls (`k9_loc_errors.py` dp_far_by_class)

Classes by the distance of the partner row to the nearest partner plateau edge (edge band ≤ 1 chunk; else mid
transition = phase T, plateau interior = phase P).

| | Chain train | Chain held-out | Comb. train | Comb. held-out |
|---|---|---|---|---|
| rows with \|dp\| > 0.25 | 3 533 | 168 | 722 | 37 |
| … edge band | 2 128 (60 %) | 86 (51 %) | 409 (57 %) | 23 (62 %) |
| … mid transition | 766 (22 %) | 45 (27 %) | 143 (20 %) | 10 (27 %) |
| … plateau interior | 639 (18 %) | 37 (22 %) | 170 (24 %) | 4 (11 %) |
| far fraction per class: edge / mid / plateau | 0.20 / 0.27 / 0.14 | 0.18 / 0.32 / 0.22 | 0.10 / 0.13 / 0.06 | 0.09 / 0.12 / 0.02 |
| rows per class: edge / mid / plateau | 10 872 / 2 881 / 4 544 | 487 / 140 / 171 | 3 924 / 1 064 / 2 758 | 247 / 82 / 183 |

(Rows with |dp| > 0.25: 18 297 × (1 − 0.807) = 3 533 for Chain train; the class counts add up to it.)

Observations (for the method owners, no action taken):
* Compared with the integer view (P1d addendum: 79 % of the wrong Chain rows at the edge band, mid-transition rows 88 %
  correct), the continuous view moves the problem: edge-band rows are mostly near (80 % within 0.25), while
  **mid-transition rows are the worst class (27 % far in train, 32 % held-out)** — ρ inside a transit is where p*
  and p_target disagree most. Combination shows the same ordering at about half the rate.
* Chain's errors sit mostly in the two-skill pairs: in the integer view 3 → 3 (prompt → partner K) pairs carry 64 % /
  83 % of the wrong rows (a per-class split of dp by K pair is not in the output).
* The Chain held-out split leans to undershoot (0.134 vs overshoot 0.076).

## Other
* `pytest ksp9/tests` on the server at a87cc83: **100 passed** (incl. the torch tests of the policy-side changes).
* Baselines: Chain BPP R1@256 running on g0–5 (ETA ≈ 15:00 UTC); M0_tempo Chain complete.
* GPU time of this step: ≈ 2 × 1.6 GPU·h (g6, g7).
