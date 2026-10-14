# K7 P1g — T5: prompt self-reconstruction oracle (rec_oracle) on Combination

`tools/ksp7/checks/rec_oracle.py --run runs/k7_v75_C0full --out p1g/T5_rec_oracle.json` (`efb2ad7`, CPU, 16 threads;
Volcano 1012, 09:10–10:14 UTC).
* The first T5 run (old code, without greedy sets) was stopped when `efb2ad7` arrived and replaced by this full run.
* Setup: a reconstructor trained per key set (3 000 steps; 20 % held-out prompts) re-generates the whole demonstration's actions from the kept keys only. Key sets have ρ = 0.4 except `all`.
* JSON: `K7_P1g/T5_rec_oracle.json`; it includes `greedy_sets`, which T6 uses.

| key set | reconstruction error, train | **test** | vs random mean |
|---|---|---|---|
| all keys | 0.152 | **0.173** | 0.66 |
| **greedy on L_rec (40 %)** | 0.143 | **0.176** | **0.68** |
| uniform (40 %) | 0.169 | 0.208 | 0.80 |
| events (all event keys) | 0.184 | 0.220 | **0.85** |
| random (40 %, 5 draws) | 0.203–0.205 | 0.258–0.264 (mean 0.261) | 1.00 |

* `greedy_vs_random` = **0.68**, which meets the rule's ≤ 0.8. A greedy 40 % subset reconstructs the demo almost as well as all keys (0.176 vs 0.173).
* `events_vs_random` = 0.85. Event keys are only slightly better than random and worse than uniform (round-6 decision: event recall is reported, not gated).
