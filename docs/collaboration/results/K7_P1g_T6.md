# K7 P1g — T6: equal-count key subsets (ρ = 0.4) on C0-full

`k7_probes.py psubset --legacy-v75 --run runs/k7_v75_C0full --ckpt .../latest.ckpt --clip p1b/clip_neighbours.json --rho 0.4
--batches 100 --greedy-batches 10` (`efb2ad7`).
* Each subset keeps ⌈0.4 n⌉ keys + the last chunk; same 10 000 samples / fixed noise; Volcano 1012 g6, 09:10–09:21 UTC.
* JSON: `K7_P1g/T6_psubset_c0full.json`.
* L_rec-greedy row: `--greedy-sets p1g/T5_rec_oracle.json --greedy-batches 0` (0414 g6, 10:16–10:26 UTC), JSON `K7_P1g/T6_psubset_c0full_lrec.json`.
* **Not yet run:** the E_geo @ 2 ep run. It is queued after E_geo's G-a probes.

| subset (40 % of keys) | Δ loss vs all keys, all (95 % CI) | late ∧ low-t | goal read Δ_ss (all keys: +200 %) |
|---|---|---|---|
| uniform | +4.0 % (3.3, 4.8) | +7.1 % | +186 % |
| events first | +4.1 % (3.3, 4.9) | +10.2 % | +182 % |
| non-events first | +4.5 % (3.8, 5.2) | +5.9 % | +187 % |
| random (5 draws) | +4.1 … +5.0 % (mean 4.6 %) | +6.9 … +8.6 % | +186 … +188 % |
| **greedy on L_rec (T5 greedy_sets)** | **+3.8 %** (3.0, 4.8) | +9.9 % | +190 % |
| **greedy on the action loss** (first 10 batches; upper bound) | **+0.4 %** (per batch −1.6 … +2.4 %) | — | — |
| goal group only (0 intermediate keys) | +33.5 % (27.9, 40.1) | +41.7 % | +137 % |

Reading:
* **Count matters most.**
  * 40 % of the keys recover 86 % of the gap between "goal only" and "all keys".
  * Any rule-based 40 % subset costs +4–5 %.
  * The goal read stays at ≈ 93 % of the all-key value.
* **Which keys matters for the last 4 %.** A 40 % subset chosen greedily on the action loss is almost lossless: +0.4 %, closing 91 % of the random gap on the same batches.
  * Caveat: it is chosen and scored on the same batches, so it is an optimistic upper bound.
  * Uniform and event-based rules do not find it; uniform is the best rule, only 0.6 pt better than random.
* Event-first is the worst rule in the late ∧ low-t cell (+10.2 %), in line with T1: non-event keys carry more of the late-phase information than event keys.

## Launch rule for E_comp_C (runbook Phase 1g step 3, round 6)

| condition | value | result |
|---|---|---|
| L_rec-greedy row ≤ uniform row (+4.0 % here; the runbook quotes +4.5 %) | +3.8 % | ✓ |
| T5 greedy_vs_random ≤ 0.8 | 0.68 | ✓ |
| L_rec-greedy in late ∧ low-t worse than events-first (> +8 %) → rec 0.2 | +9.9 % vs events-first +10.2 % | not worse than events-first, but above the literal +8 % |

**Choice: `E_comp_C` (rec_weight 0.5).**
* I read the third row as "worse than events-first", and it is not.
* If the +8 % is meant as an absolute threshold, the rule gives `E_comp_C_rec02`. That is a planner decision; E_comp_C has not started yet, because no 6-GPU block is free.
