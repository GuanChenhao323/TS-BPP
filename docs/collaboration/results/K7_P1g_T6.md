# K7 P1g — T6: equal-count key subsets (ρ = 0.4) on C0-full

`k7_probes.py psubset --legacy-v75 --run runs/k7_v75_C0full --ckpt .../latest.ckpt --clip p1b/clip_neighbours.json --rho 0.4
--batches 100 --greedy-batches 10` (`efb2ad7`).
* Each subset keeps ⌈0.4 n⌉ keys + the last chunk; same 10 000 samples / fixed noise; Volcano 1012 g6, 09:10–09:21 UTC.
* JSON: `K7_P1g/T6_psubset_c0full.json`.
* **Not yet run:** the L_rec-greedy subset (`--greedy-sets`, needs the T5 rerun, in progress) and the E_geo @ 2 ep run. They will be added here.

| subset (40 % of keys) | Δ loss vs all keys, all (95 % CI) | late ∧ low-t | goal read Δ_ss (all keys: +200 %) |
|---|---|---|---|
| uniform | +4.0 % (3.3, 4.8) | +7.1 % | +186 % |
| events first | +4.1 % (3.3, 4.9) | +10.2 % | +182 % |
| non-events first | +4.5 % (3.8, 5.2) | +5.9 % | +187 % |
| random (5 draws) | +4.1 … +5.0 % (mean 4.6 %) | +6.9 … +8.6 % | +186 … +188 % |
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
