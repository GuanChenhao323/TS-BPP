# K7 P1g — T7: matched comparison, E_comp_A (one key) vs C0-full at the same progress

`k7_probes.py pmatch --run runs/k7_p1f_E_comp_A --ckpt .../latest.ckpt --ref-ckpt runs/k7_v75_C0full/checkpoints/ep4.ckpt
--ref-legacy-v75 --progress 0.307 --clip p1b/clip_neighbours.json --batches 100 --window posterior|prior` (`efb2ad7`).

Setup:
* E_comp_A latest = end of epoch 4 = 0.307 T (kept fraction 0.109).
* C0-full ep4.ckpt = 0.308 T (all keys, v7.5).
* The epoch-4 copy existed, so no substitution was needed.
* Same 100 batches / 10 000 samples and fixed noise for both. Volcano 1012 g4/g5, 09:10–09:21 UTC.
* JSON: `K7_P1g/T7_pmatch_{posterior,prior}.json`.

| window | Δ loss E_comp_A vs C0-full, all (95 % CI) | late | late ∧ low-t | early | C0-full goal read Δ_ss (swap) | E_comp_A goal read Δ_ss |
|---|---|---|---|---|---|---|
| posterior | **+3.1 %** (2.5, 3.7) | **+7.1 %** | +5.4 % | −1.8 % | +62.4 % | **+10.5 %** |
| prior | +1.4 % (0.9, 2.0) | +4.7 % | n/a | −2.6 % | +66.5 % | +8.6 % |

**Reading against the §9 rule** (E_comp_A > 5 % worse → keys genuinely needed; ≈ equal → "habit"):
* Overall: +3.1 % (posterior) / +1.4 % (prior). This is below the 5 % line, so on the overall cell the 33 % of T1 is mostly habit.
* The late phase is above 5 % (+7.1 % posterior).
* **The goal read collapses: +10.5 % vs +62.4 %, i.e. 0.17 × C0-full.** A one-key model fits the actions almost as well on average, but it reads the goal far less and does worse late in the task.
* My summary: "mostly habit for the average action loss; genuinely needed for the goal read and the late phase".
