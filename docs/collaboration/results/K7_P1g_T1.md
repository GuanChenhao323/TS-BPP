# K7 P1g — T1/T2: key-drop probe on C0-full (v7.5, final EMA)

`k7_probes.py pdrop --kind ksp7 --legacy-v75 --run runs/k7_v75_C0full --ckpt .../latest.ckpt --clip p1b/clip_neighbours.json
--batches 100` at `9211092` (the `--legacy-v75` loader fix in that commit was needed: v7.5 checkpoints lack the v7.6
budget buffers). 100 training batches = 10 000 samples, fixed noise, posterior window. Volcano 1012 g4, 08:33–08:43 UTC.
JSON: `K7_P1g/T1_pdrop_c0full.json`.

**Bottom line:**
* Any single intermediate key can be replaced; dropping one costs almost nothing.
* The set as a whole is needed: dropping all of them costs +33 %, and ≈ 32 % of the goal read comes from intermediate keys.

| condition (vs all keys) | Δ loss, all (95 % CI) | Δ loss, late ∧ low-t |
|---|---|---|
| drop one key (mean over keys) | **+0.33 %** (0.26, 0.41) | +0.62 % |
| drop one key (worst key) | +4.5 % (4.2, 4.8) | +7.4 % |
| drop all event keys | +0.9 % (0.7, 1.1) | +1.0 % |
| drop all non-event keys | **+7.0 %** (5.6, 8.7) | **+18.2 %** |
| goal group only (all intermediate keys dropped) | **+33.5 %** (27.9, 40.1) | **+41.7 %** (early ∧ low-t +62.5 %) |

* Per key (867 keys):
  * mean Δ = +0.28 %;
  * event keys +0.46 %, non-event keys +0.24 %;
  * 10 % of keys exceed +1 %.
* Goal read: swapping the whole prompt gives Δ = +200 %, swapping only the goal group gives +137 %. **Share carried by the goal group = 68 %.**
