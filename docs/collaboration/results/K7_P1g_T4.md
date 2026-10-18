# K7 P1g — T4: which key survives the E_comp_A collapse

`k7_probes.py survivor --run runs/k7_p1f_E_comp_A --ckpt .../latest.ckpt --progress 0.307`.
* Setup: E_comp_A's last checkpoint (end of epoch 4, 0.307 T) after the budget flip; 3 280 training prompts; Volcano 1012 g5.
* JSON: `K7_P1g/T4_survivor.json`.

| quantity | value |
|---|---|
| mean kept fraction | 0.111 (one key per prompt) |
| survivor = first chunk | **100 %** |
| survivor = last chunk | 0 % |
| survivor is an event chunk | 5.1 % (event base rate 24.8 %) |
| median gate margin (top-1 vs top-2) | **0.0** |

* All gate logits are tied after the flip (≈ −12.5).
* The single "kept" key is just argmax's tie-break, i.e. the first chunk.
* It carries no selection signal; event chunks are under-represented relative to chance.
