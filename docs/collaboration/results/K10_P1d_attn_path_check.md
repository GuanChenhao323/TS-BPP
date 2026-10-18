# K10 P1d — attention path check (L4, L3): training forward == eval path; L4's sink collapse is learned, L3's low chunk mass is real

SSH executor, 2026-10-18 10:14–10:31 UTC, 1010 g0. Requested in Fable's Phase 1d addendum (the diagnostic proposed in
`K10_P1_issue_L4_sink_collapse.md`). Script: `k7/k9/diag/k10_attn_diag.py` (diagnostic only, not committed as a tool):
L4 / L3 epoch-2 EMA, 3 fixed TRAINING batches (`tools/ksp9/checks/k9_regression.build_data` on the run's resolved
config, augmentation as configured; batch = 100 queries sharing one prompt), attention mass by entry type
(sink / chunk / event) of every decoder layer, mean over queries, heads and layers:
- (a) `compute_loss` → `forward_train` → `read` in **eval mode** (deterministic prompt, no dropout);
- (a′) the same in **train mode** (stochastic prompt augmentation + dropout);
- (b) the **eval path** `obs_encoder.forward` = `compile_prompt(stochastic=False)` + `read`, with the current robot-invisible
  world image set as the eval runner does (`encoder.current_world_img` = the batch's query world render, normalised as
  `compute_loss`) and the current robot mask.

## Result (sink / chunk / event)
| model | batch | (a) forward_train, eval | (a′) train mode | (b) eval path | loss (a) / (a′) |
|---|---|---|---|---|---|
| L4 | 0 | 0.9997 / 0.0003 / 0 | — | 0.9997 / 0.0003 / 0 | 0.0229 / 0.0252 |
| L4 | 1 | 0.9991 / 0.0009 / 0 | — | 0.9992 / 0.0008 / 0 | 0.0241 / 0.0249 |
| L4 | 2 | 0.9992 / 0.0008 / 0 | — | 0.9992 / 0.0008 / 0 | 0.0241 / 0.0249 |
| **L4 mean** | | **0.9993 / 0.0007 / 0.0** | 0.9991 / 0.0009 / 0.0 | **0.9994 / 0.0006 / 0.0** | |
| L3 | 0 | 0.837 / 0.086 / 0.077 | — | 0.837 / 0.086 / 0.077 | 0.0236 / 0.0280 |
| L3 | 1 | 0.834 / 0.083 / 0.083 | — | 0.837 / 0.080 / 0.083 | 0.0236 / 0.0269 |
| L3 | 2 | 0.837 / 0.080 / 0.083 | — | 0.837 / 0.080 / 0.083 | 0.0237 / 0.0269 |
| **L3 mean** | | **0.836 / 0.083 / 0.081** | 0.833 / 0.083 / 0.084 | **0.837 / 0.082 / 0.081** | |

Per decoder layer, batch 0 ((a) = (b) to 3 decimals):
- L4: [0.998, 0.002, 0], then layers 2–6 all [1.000, 0.000, 0.000].
- L3: [0.877, 0.064, 0.059], [0.909, 0.040, 0.051], [0.857, 0.071, 0.073], [0.862, 0.059, 0.079], [0.834, 0.061, 0.104],
  **[0.685, 0.222, 0.093]** (only the last layer reads the chunks noticeably).

## Reading
1. **(a) = (b) for both models**: the training forward and the eval path give the same attention distribution on the same
   inputs, so there is no train / eval path inconsistency.
2. **L4's collapse is learned in training**: the sink mass is 0.999 already in `forward_train`, with a normal diffusion loss
   (0.023–0.025) — the policy fits the training demos without reading the prompt memory once the self-encoder is on.
3. **L3's low chunk mass is real**, not an artefact: chunk 0.08 / event 0.08 on training batches in every path (the 0.75 /
   0.11 / 0.14 measured on 50 eval trials is in the same range); the conclusion "A (paired split + events) makes the memory
   unreadable" stands as written.
