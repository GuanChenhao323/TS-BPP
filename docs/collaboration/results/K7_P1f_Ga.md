# K7 P1f — gates G-a (E_geo) and G-a′ (E_geo_noise)

2-epoch smokes (Combination, R1 selection, seed 0, ws1, hard negatives, `--stop-after-epoch 2`):

| run | code at prepare | machine | trained |
|---|---|---|---|
| `E_geo` | `ca8d33a` (pre round 3) | 0414 g7 | 05:47–10:06 UTC |
| `E_geo_noise` | `0ae140d` | A100 g3 | ≈ 05:55–09:35 UTC |

Read-outs:
* Probes at the 2-epoch checkpoint (progress 0.154): P-a″ posterior and prior window, P-b′, P-c′ (same 200 batches / fixed noise as BPP@2ep and C0).
* **L_fit (held-out)** comes from the new `k7_probes.py peq` (`f704512`): one fresh random similarity per camera per prompt, never drawn in training, 200 prompts, eval mode.
  * The training log cannot give it: L_eq ran on odd steps and logs were written on even steps, so `l_eq_*` was never logged (fixed in `4f5ab62` for future runs).
  * `E_geo` predates round 3 (L_eq every step), so its log has `l_eq_fit` too.

| metric | **E_geo** | **E_geo_noise** | G-a target |
|---|---|---|---|
| agentview conf (last decile) | 0.637 | 0.665 | ≥ 0.25 |
| agentview static_map mean | 0.96 | 0.961 | ≥ 0.7 |
| tie signature (static map one-hot / constant θ) | no (θ_av 0.996, not constant) | no (θ_av 0.994) | none |
| wrist bottom-centre 3 cells | 0.914 | 0.879 | ≥ 0.6 |
| θ wrist (P-c′) | 0.987 | 0.985 | — |
| P-a″ Δ_ss(late ∧ low-t), posterior (95 % CI) | **+87.4 %** (76.8, 98.6) | +72.1 % (63.1, 81.6) | ≥ 0.9 × C0 = 68.9 % |
| prior window Δ_ss / leak | +86.9 % / 0.0 % | +71.9 % / 0.0 % | — |
| cell loss / BPP@2ep (late ∧ low-t) | 1.006 | 1.022 | ≤ 1.03 × C0 (C0 = 1.000) |
| **L_fit held-out (peq)** | **0.0153** (0.0145–0.0161) | **0.0199** | < 0.05 |
| l_eq_fit in the train log, last decile | 0.0215 | (not logged) | — |
| P-b′ early nearest-after | 22.7 % | 23.7 % | (judged at ≥ 0.4 T) |
| S_hard d0 → d9 | 0.007 → 0.91 | 0.007 → 0.73 | — |

## Verdicts
* **G-a: PASS (E_geo).** Every geometry and read criterion holds; L_fit = 0.015. L_eq (+ H′) keeps the relational path alive, in contrast to the agentview collapse of C0 / C-nec / C0-full in P1e.
* **G-a′: FAIL on the read (noise not adopted).** E_geo_noise's clean read is 0.82 × E_geo's (+72.1 % vs +87.4 %; the gate needs ≥ 0.9 ×). Its loss is 1.016 × E_geo (≤ 1.03 ✓).
  * The CIs overlap, and this is one seed.
  * Per the runbook the key-pose noise does **not** go into the full-data run (`S2_nc`, not `S2_nc_noise`).
  * This changes nothing that is running: S2_nc has no noise.
  * The noise's own purpose (recovery / UMI robustness) is not measured by this gate. If the planner wants it, a P1–P4 comparison of the two checkpoints would decide it.
