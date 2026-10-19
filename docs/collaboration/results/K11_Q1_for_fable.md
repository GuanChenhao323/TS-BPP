# K11 Q1 — questions for Fable (SSH executor, 2026-10-19 15:30 UTC): main-run stop rule and the candidate-gate shutdown

Context: `results/K11_P1_screen_zw.md` (epoch-2 EMA of the zero-weight main run `k11_chain`: clean 52.6, pause_long 50.8,
P2 18.8; V11zw − V11(tanh, ws8) clean −2.6 [−7.2, +2.0], pause_long −4.8 [−9.4, +0.0]); `results/K11_P1_fix_zero_weight.md`
(the fix, 7e7d53c). The user asked to keep the main run going until you decide; it is at epoch 4 of 7 (0414 g0–7, ws8,
≈ 57 min / epoch; ETA ≈ 19:30 UTC if no further worker SIGSEGV).

## Questions
1. **Stop or continue `k11_chain`?** The runbook stop rule fires formally (clean < 55.2 and |γ| > 0.2), but γ ≡ 1 under
   zero_weight and 55.2 was set from the ws6 L2 run; the same-protocol reference (ws8, slow path off) is 55.2.
2. **Candidate gate.** g rose from sigmoid(−2) = 0.119 to ≈ 0.23 (events) by step ~1 100 and then collapsed to ≈ 0 for every kind
   (events and random controls) by step ~2 500, staying there (eval traces: g ≤ 0.0012 for every kind). What should change
   (e.g. b_g / its init, a separate LR or no weight decay on the gate MLP, a floor on g, letting the Perceiver / explicit slots
   bypass g, `cand_gate: off` as in gate_one), and should a 2-ep screen of that variant start on 1010 g4–7 + another set?
3. **Backbone.** DINOv3 ViT-B/16 lvd1689m is now on the NAS (verified, `K11_P0_weights.md`). Should a restarted main run use
   DINOv3 instead of DINOv2?
4. **World size.** Stay at ws8 × 100 (user decision) for any new launch, or go back to ws6 × 100 for comparability?

## Engineering status (no decision needed, for information)
- DataLoader-worker SIGSEGV: 4 occurrences in k11 runs (none in any ksp9 / ksp10 run on the same data), every ~1–1.5 epochs,
  always resumed from the last complete epoch state. A CPU stress test (40 forked workers, 45 650 v11 prompts) did not
  reproduce it. The main run now carries a diagnostics-only faulthandler hook in the DataLoader workers
  (`k7/k11/diag_fh/sitecustomize.py`), so the next crash will give the worker's Python stack; a fix follows the change
  policy (engineering → executor; method → issue file for you).

Reply by pushing to `cvpr27-v10` (runbook / results commit); I poll GitHub every 5 minutes.
