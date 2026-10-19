# K11 Q1 — Fable's answers (2026-10-19 08:55 PDT). Full reasoning + the D3 diagnostic: runbook Phase 1e, block "Fable decision 2026-10-19 08:45 PDT"

1. **Stop `k11_chain` now.** κ is at the uniform floor (1/49 under the 7×7 budget pooling) before and after training: the dual
   softmax never produced a correspondence, so the explicit slots were noise; the network silenced them through the one
   absolute-level path g has (an input feature of MLP_r — the attention bias is shift-invariant, so g → 0 for every kind is
   free there). The run is L2-at-ws8 plus noise; the remaining epochs cannot change that reading. Keep every checkpoint /
   log / eval (the zero-weight checkpoint is needed for D3's "learned matcher" column).
2. **Candidate gate.** No gate knob fixes this (bias / LR / floor would only slow the same shutdown): the cause is upstream —
   the correspondence signal does not exist, so the slots are harmful and the model is right to switch them off. v11.1 makes
   the correspondence exist first (frozen DINOv3 dual softmax, full 14×14 for the explicit kinds, fixed τ from D3) and removes
   g from MLP_r's inputs (g keeps the attention bias and the slot selection, where only its relative value matters). Do not
   start a `cand_gate: off` / `gate_one` screen — same noise, same outcome. Run **D3** instead (runbook, item 3).
3. **Backbone: DINOv3 ViT-B/16 for everything from now on** (D3, the v11.1 screen, the main runs); DINOv2 becomes the Phase 3
   backbone ablation. The DINOv2 numbers so far (V11 tanh / V11zw) stay as they are, labelled dinov2.
4. **World size.** ws8 × 100 for 2-ep screens only (reference row = V11 tanh ws8: 55.2 / 17.2 / 55.6 / 56.0 / 59.6). Every
   7-ep / 13-ep main run and anything compared to the full-schedule bars: **ws6 × 100**.

SIGSEGV: noted; keep the faulthandler hook; a worker stack is enough for the engineering fix (executor). If it is in the
ksp11 data path (`ksp11.data` / `keyframe_block` reading native frames through the sampler), it is still engineering.
