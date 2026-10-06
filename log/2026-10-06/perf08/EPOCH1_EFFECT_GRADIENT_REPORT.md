# Epoch-one effect-loss and gradient escalation: evidence for independent review

## Status and correction

This is a read-only diagnosis of the actual six-GPU W-CRPA Chain run, not a
proposed loss or supervision change. First epoch finished validation/full-state
publication on 2026-10-06 at 18:40:15 Asia/Shanghai. Training continues.

**Correction to the earlier chat:** joint/match is the weighted effect BCE in
this W path, NOT the CRPA cross-demonstration correspondence loss. The latter
is included in joint/progress. The original numerical records are unchanged.
Names alone are insufficient to identify a training objective.

Run:
/data/guanchenhao/ts_bpp/runs/ts_bpp_W_CRPA_chain311_7epochs_seed0_20261006_perf12_6gpu

Executed frozen source:
/home/guanchenhao/TS_BPP/run_sources/ts_bpp_W_CRPA_chain311_7epochs_seed0_20261006_perf12_6gpu

Actual source commit: de35cf56231335b002f02528ad1ea51213f65504.
The associated file SHA256 values are in epoch1_gradient_evidence.json.
This run uses checkpointed visual execution; later main/GitHub edits do not
change its frozen source. Source/config identities, including that distinction,
are included in epoch1_status_20261006.json.

## Measured quantities and their aggregation

The first and last 100 optimizer updates of epoch zero were sampled on each of
six ranks: updates 1-100 and 4255-4354, 1,200 actual JSON records.
Loss means below average the six per-rank window means. Global DDP gradient
norms are identical across ranks; do not add or count them as six independent
gradient measurements.

| Quantity | First 100 | Last 100 |
| --- | ---: | ---: |
| Weighted total training loss | approximately 1.861 | approximately 0.629 |
| Action diffusion loss | 0.867465 | 0.025658 |
| Locator loss | 1.198328 | 0.691555 |
| Effect BCE, logged as match | 0.674382 | 3.659668 |
| CRPA progress loss | 1.585873 | 1.196892 |
| Boundary loss | 6.455708 | 0.483461 |
| Pre-clipping full parameter gradient norm | 5.689505 | 1354.530807 |
| Verifier parameter gradient L2 | 0.239434 | 946.936829 |

All gradient-group finite flags in these 1,200 sampled records are true.
This does not mean every unsampled update was independently audited.
The whole-epoch logged training average 0.376943 is rank zero's mean of
training batch totals. It is not the last-window mean or a support-weighted
six-rank validation metric.

Whole-validation raw-model total loss: 0.584859. Raw validation effect BCE:
3.444838; action: 0.026518; locator: 0.944934; progress: 0.704393.
Validation is measured before EMA swap. The save contains full EMA state,
but these numbers are not EMA validation or robot success.

### The final update is not the largest event

At step 4354: full gradient norm 2533.644043; verifier group L2 2528.007867;
evidence encoder L2 121.326115; verifier largest coordinate magnitude 2528.
The verifier accounts for about 99.6 percent of the squared full gradient
norm in this particular update.

At step 4339, however, full norm is 45127.71875 and verifier L2 4808.034247.
The verifier is NOT the dominant group in squared-norm terms there.
The existing log only gives L2 for verifier/evidence and presence/finite flags
for other groups; it cannot identify the other dominant group.
Do not generalize the final-update attribution to every spike.

Other recorded peaks: step 4346 norm 6105.866211 and verifier L2 5920.013950;
step 4340 norm 5691.011719 and verifier L2 5685.377982.
Per-rank losses/source IDs/denominators and exact values are retained in the
compressed window records.

### Denominators did not uniformly shrink

Rank-zero mean effect denominator increased 13.63349 -> 26.38061; its minimum
in the two windows increased 0.117323 -> 0.973407. The other five ranks also
have larger mean denominators in the late window. Individual sparse supports
still differ. A blanket claim that tiny denominators caused the growth is not
supported by these summaries.

## Actual objective and gradient route

Frozen-source locations (same files exist at the actual source commit):

- implementation/tsbpp/structured_training.py::JointStructuredDiffusionPolicy._weak_progress_auxiliary:
  creates detached W targets, retains query/evidence/reference eligibility,
  calls weak_locator_effect_loss and returns its match denominator.
- implementation/tsbpp/progress_alignment.py::weak_locator_effect_loss (line 591):
  valid effect entries with positive weights use FP32 BCEWithLogits; effect
  soft targets and weights are detached. The weighted BCE is returned as match.
- implementation/tsbpp/evidence.py::PromptEffectVerifier.forward (line 123):
  interactions read execution evidence through transformer decoder compare;
  score MLP emits valid transition logits.
- implementation/tsbpp/structured_training.py::JointStructuredDiffusionPolicy.forward:
  merges the W auxiliary objective with action, invariance, selection, progress,
  boundary and requirement-consistency objectives.
- implementation/tsbpp/joint_workspace.py::backward_training_batch (line 199):
  gathers parameter diagnostics after joint backward and before native clipping.
- implementation/tsbpp/gradient_diagnostics.py::effect_gradient_diagnostics:
  measures existing parameter gradients, NOT a separate effect-only backward.
- implementation/tsbpp/native_training_workspace.py (lines 474-488):
  joint backward -> Accelerate global norm clipping -> AdamW -> scheduler;
  EMA is updated afterward.

On active effect entries:
L_effect = sum(w * BCEWithLogits(z,y)) / sum(w), with detached y and w.
For independent logits, dL/dz = w/sum(w) * (sigmoid(z)-y).
Its absolute value is bounded by w/sum(w) before the configured joint coefficient.
Large PARAMETER gradients therefore require examining the upstream Jacobian,
other joint-objective routes to verifier parameters, and actual execution;
large BCE values alone do not imply the logit derivative becomes unbounded.
Target-side detachment must stay intact during diagnosis.

## Why clipping does not settle this

The approved global clip norm is 0.3. At the final update the approximate
multiplicative factor is 0.3/2533.644 = 1.184e-4; at step 4339 it is
0.3/45127.719 = 6.648e-6. This scales all parameter gradients participating in
the global clip, including otherwise modest action/localization gradients.

Finite gradients show numerical executability. They do not show useful
gradient balance, physical effect grounding or effective convergence.
AdamW moments and normalization mean these factors are not literal equivalent
learning-rate multipliers or direct predictions of parameter-step size.
The log field grad_norm_clipped is min(pre_clip_norm, configured_limit);
it is not an independently recomputed post-clipping norm.

## Evidence missing, and questions to investigate

No exact per-update admitted effect logits, soft labels or weights are saved
in these production training rows. Detailed calibration arrays are eval-only.
The records include query/prompt/task/source identities and effective denominators.
They do not include every intermediate activation, per-update RNG snapshot,
a checkpoint immediately before step 4339/4354, or complete per-parameter
gradients for every step. Historical update replay is therefore not proven.

The epoch-one complete state contains raw parameters, AdamW state, scheduler,
full EMA, counters and six-rank RNG. It can support a NEW explicitly labeled
zero-update diagnostic at that state; it cannot be passed off as the exact
historical spike.

Independent review should answer, without changing training semantics:

1. Which named verifier parameter and other group dominate each new reproduced
   spike? Separate effect-only, action/invariance and full-objective gradients
   using the same source batch and state, preserving target detach.
2. Are logits/decoded features/parameter or AdamW moment norms growing? What are
   the supported target distribution, reference ages, denominator and weak-target
   confidence for the actual problematic source rows?
3. Is the actor/lookup route contributing a large verifier Jacobian? Do not
   infer an effect-only cause from the name effect_gradient_diagnostics.
4. Are changes specific to task, sources, number of predicted transitions,
   support masks or backward routing? Compare successful and spike batches.
5. Does FP32 vs the existing mixed-precision route, with identical function
   inputs, reveal a numerical derivative issue? Do not change the scientific
   objective, detach, masks, or normalization to force a smaller number.
6. Is the evolving W pseudo-target statistically meaningful and stable?
   This is a scientific question separate from PERF15 execution equivalence.

## Files for the reviewing AI

- EPOCH1_EFFECT_GRADIENT_REPORT.md: this corrected interpretation.
- epoch1_status_20261006.json: original small runtime/state/metric snapshot.
- epoch1_gradient_evidence.json: frozen source hashes and per-rank summaries.
- epoch1_gradient_windows.jsonl.gz: 1,200 original metric/gradient/source records
  with rank/window annotations; visual tables omitted.
- epoch1_gradient_windows_manifest.json: compressed/raw hashes, sizes and scope.
- epoch1_diagnostics_20261006.png: original window plot; label Match is the raw
  log key and should be read as effect BCE, as corrected above.
- epoch1_status_20261006.md: earlier inspection retained as history; its wording
  about cross-demonstration match must be interpreted using this correction.

Full logs/checkpoint payloads stay on the server. No loss, threshold, scientific
configuration or running frozen process was changed for this report.
