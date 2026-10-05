# Locator calibration candidate domain mismatch

Status: paused for implementation alignment; no proposed fix applied.
Baseline: 451175016b217e818f50153977c03fcb274fe006 plus ENG-20261005-CONTRACT-03.

The existing runtime-calibration suite ran eleven tests; ten passed.
test_tolerated_entropy_overshoot_is_undefined_instead_of_an_empty_max failed.
Its input has normalized entropy 1.0000005 in both rows, within the fitter's
existing numerical input tolerance. The test expects no supported legal entropy
threshold; the fitter instead admits the observed value as a candidate.

The issue is not only a stale status assertion. A synthetic reproduction uses:

| Row | Target | Confidence | Normalized entropy | Weight |
|---|---|---|---|---|
| 0 | correct | 0.5 | 1.0000004 | 1 |
| 1 | incorrect | 0.5 | 1.0000005 | 1 |

fit_locator_thresholds selects max_locator_entropy=1.0000004 with Youden=1 and
status=defined_discriminative. BeliefConfig immediately rejects these returned
settings with: max_locator_entropy must lie in [0, 1]. The reproduction is an
API numerical contract example, not actual LIBERO predictions and not evidence
for the cause of earlier training failure.

Relevant source:
- implementation/tsbpp/runtime_calibration.py::fit_locator_thresholds: input
  tolerance admits tiny entropy overshoots; observed entropies are added to the
  candidate set without applying the runtime threshold domain.
- implementation/tsbpp/belief.py::BeliefConfig.__post_init__: locator entropy
  thresholds must lie in [0,1].

Proposed direction, awaiting user alignment: retain raw entropy values and the
existing input tolerance, but add only observed entropies inside [0,1] to the
candidate threshold set. Keep all other calibration objectives, completion
threshold fitting, valid observed-score candidates, targets and runtime guards.
An overshooting row remains unaccepted by legal thresholds, without clipping its
raw observation or relabeling it. Add targeted boundary regressions before the
remaining source/real-batch checks. Do not merely change the failing status assertion.

Exact machine evidence is in server_application_receipts/entropy_candidate_domain_issue.json.
No calibration implementation edit, real W batch, GPU/DDP test or new training
was performed after discovering this mismatch.
# Approved repair and actual regression receipt

Engineering revision: ENG-20261005-ENTROPY-04. The user approved filtering
observed entropy candidates to the inclusive deployment domain [0, 1].
The input tolerance, all admitted samples and their original entropy values,
labels and weights remain unchanged. Fixed grid, Youden objective, tie handling,
effect fitting and deployment checks remain unchanged.

The actual server source-module regressions passed: 115 tests total, including
9 new candidate-domain regressions, 11 runtime-calibration tests and 14 runner
tests. Legal-domain results were compared against the complete pinned baseline
module, and returned settings were passed to the actual BeliefConfig consumer.
This proves output-domain compatibility only. It does not establish calibration
reliability, physical effect recognition or the cause of historical failures.

Receipt: /home/guanchenhao/TSBPP_contract_fixes_20261005/server_application_receipts/real_module_regression_report.json
