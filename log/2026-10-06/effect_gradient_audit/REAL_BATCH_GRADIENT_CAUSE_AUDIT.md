# Epoch-one effect-gradient attribution: real TRAIN tensors and bounded next step

Date: 2026-10-06. Status: diagnosis completed; no TS production implementation, objective, threshold, learning rate, or optimizer state changed.

## 1. Outcome

Two independently demonstrated problems must be kept separate:

1. The past comparison reference is history-decorated before entering a progress encoder whose prompt/current inputs are native observation features. This is a representation contract violation. Changing only that reference view alters actual detached W effect targets by up to 0.991945 in these batches.
2. At the preserved epoch-one raw weights, the effect network produces very large activations and relies on one positive score-hidden channel. The maximum Verifier gradient is `obs_encoder.verifier.score.2.weight[0,89]` in all three diagnostic batches. Current Verifier FP32 replay retains the large activation; converting this module to FP32 alone is not a demonstrated remedy.

The weighted BCE derivative, final scalar bias bound, and direct loss routes pass. Production backward and an independent full-graph reference produce identical Verifier gradients over 19,100,673 coordinates in each batch. These results narrow the current sampled failure to representations and network activation scale rather than the tested BCE normalization or local backward implementation. They do not attribute every historical spike or certify DDP correctness on every batch.

![Actual captured activation and effect-gradient evidence](REAL_BATCH_GRADIENT_CAUSE.png)

## 2. Actual experimental provenance

- Existing formal run: `/data/guanchenhao/ts_bpp/runs/ts_bpp_W_CRPA_chain311_7epochs_seed0_20261006_perf12_6gpu`.
- Original frozen source: `/home/guanchenhao/TS_BPP/run_sources/ts_bpp_W_CRPA_chain311_7epochs_seed0_20261006_perf12_6gpu`; previously recorded commit `de35cf56231335b002f02528ad1ea51213f65504`. The diagnostic checks every frozen implementation-file hash specified by the actual configuration.
- Preserved complete epoch-one raw/optimizer/scheduler/EMA/RNG state: `/data/guanchenhao/ts_bpp/audit/perf08_20261006/perf15_epoch1_state/epoch_000001`.
- State identity: `c38ac7dc350edd70577dea9a7b99214de0a4598acaa8ac4e6f5f4d619360beb3`.
- Actual configuration SHA256: `5e102f8440f27c4f8a6d6a135065dead5dd5afe98fcf98347bfacd54c2ad52cd`.
- Isolated diagnostic execution source: `/data/guanchenhao/ts_bpp/audit/perf08_20261006/perf15_source`, based on the already validated execution-only PERF15 commit `5eb08d662ee1f290de36b56471ad280c24ae5e58`. Old W reference semantics remain intact in the measured losses.
- Final detailed outputs: `/data/guanchenhao/ts_bpp/audit/perf08_20261006/epoch1_effect_gradient_3batch_v4`.
- Three real TRAIN batch100 calls, U=1, native sparse history, real independent A/B/C sources, epoch-one raw parameters, physical GPU 7. No optimizer is constructed or called. All three sampled predicted prompt structures have one transition; this is not a test of every transition-count case.
- Actual prompt interactions are `[100,1,8,768]`; execution evidence is `[100,4,768]`. Capture uses the production preparation, objective receiver, W loss arguments, masks and backward path. No labels are reconstructed for the measured losses.
- These are new local diagnostic batches at a saved checkpoint. They are not exact replays of historical updates 4339 or 4354, and are not six-rank gradient attribution.

## 3. Actual gradient-route checks

The actual configured match coefficient is 0.1. The captured derivative agrees with `coefficient * w / max(sum(w),eps) * (sigmoid(z)-y)` on retained support. Targets and weights remain detached.

| Real batch | Effect BCE | Maximum Verifier coordinate magnitude | Full gradient L2 | Final scalar bias magnitude | Maximum logit derivative error |
|---|---:|---:|---:|---:|---:|
| 00 | 0.228774 | 48.25 | 48.256486 | 0.000660 | 3.64e-12 |
| 01 | 5.731188 | 1208 | 1208.029266 | 0.017090 | 5.82e-11 |
| 02 | 12.211169 | 2576 | 2576.304877 | 0.033447 | 2.33e-10 |

Every maximum above is `obs_encoder.verifier.score.2.weight[0,89]`. Bias and logit-L1 bounds pass. The actual BCE can be worse than the constant probability-0.5 baseline, 0.693147; this does not measure physical-effect accuracy.

Direct Verifier parameter gradients from action, invariance, locator, selection, boundary, progress and requirement-consistency losses are exactly zero in these calls. The weighted match loss accounts for the Verifier gradient; shared representations can still change indirectly across training updates.

For every batch, production versus independent direct backward has zero mismatching Verifier coordinates, zero maximum absolute difference, and identical ending RNG. This comparison is local and does not prove the behavior of historical distributed updates.

## 4. Activation amplification and channel concentration

Representative batch00 actual values:

| Point in the forward path | RMS | Maximum absolute value |
|---|---:|---:|
| Valid enriched history inputs | 4.211 | 31.192 |
| Temporal layer0 output, all slots including padding positions | 75.028 | 295.279 |
| Temporal layer1 output, all slots including padding positions | 78.924 | 292.584 |
| Effect readout output | 902.755 | 3537.779 |
| Verifier decoded/score input | 14593.266 | 50651.957 |
| Score GELU channel89 | 74409.000 | 81408 |

All 300 scored sample transitions have positive channel89; the other 255 GELU channels have no positive outputs in these captured batches. Actual logits average about -35. The last score weight89 is -0.000472519 and bias is -0.0477501. A hidden value around 74,000 multiplied by this weight produces a logit near -35. A bounded logit derivative multiplied by that same large hidden value explains the large final weight gradient through the chain rule.

Parameter magnitudes alone do not show a giant corrupted weight: score first-layer row89 L2 is 0.51514 versus median row L2 0.61085. LayerNorm weights remain near unit scale; the minimum recorded input feature standard deviation across the sampled norms is 0.0247333. These facts do not establish when or why the learned amplification formed.

`implementation/tsbpp/evidence.py::make_decoder`, `ExecutionEvidenceEncoder.forward` and `PromptEffectVerifier.forward` use pre-LN residual decoders without a final output norm. Native BPP `TransformerDecoderLayerWithAttn.forward` normalizes cross-attention queries, while passing memory directly to K/V and retaining residual scale. This topology permits learned amplification; it is not by itself proof that a particular architectural change is necessary.

### Same-input precision replay

The exact production Verifier inputs, dtypes, masks and model weights are captured. BF16 replay reproduces the actual logits exactly and consumes no RNG. Only FP32 replay promotes floating inputs; training mode remains unchanged and the actual decoder dropout is zero.

Batch00 channel89 maximum is 81,408 under BF16 versus 81,406.906 under FP32. Batch02 is 81,920 versus 81,866.781. The amplification survives FP32. This rules out current Verifier autocast rounding as the sole explanation; upstream values were produced by the original BF16 training path, so this is not an entire-model FP32 test or an exclusion of training-history precision effects.

## 5. Reference representation contract and its measured impact

Actual chain:

- `prompt_tokenizer.py::LocalPromptTokenizer.forward`: native CLS and shared native proprio projection for progress chunks.
- `structured_obs_encoder.py::encode_current_progress`: native current last-frame modality tokens.
- `structured_training.py::prepare_training_batch`: reference calls `encode_history` and stores the first enriched observation in `ObservedTrainingReference.tokens`.
- `history_features.py::NativeHistoryFeatures.forward`: additional proprio MLP and history modality embeddings.
- `structured_training.py::_weak_progress_auxiliary`: those enriched reference tokens are passed directly to the same progress encoder.

At the same actual reference observation and already augmented visual features, independently assembled native current tokens match captured native reference tokens exactly in all batches. The old enriched view differs. Replacing only the reference progress input in a detached diagnostic calculation gives maximum target changes 0.991945, 0.605103 and 0.647871. The original query/evidence eligibility is retained; there is no new teacher, future observation, valid reference, or optimizer update.

At the SAME existing logits and evidence, changing targets alone yields:

| Batch | Old BCE | Native-reference counterfactual BCE | Old actual BF16 weight89 gradient | Counterfactual unrounded weight89 gradient estimate |
|---|---:|---:|---:|---:|
| 00 | 0.228774 | 8.552732 | -48.25 | -1807.024 |
| 01 | 5.731188 | 7.731156 | -1208 | -1628.772 |
| 02 | 12.211169 | 9.662122 | -2576 | -2040.097 |

The counterfactual gradient is a FP32 dot of captured hidden values and analytic logit derivatives, not a bit-exact BF16 matmul result. This comparison shows that correcting reference semantics alone cannot promise immediate health of the existing trained network. It does not predict the outcome of retraining with correct targets.

## 6. Concrete next repair scope, not yet applied

Restore the existing native-progress contract with one native forward exposing both native observation and enriched history views:

- `history_features.py`: retain raw native modality features and their actual observation masks before history projection/decorations; preserve enriched observation/action features for execution evidence.
- `structured_training.py`: assemble the observed comparison reference with both views. Only `_weak_progress_auxiliary` uses the native observation view for reference progress. Current state, action, stage lookup and execution evidence keep their current paths.
- `training_reference.py`: select the two views by identical original row indices and validate matching identity/modality support; preserve strict-past source checks and legal missing references.
- `training_support.py`: maintain layout-only zero-width placeholders and the same support/denominator contract. Do not introduce a synthetic posterior.
- Update every history-return consumer, including `libero_joint_runner.py`, explicitly if the shared return type changes; do not create a fallback interface or rerun vision.

Required focused checks are same-observation native equivalence, unchanged enriched evidence inputs, unchanged backbone call count, mixed/missing references and row order, and a real complete forward/backward with captured changed W targets. New versus old W target/loss equality is NOT required: the old target-producing interface is wrong.

Normalization, constrained logits, reinitialization, learning-rate changes, loss coefficients, clipping changes and restarting or altering the official experimental protocol remain separate scientific/optimization decisions. None has been implemented here. A candidate output normalization would preserve module responsibilities but changes the network function and must be discussed before application. Do not silently treat it as an exact numerical repair.

The accepted PERF15 execution configuration remains the choice for subsequent runs. The current frozen six-rank run has not been hot edited, migrated or terminated during this diagnosis. Existing complete states are preserved. The old representation-contract-affected run cannot be silently renamed as a fully corrected seven-epoch experiment.

## 7. Receipts and explicit diagnostic limitations

Readable actual z/y/w/valid, logit derivatives and channel89 values are under `server/real3/batch_*/readable_effect_tensors.json`; actual detached target arrays are in `actual_effect_tensors.npz`. Full g/e/mask/hidden/logit captures stay on the server in `batch_*/actual_verifier_inputs.pt`, with byte counts and hashes in `server/real3/evidence_manifest.json`. Selected downloaded evidence totals about 160 KB compressed, not a model or dataset download.

The final diagnostic command completed all three full backward calls and the exact recursive model-state equality check, then exited on a missing `preparation['source_commit']` metadata field while constructing the aggregate summary. The original aggregate summary was NOT written. `server/real3/recovered_summary.json` explicitly records recovery after that metadata error; the preserved executed script and traceback show execution passed the equality assertion before reaching the metadata access. This is control-flow evidence of equality, not a claim that the original command exited successfully.

Earlier record-only failures are retained on the server: nested tensor JSON serialization, tensor-only equality on split metadata, and mutation of the comparison baseline because native BPP `load_state_dict` pops split metadata. They do not constitute production model failures or optimizer updates. The future diagnostic tool handles these interfaces; its final metadata correction does not need another model run solely to regenerate a summary.

Three focused CPU derivative/state-comparison tests passed. Code review covered capture, target eligibility, precision replay, RNG and native load-state mutation. No new closed-loop rollout, physical effect accuracy, arbitrary historical spike replay, or corrected-target training has been claimed.

## 8. User decision after reviewing the proposed scope

The user selected: retain the current implementation and hand this report to the other AI for analysis. Reference-view repair and network/optimization changes are deferred. No corrected-target training or restart is authorized by this decision. The unchanged frozen six-rank run was observed at 7,169 optimizer updates, with one completed epoch; this is a timestamped snapshot, not a promise of current progress. Main-source synchronization receipt is `main_sync_receipt.json` and binds commit `722c9d3548469c21863cab8353c541a10b619733`; the running frozen source remains separate.
