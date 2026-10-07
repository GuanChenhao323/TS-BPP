# REFSCALE server validation

Contract: MCR-20261006-REFSCALE-01. Baseline: ac98053f79cc81c6652fe67214c30e4e66a5745a.

## Scope and execution state

The repair was applied in independent worktrees:

- Windows: D:/000/college/robot/idea/TS_BPP_refscale_20261007.
- Server: /home/guanchenhao/TS_BPP/review_sources/refscale_20261007.
- Remote evidence: /data/guanchenhao/ts_bpp/audit/refscale_20261007/.

The existing GPUs0-5 run and its frozen source were not edited, stopped or resumed with new network parameters. GPU7 became free naturally and is used for bounded diagnostics. No new seven-epoch training or closed-loop evaluation was launched.

## Application and focused regression

Both local and server applications passed exact-baseline/blob/anchor/syntax checks. The local precheck initially failed under Windows GBK; rerunning the unchanged applier with Python UTF-8 mode passed. See application receipts, backups and complete diff.

Actual BPP environment: /data/guanchenhao/envs/bpp-cu128/bin/python, with /home/guanchenhao/BPP. No extracted functions, local_support import path or extraction environment override was used.

| Actual run | Pass | Fail | Skip | Evidence |
|---|---:|---:|---:|---|
| Initial new native CPU suite | 29 | 0 | 1 CUDA | refscale_native_cpu.log |
| New native/CUDA + optional-reference suite | 40 | 0 | 0 | refscale_native_cuda.log |
| Final focused related/native/CUDA suite | 124 | 0 | 0 | related_native_cuda_final.log and exit receipt |

These overlap and must not be added together. They are not the entire repository test suite or a six-rank NCCL acceptance run.

The first expanded related run exposed unsynchronized old fixtures and two baseline expectation failures; preserve related_native_cpu.log. The unchanged training_reference_context has the same AST as ac98053. Its extra slot is completely masked, and retained source identities do not admit invalid queries. Tests now assert actual valid support, not fixed storage shape or deleted provenance. All optional-reference fixtures explicitly include native observations; no production fallback was added.

Read-only review found no remaining blocking core/model or native API issue. Both normalization modules are independently registered. The short-run optimizer covers their parameters and EMA covers the complete parameter list.

## Real TRAIN zero-update results

Three exact previously audited TRAIN query batches were reconstructed from real source maps, not guessed observation indices. Each contains100 queries; the total is299 present and1 legitimately missing references. Alternate prompt identities were selected by the original reviewed provider and their actual visual source maps were checked against the original audit. See real_source_plan.json and real_source_plan_receipt.json.

B (native reference, no normalization) and D (native reference, both normalizations) each completed all three full production forward/backward calls. Exit codes are0; complete model parameter/buffer hashes are unchanged. Original B recording failure is retained in zero_B.log: a boundary callback used Tensor object identity although the gradient frontier returns detached objects sharing storage. The corrected callback binds the actual boundary indices by storage address. This changes recording only, not the loss or extraction.

Actual B/D loss-side targets, weights and valid masks agree exactly in all three batches: maximum target and weight differences0, masks identical. Missing references do not become effect-negative samples; the299 supported rows alone account for active effect entries.

| Batch | Supported references | Unique augmented camera frames | B Verifier gradient L2 | D Verifier gradient L2 |
|---|---:|---:|---:|---:|
|00|100|632|0.611517|0.395007|
|01|100|632|0.578467|0.368746|
|02|99|664|0.632311|0.411471|

D memory RMS after normalization is0.999980; D score-input RMS is0.999998. Fresh B memory RMS is about0.5 and score-input RMS about1.386. Fresh D GELU RMS is about0.357 versus about0.506 for B. Active positive channels are180-192 and the strongest channel accounts for about7.5-8.0 percent of energy. This is fresh initialization, not evidence that an old failed Verifier has been recovered.

All recorded gradients are finite; actual effect logit derivatives and raw z/y/w/masks are retained in the per-batch tensor files. Selected boundaries come from the actual extractor, not recreated threshold crossings. Retained visual activations and visual_activation_checkpointing=false are recorded in temporal_visual.

## Bounded update matrix

The explicit matrix is A=legacy/none, B=native/none, C=legacy/LN, D=native/LN. A/C exist only for diagnostic attribution. No P labels, teacher, new boundary rule, coefficient, threshold or loss were introduced.

tools/run_refscale_short.py reuses the existing profile_ts_joint_step.py native get_optimizer/validation, Accelerator, original get_scheduler and full-model EMAModel conventions. Source plans are fixed from the actual native task sampler and checked by materialize_plan. The common parameter digest excludes only the four new LN tensors and is checked before optimizer creation.

This is explicitly a physical single-device query batch100 diagnostic. It retains the existing profile's optimizer-world6 scaling and unsharded scheduler horizon. It does not emulate six-rank batch600 gradients or six-rank scheduler stepping, and cannot establish matched formal convergence or production throughput.

All four arms completed20 optimizer and20 full-model EMA updates from the same common parameter digest. The source configuration,100-entry source plan, normalizer and execution tool hashes are identical. Recorded diffusion noise, perturbation, timesteps and normalized actions agree at the instrumented common-initialization and final-update inputs. At the common initialization A/C targets, weights and valid masks agree exactly, and B/D targets, weights and valid masks agree exactly. Their targets are allowed to diverge after learning because each arm has independently updated model predictions.

The first real reference/current comparison measured maximum absolute difference0 and extra probe backbone calls0. Module.forward hooks observe only the hooked paths, not every production forward_features call. B initially stopped before initialization because idle_gpu saw a stale nonzero utilization window despite no process and0 MiB. Its failure is retained; the follow-up waited for the existing readiness conditions without weakening them. B/C/D are separate fresh runs, not continuation of A weights.

| Arm | Total loss first5 / last5 | Effect loss first5 / last5 | Max total grad | Max Verifier effect grad | Clip fraction |
|---|---:|---:|---:|---:|---:|
|A|3.1094 / 3.0213|0.7623 / 0.6713|14.3029|0.7238|1.00|
|B|3.1084 / 3.0218|0.7528 / 0.6736|14.2952|0.6165|1.00|
|C|3.1036 / 3.0181|0.7046 / 0.6410|14.2897|0.4761|1.00|
|D|3.1035 / 3.0187|0.7029 / 0.6468|14.2844|0.3986|1.00|

All recorded losses and gradients are finite. The maximum score-hidden absolute value remains below2.8; at least185 of256 channels are active and the strongest channel contributes below8.9 percent of recorded energy. The previous approximately1,355 gradient event and approximately74,000 hidden activation did not recur in20 updates. Every step still reaches the configured global clipping threshold, so this bounded run has not excluded global clipping suppression. It only shows that the Verifier no longer dominates the pre-clip norm catastrophically.

The engineering gate for the separately preregistered fresh100-update matrix passed. The matrix used four new processes with the same common initialization and did not resume the20-step weights. An unrelated LARM inference temporarily occupied GPU7 and exited naturally; it was not killed or modified.

Median noninstrumented wall times were5.63-6.37 seconds, of which about2.95-3.35 seconds were recorded compute after serial source assembly. This script intentionally lacks the production asynchronous source pipeline; instrumentation and serial source time are included. Do not present this as six-rank production throughput or claim the user's2-3.5-second total-update budget has been met. See short20_analysis.json and short20_ablation_diagnostics.png.

## Fresh100-update matrix

All four arms completed100 optimizer and100 full-model EMA updates with exit code0. The complete matrix receipt states `fresh_process_per_arm=true`, `resumed_from_short20=false` and `formal_training_started=false`. Two failed launch attempts occurred before model construction or any update: the first lacked the worktree implementation path; the second lacked the existing Hugging Face cache roots under detached launch. Both raw failures are retained. The final launcher binds the locked implementation and BPP roots, existing HF/Torch/XDG cache roots, offline flags, all twelve short20 evidence hashes, all four executed-package receipts and the current complete TS package before every arm. A CPU-only full-model preflight instantiated639,952,270 parameters before GPU launch.

| Arm | Total loss first5 / last5 | Effect loss first5 / last5 | Max total grad | Max Verifier effect grad | Last5 Verifier grad | Clip fraction |
|---|---:|---:|---:|---:|---:|---:|
|A|3.1094 / 2.0506|0.7623 / 0.6755|14.3023|0.8417|0.1765|1.00|
|B|3.1084 / 2.0391|0.7528 / 0.5628|14.2951|0.6165|0.0969|1.00|
|C|3.1036 / 2.0495|0.7047 / 0.6626|14.2900|0.5763|0.1259|1.00|
|D|3.1034 / 2.0388|0.7028 / 0.5599|14.2844|0.3986|0.0623|1.00|

All recorded values are finite. At update100 the normalized arms have memory and score-input RMS near1. D has111-112 positive hidden channels, maximum channel energy fraction0.1403 and maximum hidden absolute value2.5156; the old approximately74,000 single-channel state did not recur. D's effect logits span0.1523 rather than a constant score. Every one of400 updates still reaches the configured global clipping threshold. The last-five total gradient means remain7.12-7.18, so this experiment does not exclude global clipping suppression even though the Verifier is no longer the dominant cause.

At update100, native-reference B/D place7.63/7.99 percent of active weak-target weight above0.5; legacy A/C place none. Weighted logit-to-weak-target correlation is0.7585 for B and0.7803 for D, compared with0.0728 for A and0.0561 for C. However D's predicted-probability standard deviation is only0.00743. This is a narrow signal fitted to CRPA weak targets, not physical effect truth, calibrated confidence or recovery success. D's slightly lower last-five effect loss than B is too small and too short to establish superiority.

Median noninstrumented diagnostic wall time is5.24-5.31 seconds, with2.38-2.46 seconds after subtracting recorded serial source assembly. Per-step gradient coverage, RNG and source diagnostics remain present, and the runner is single-device rather than six-rank production. The result cannot be reported as production throughput.

Primary evidence: `remote_short100/short100_analysis.json`, `remote_short100/short100_effect_score_statistics.json`, `remote_short100/short100_ablation_diagnostics.png`, `remote_short100/short100_effect_signal.png` and `remote_short100/short100_evidence_manifest.json`. The manifest covers62 files and12,684,146 bytes with locally verified hashes.

## Evidence limits

No physical accuracy or robot success was measured. Passing native interfaces, finite gradients, weak-target correlation and unit input RMS do not establish meaningful CRPA targets, necessary/redundant separation, useful discrete boundaries or recovery. The100-update trend cannot exclude late-epoch divergence. This validation supports the reference-contract repair and shows the normalization candidate avoids the old scale collapse under the bounded path. It does not authorize or automatically start new formal training.
