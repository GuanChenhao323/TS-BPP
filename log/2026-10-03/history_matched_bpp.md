# X10.2 history-matched BPP control

## Status and scope

This is the independently named `bpp_history_matched` experimental control from
`TS_BPP_Experiment_Execution_Playbook.md`, X10.2. It is not original BPP and does
not replace TS-BPP. Root reviewed and approved the ordinary-history design before
implementation. No existing TS package, native BPP source, root configuration,
dataset, supervision sidecar, or checkpoint was edited.

Current acceptance: nine local Python files pass ASCII, LF, no-BOM and AST parsing;
all eleven actual native CPU tests pass in the fresh v2 execution. An initial inline local AST command
failed due to shell quoting; the corrected stdin parse passed without importing
runtime dependencies. The mandatory reviewer found and the implementation fixed
returned-reward accounting, normalizer-cache invalidation and native optimizer
fixture ordering. Actual v1 then exposed a consumed native parameter-generator
bug that source review had missed. The reviewed iterator materialization fix
retains exact native parameter order/LR/decay, and v2 includes actual complete
native optimizer coverage. Failed v1 is retained rather than overwritten.

SSH operations stopped when root reported access failure. Root subsequently
reported a fresh successful hostname check and authorized only bounded source
synchronization and reviewed CPU acceptance. All nine source/test files are
synchronized, and compact immutable v1/v2 report/log/source receipts are local.
No formal training, GPU job, real LIBERO rollout, collector,
intervention, data/weight download, or checkpoint save was launched by this work.

## Implemented files and actual behavior

All code is under `implementation/bpp_controls/`, outside the frozen TS package.

| File | Responsibility |
| --- | --- |
| `history_encoder.py` | `HistoryMatchedObsEncoder`: native pooled observation/action chunk memory, independent actionless terminal, native positions/sinks/unbiased prompt decoder, ordinary masked temporal history attention enriching existing current queries |
| `history_policy.py` | `HistoryMatchedDiffusionPolicy`: exact native FiLM UNet/scheduler/sampling/normalizer/optimizer interface, masked known-good BC loss, explicit canonical prompt/history inference, version/reset/mode/normalizer cache invalidation |
| `logical_batch.py` | Whole-support-weighted logical updates and validation; shared prompt encoding and independently sampled diffusion randomness; no optimizer/scheduler/EMA steps here |
| `factory.py` | Instantiate exactly one native backbone and native decoder around the ordinary history encoder |
| `workspace.py` | Original public lifecycle hooks, native optimizer/schedule/EMA/checkpoint loop, causal task batches and exactly-once validation shards; separate control logging and epoch-resume mixin |
| `configuration.py` | Explicit named control configuration composed from the reviewed native recipe; fixed disjoint 20/5 episode selection and source receipts |
| `libero_runner.py` | Callable baseline-owned native environment dispatch, actual physical 20Hz clock checks, identical native cameras/10D-to-7D conversion/settling budget/reset convention, immutable reviewed prompt/trial plan and complete planned-trial denominators |
| `__init__.py` | Separately named experimental-control package |
| `../tests/test_history_matched_bpp.py` | Eleven meaningful actual native/timm/diffusion CPU tests, including synthetic dispatch accounting only; no real simulator run |

The actor reads only current cameras/proprioception, the observed prompt and
causal observed-history fields. Future target actions are loss-only. Auxiliary
supervision, quality, paired-prompt labels, task IDs, native rewards and evaluator
predicates are not forwarded into actor conditioning. Failed recovery is not
BC-admitted: the shared canonical source mask is retained, and an all-zero BC
logical update is refused. Equal future access to approved correction data is a
protocol obligation; this work did not invent a successful corrective dataset.

## Representation and input distinctions

```mermaid
flowchart LR
  P[Observed prompt RGB, proprio, actions and physical clocks] --> NP[Native ordinary chunk pooling]
  T[Real independent terminal observation; no action token] --> NP
  NP --> M[Native positions, optional prompt encoder and sinks]
  H[Causal sampled history; actual executed actions and clocks] --> HT[Plain masked history transformer]
  Q[Native two-frame current queries] --> HQ[Ordinary history cross-attention]
  HT --> HQ
  HQ --> L[Unbiased native prompt lookup]
  M --> L
  Q --> C[Unchanged current plus retrieved FiLM condition width]
  L --> C
  C --> D[Native diffusion UNet and action sampling]
  R[TS extra retained attempt-reference frame] -. Unresolved input-match scope .-> H
```

This is an engineering data-flow visualization, not a scientific result figure.

The control retains ordinary native `obs_and_action` chunk pooling and 20-action
MLP tokens. Missing entries of a partial final action chunk are zeroed only after
normalization under the explicit physical validity mask. All real actions remain
available. A real terminal observation is pooled over observation modalities
only, with no fabricated terminal action token. Ordinary sinusoidal physical
prompt observation/action/terminal clocks are supplied, without elapsed fraction
or phase labels. These endpoint, padding, clock and history additions make this
a control architecture change, not an unchanged published BPP reproduction.

The control uses native visual CLS features; TS prompt-local region features are
an architecture difference. The raw RGB/proprio/action payloads are shared.
Recent history uses the same actual last observation per canonical sampled anchor,
completed executed-action slot, validity/reset selection and relative clock.

**Unresolved effective-input scope:** TS
`structured_training.py::append_runtime_history` can retain an actually observed
predicted-attempt reference that is absent from the sampled eight anchors, even
outside the recent two-second window. This control has no such additional frame
route. Equality is proven only for canonical sampled history and the real prompt
endpoint, not for arbitrary TS retained-reference access. Its update log states
`retained_TS_attempt_frame_equivalence_verified=False`. Root explicitly instructed
not to invent a retention architecture or remove TS reference semantics. A fair
general X10.2 input-matched comparison still needs an explicit aligned decision.

## Validation and lifecycle boundary

The workspace preserves native optimizer grouping, world-size LR scaling,
scheduler, clipping, EMA and existing epoch-state/final-checkpoint rules. It does
not patch the independently identified loader-retention behavior.

The native/R1 recipe has `training.max_val_steps=64`, while this causal full-VAL
workspace refuses any non-None cap. The composer leaves the native cap unchanged;
it does not silently select a new validation rule. Root's separate full-VAL draft
is unapproved. Production construction therefore remains explicitly blocked by
that policy difference until aligned, instead of silently changing validation.
The eleven CPU engineering tests do not claim complete native workspace epochs,
resume acceptance, full-model memory acceptance, benchmark success or calibration.

## Executed native CPU checks

The test module uses actual tiny random native BPP encoders, timm pooling, CLIP-like
ViT blocks, native diffusion UNet, scheduler, optimizer and EMA. It checks real
terminal sensitivity/actionless token count, invalid action/history padding
invariance, physical clock access and action-by-anchor causality, auxiliary-label
and future-target isolation, all-gradient full/split logical loss equality, one
empty microbatch, all-failed BC refusal, normalizer/version/reset cache safety,
actual online history/action conversion and trial accounting. Returned reward at
action eleven followed by clock/trace failure must retain acknowledged evaluator
success evidence while reporting error; environment-close failure must retain the
planned trial. Fake environments are explicitly engineering fixtures, not LIBERO
scientific success evidence.

| Attempt | Terminal result | Actual tests | Error | Wrapper / unittest duration |
| --- | --- | --- | --- | --- |
| v1 | FAILED, process exit 1 | 10 passed / 11 run | Native optimizer membership: consumed pool/action parameter generators | 13.2675 s / 3.604 s |
| v2 | PASSED, process exit 0 | 11 passed / 11 run | None; all frozen source hashes unchanged | 13.7011 s / 3.881 s |

Remote directories:
`/data/guanchenhao/ts_bpp/audit/history_matched_bpp_cpu_20261003_v1` and
`/data/guanchenhao/ts_bpp/audit/history_matched_bpp_cpu_20261003_v2`.
The actual SSH/exec sessions were 84541 and 50813 respectively; both are terminal.
CUDA was disabled, model/dataset network access was offline, and no real native
environment was instantiated. Actual BC tests use U4/H8 and two query rows with
tiny random native/timm models; they prove those CPU contracts, not a full
768-dimensional H16 benchmark or distributed training. The basic masked BC
case has 56 admitted raw action positions; its empty-row case has 32. Native
optimizer update and EMA step are real; no weights were saved.

Both source receipts and all nine executed v2 source hashes were independently
checked against the compact downloaded files and current local code. Local
evidence directory: `log/2026-10-03/history_matched_bpp_evidence/`.
Only six compact report/log/receipt files were copied; no dataset, RGB trajectory,
policy weight, or unrelated remote file was downloaded. Initial multi-source
PSCP attempts were refused locally; the two scoped audit-directory copies then
succeeded. Native robosuite private-macro warnings were preserved; no macro or
dependency configuration was altered.

| Artifact | SHA256 |
| --- | --- |
| v1 report | `59673905b6314bc2a78bba2daa0ba9d8aa8094b2865052fa11396d63746833cc` |
| v1 stdout | `1bf748550e70d9b13d3bcc3d9539e2426319a73e50819606b073fa87930bf333` |
| v1 source receipt | `673c06f9df2cde46e06ffee76c494ab0870588a8dd2d4f99c971eb5ab3d773f8` |
| v2 report | `609e22318ed263b384639d5e658bf795c0c2fdcd119b44fd3254eaa1b66731bc` |
| v2 stdout | `94767d11d126d5fda75d13d7daf99bde19053907364c24f2cf016186f815beca` |
| v2 source receipt | `0acd66d85a9be186f4f7f957960be0e94cfaaef32de7a3f3f88ec3185b04fb49` |

The complete owned source SHA table is in the immutable v2 report. The final
encoder SHA is `5fc2fa693b12e25e7d3bce0951929ab18a3959145a5029153824bcabd2713e8f`;
test SHA is `e06f47f4b51ca5eb36f09e00b0fcdb0a6d00514ac60bce4756abac8b24bcb3d7`.

Remaining gates are the explicit retained-reference input equivalence decision,
the original capped-VAL versus full-VAL decision, actual factory/workspace full
epochs and state-resume acceptance under an approved configuration, full model
resource/DDP acceptance, and reviewed real TEST trial/checkpoint bindings. These
tests are not evidence that formal control training or TS-BPP training started,
that failure recovery succeeds, or that task necessity/path redundancy is learned.

## Full-size configuration and constructor audit

The separate control audit uses the pinned native BPP recipe, complete actual
R1 Chain311/Combination164 selections and reviewed physical-clock registries.
Production candidates retain `training.max_val_steps=64`. Each constructor-only
full-VAL draft is separately named `UNAPPROVED` and changes only that cap to
`None`; it is not a training or validation authorization. The genuine full-size
workspace/factory is constructed on CPU using the already-cached native CLIP
pretrain. No dataset, actor forward, optimizer/EMA update, workspace.run,
validation, GPU, checkpoint or rollout is allowed by this audit.

Two audit-tool failures are preserved, with no passing two-suite claim:

| Attempt | Actual terminal result | Evidence and correction |
| --- | --- | --- |
| constructor v1, session 88475 | Exit 1, 15.2022 s, before any model construction | Exact fresh selection equality passed. The audit incorrectly compared sorted parsed-JSON SHA to the root report's raw selection-file SHA. The reviewed correction binds those distinct identities separately. |
| constructor v2, session 25781 | Exit 1, 46.5700 s, during Chain optimizer evidence serialization | Chain construction, optimizer coverage/group equality, initial EMA equality and native decoder shape checks were reached. Native optimizer betas remained ListConfig and JSON refused it. No final counts or two-suite pass were committed. The reviewed correction serializes a copied options mapping through OmegaConf without changing optimizer objects or checks. |

The selection identities are explicitly distinct: raw Chain file
`23f64dc1bf38ca0da30d5e653500cecdeb85bd974a81677b9747faad7eaee243`
versus sorted parsed JSON
`7e8b973894a4000ead3df177ad1bd36cd863efc27a0705b6bac73b2597009a43`;
raw Combination file
`6d1b92001a8f64744233e3efef7a90d1cf930b464bfe14a6bde3f43f001c8f3a`
versus sorted parsed JSON
`c2cb84238d75252ec7f3f966cc8af726d3d8214a3f6a06c3035bfc1b549036e9`.
Fresh logical source selection equality remains mandatory; there is no
accept-either digest rule. Compact failure receipts, terminal statuses and
stdout are in `history_matched_bpp_evidence/full_constructor/v1` and `v2`.
The exact executed source and launcher are also preserved in the corresponding
remote `history_control_full_constructor_20261003_v1` and `v2` audit directories.

Checkpoint comparison remains a separate unresolved experimental choice:
current TS `val_loss` ranks its weighted action-plus-auxiliary objective, while
this control `val_loss` ranks BC only. Neither criterion was changed. A common
admitted-target action error ranking is a proposal requiring alignment, not an
enabled repair. The retained TS attempt-frame discrepancy, original capped
versus complete validation question and native loader/checkpoint lifecycle
findings likewise remain unchanged.

### Actual terminal constructor v3 result

Session 88224 finished with exit 0. Both suites were independently constructed,
not inferred from equal configurations. Audit execution took 65.7227 s; complete
launcher/import/evidence capture took 78.7751 s. The complete production64
constructors genuinely refused the existing full-VAL guard. The separately
named unapproved None draft constructors passed without a guard bypass.

| Suite | Complete source selection | Native epochs | Total / trainable / frozen parameters | Constructor and inspection time |
| --- | --- | --- | --- | --- |
| Chain | 311 tasks, 6220 TRAIN, 1555 VAL | 7 | 535984530 / 535984530 / 0 | 32.1442 s |
| Combination | 164 tasks, 3280 TRAIN, 820 VAL | 13 | 535984530 / 535984530 / 0 | 28.3800 s |

Both measured models have native FiLM width 15360, action dimension 10, H16,
current horizon 2 and U4. The native PairPromptObsEncoder has 235649544
parameters and the unchanged native diffusion decoder has 283196298. Ordinary
history features have 599040, temporal attention 14175744, query readout 2362368
and history norm 1536. The normalizer contains zero parameters at construction,
before TRAIN statistics are fitted. This is a separately named architecture;
neither original-BPP reproduction nor parameter-count matching to TS is claimed.

Actual native optimizer validation passed. Every trainable parameter appears
exactly once, native ordered group memberships/LR/decay/options match reference
groups, and the policy inherits `DiffusionUnetPolicy.get_optimizer`. Actual
native EMA holds 626 shadow parameters with 535984530 elements, exact finite
initial values and matching shapes/dtypes/devices, and optimization_step 0.
The native FiLM decoder parameter shapes match a separately constructed native
ConditionalUnet1D. Native optimizer, EMA, shape_meta and complete model recipe
configurations are identical to the pinned official recipe; only the explicitly
disabled rollout/sample cadence differs in native training settings. Cosine
schedule and warmup settings are preserved. Loader-derived scheduler length was
not measured because no loader or dataset was instantiated.

The cached pretrain is `timm/vit_base_patch16_clip_224.openai`, revision
`977e3dd0ec55ab8da155f2fbeb6b5f54948b6e3d`, 598594981 bytes, SHA256
`53b401837e5baa82115d3b6db60c6fff43cfd1a6412e48ed0193d54a69d2f993`.
HF/transformer access was offline. Its SHA, inspected native Python source,
control package, shared TS causal/lifecycle package and selection helper were
unchanged after the proof. The native LIBERO import warning about its unused
default datasets directory was preserved; this does not verify runtime data or
normalizer paths. No weights or datasets were downloaded.

Final owned audit tool:
`tools/check_history_control_configuration.py`, SHA256
`edd51e0ff950da6a1bc5b0e872a2499059b1d78422d0460ff79cdcee9bdc8781`.
Mandatory reviewer cleared source and both exact audit-tool corrections before
the respective fresh executions. The eight control source files and existing
test module were not changed or re-executed in this follow-up.

Actual artifact root:
`/data/guanchenhao/ts_bpp/audit/history_control_full_constructor_20261003_v3`.
Local evidence root: `history_matched_bpp_evidence/full_constructor/v3`.
Twenty compact constructor report/configuration/parameter-group/shape/receipt
and failure-status files across v1-v3 were copied, totaling 4580190 bytes. Exact
all-task configuration YAMLs account for most bytes; there are no weights,
trajectories, datasets or checkpoint copies. All downloaded config, group,
shape and stdout hashes match their execution receipts; current local control,
shared TS sources and audit tool also match the executed v3 receipt.

| Final evidence | SHA256 |
| --- | --- |
| Constructor v3 report | `e4138f9d5ead7bac2f367acd37cdd2961d2721d34b7f5bd7ce6aff4522397530` |
| Constructor v3 terminal | `530460e5b34bc8798a4aa7fb5906a1c4782cf6fe4fdd03fb361053aa4b4d6b6b` |
| Constructor v3 source receipt | `c32a066ca19a6464371d5e6eb772f609bdadcd83fec200e4b48867b12510d309` |
| Constructor v3 stdout | `c86953a559c7ec796cc509e76f22dc6b0868a6a6c0fa09de384ebf09b0b7c156` |

This passes full-size CPU construction and specified parameter/configuration
inspection only. It does not pass production64 construction, approve full-VAL,
resolve effective retained-reference access or checkpoint ranking, measure
TRAIN normalizer correctness, loader length, full epochs/resume, GPU/DDP memory
or LIBERO success. Formal training has not started through this control.
