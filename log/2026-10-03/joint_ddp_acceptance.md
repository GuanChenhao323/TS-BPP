# Full TS two-rank native DDP engineering acceptance

Status: PASSED actual full-model two-rank NCCL/bf16 engineering measurement, terminal exit0. No formal training or scientific effect/pair supervision is claimed.

The acceptance requirement is one actual full TS model bf16 two-rank NCCL optimizer update, native complete-model EMA, and exact agreement of every trainable gradient (including explicit unused/None masks), updated parameter and EMA shadow tensor. A CPU fixture alone cannot establish this requirement. No implementation module, configuration, scientific supervision rule or original BPP file is edited by this job.

The inspected current native route is `JointTrainPolicyWorkspace.make_accelerator`, using `find_unused_parameters=True` and `static_graph=False`, followed by `JointTrainPolicyWorkspace.backward_training_batch` calling `backward_joint_logical_batch` with the prepared model and actual Accelerator autocast/backward/no_sync. The helper encodes a complete shared prompt once per measurement/replay pass, captures the genuine objective in each prepared forward, replays RNG and preserves logical loss weighting. The acceptance tool uses that same route. It does not bypass DDP, omit modules, introduce private reducer hooks or reduce precision/features as a fallback.

The full-GPU test configuration is fixed at two CUDA ranks, native logical B100 per rank, microbatch1, U4/H16, query stride12 and eight real observed history rows. Both ranks use the complete maximum TRAIN prompt from the pinned Chain contract; 200 distinct eligible native query starts from other episode UIDs are partitioned into100 per rank. No synthetic compatibility, effect, locator or stage labels are supplied. Unknown scientific labels remain unknown. The native optimizer factory is preserved (actual class AdamW), with LR5e-5 multiplied by world size2, original native gradient clipping and native complete-model EMA. Every trainable parameter must be present exactly once in the native optimizer groups. No checkpoint or formal scheduler/epoch training is produced.

## Reviewed source and inputs

- Audit: `/data/guanchenhao/ts_bpp/audit/joint_two_rank_ddp_20261003_v1`
- Frozen source: `/home/guanchenhao/TS_BPP/run_sources/joint_two_rank_ddp_20261003_v1`
- 78 frozen Python files: complete current TS package, CPU fixtures and four engineering tool dependencies.
- Final prelaunch source receipt v2 SHA256: `6f722cc05d931cd6fb875ea69dbf1d9cc1e29f692360ba696b54d598a74db339`
- Tool SHA256: `addad60a824e41c34dba2df2aba25d7159c241ea88070db486ebb8dcde27777b`
- Prepared two-rank launch SHA256: `b4f91b5268bfc569ff27661898a0e91a3e9e4e8310ef3b28f82fad4aa22472ac`
- BPP commit: `ec29e62dde999ac3423df7d99a773c1dd28b480e`
- Causal Chain contract: `a851de0daedec09aec3cfa0f401ac972b9cce60be9ed4a374ae58c479239e9ef`
- Actual saved clock registry: `cc223433a252c70daa4fa83e244bb627448887100cc1f52d26fc315b37d44337`
- TRAIN normalizer checkpoint: `70eb084dcb7f9fb400260a9c6750d40b6f91baff3a589a05184461518800ec9e`

GPU0-3 were independently observed idle; GPU4-7 were occupied and are not eligible. Only GPU0/1 are proposed for this bounded run. Each rank checks its physical GPU before native initialization and preparation. The actual `/data/guanchenhao/ts_bpp` occupancy was188,034,122,359 bytes at job entry. A conservative2,000,000,000-byte reservation must fit the authorized400,000,000,000-byte limit before launch. This is a scoped project occupancy check, not total disk usage.

## CPU preflight evidence

Four remote CPU tests passed in11.020 seconds (terminal exit0), including an actual two-rank Gloo execution of the tiny TS model with fresh rank-distinct synthetic observations/actions, complete shared prompt, U4 and measured/replayed microbatch1. All trainable gradient receipts, updated parameter values and native EMA values agreed exactly across ranks. This verifies the small dynamic-DDP route; it does not establish full-model NCCL/bf16 acceptance.

The other tests verify authorized distinct GPU binding, full tensor receipts for bf16/None/nonfinite values, and refusal of any rank value or unused-gradient-mask mismatch. The native DDP warning that `find_unused_parameters=True` found no unused parameter in this particular forward is preserved. That warning does not justify changing the native option because scientific loss supports and model control flow may differ in later batches.

The current source files are English ASCII, LF and no BOM; both parse successfully. The source receipt was refreshed before any GPU execution to add the native full trainable optimizer-coverage guard, retaining the original prelaunch receipt as a superseded audit record. No old paired GPU acceptance was rerun.

## Pending requirement

Actual full-model two-rank NCCL execution, terminal status, exact gradient/parameter/EMA synchronization receipts, peaks and debug plot remain pending at this checkpoint. Any genuine reducer or synchronization failure will be reported as a blocker; this job is not authorized to patch the implementation or silently substitute another route.

## Final reviewed preflight and first launch

The mandatory reviewer caught two operational problems before launch: byte serialization failed on0-D trainable tensors, and the aggregate report could declare success before the required visualization and final all-rank coordination. The tool now flattens a contiguous tensor only for byte serialization while preserving the original shape metadata; scalar float/bf16 and empty tensor counterexamples were added. Aggregate status remains pending through the visualization and final barrier, and main-rank exceptions record an aggregate terminal failure. The native model/DDP/loss path was not changed.

The reviewer confirmed no remaining HIGH/MEDIUM blocker for this one bounded measurement. All78 frozen file hashes were verified against final `source_receipt_v3.json`, SHA256 `e33c8f78980ca806bb4fc3e78991f647d48d941e88e5f0f4e376c0a54eebf79a`. Executed tool SHA256 is `6cd0ee994217cbe924df2726869505ef5d937a68e12aca48554a89f6fc07ebcf`; test module SHA256 is `e9ad922ec0eb4d49e5cf803f4a9901fccc0a9587b0bcf4247fd9910e1e5e2655`. The four scoped tests were rerun from this frozen source and passed in11.505 seconds, terminal exit0.

GPU0/1 were refreshed idle immediately before the launch. The actual background launch UTC is2026-10-02T17:51:26.581850+00:00; shell PID3967639 and torchrun PID3967640 were confirmed live at00:01. The launch script SHA256 remains `b4f91b5268bfc569ff27661898a0e91a3e9e4e8310ef3b28f82fad4aa22472ac`. There is one launch only. The same process handle is followed until terminal; polling expiry alone will never trigger a duplicate launch.

## Terminal full-model evidence

The original torchrun PID3967640 and actual child rank PIDs3967916/3967917 were followed through loading, model preparation and one measured/replayed optimizer update. All three processes exited; `exit_code.txt` is0. Both rank reports are `passed_native_size_engineering` with optimizer_steps=1 and ema_steps=1. Aggregate `combined_report.json` is `passed_two_rank_full_model_engineering`, written after its required plot and final all-rank coordination succeeded. GPU0/1 returned to0 MiB and0 percent. GPU4-7 were not changed. No second update or replacement launch was performed.

| Actual measurement | Rank0 | Rank1 |
|---|---:|---:|
| Backend/device | NCCL / cuda:0 | NCCL / cuda:1 |
| Complete model parameters | 636,010,402 | 636,010,402 |
| Trainable parameters | 636,010,126 | 636,010,126 |
| Native optimizer / LR | AdamW / 0.0001 | AdamW / 0.0001 |
| Logical rows / microbatches | 100 / 100 | 100 / 100 |
| Actual valid action targets | 6,400 | 6,400 |
| Update plus exact synchronization audit time | 252.2605158209335 seconds | 250.6424420149997 seconds |
| PyTorch allocated peak | 37,857,021,952 bytes | 37,857,021,952 bytes |
| PyTorch reserved peak | 39,581,646,848 bytes | 39,581,646,848 bytes |
| Finite nonzero lookup gradient tensors | 108 | 108 |
| Finite nonzero action decoder gradient tensors | 148 | 148 |
| Optimizer updates / complete-model EMA updates | 1 / 1 | 1 / 1 |

There are100 distinct native query starts per rank and zero overlap between ranks, independently checked from the terminal query UID/index lists. They are200 starts, not200 independent episodes. Both ranks use the same complete maximum TRAIN prompt: `austinpatel/libero_gen_goal_chain_hdf5::demonstration_data/libero_goal_chain_selected_inverse_view/put_the_bowl_on_top_of_the_cabinet_and_then_put_the_wine_bottle_on_the_stove_demo.hdf5::demo_26`,477 physical observation rows and476 real actions. No query episode is that prompt episode. No source truncation, frozen module, privileged actor input or synthetic scientific label is introduced.

Exact full-value receipts were independently reread after exit and compared across the two ranks, not merely summarized by parameter counts:

| Tensor collection | Every tensor exactly equal across ranks | Actual count |
|---|---|---:|
| All trainable gradients, including None/presence masks | yes | 848 present,743 nonzero |
| All trainable parameters after optimizer update | yes | 848 |
| Entire native model EMA shadow parameter collection | yes | 923 |

The remaining105 trainable gradient tensors are zero in this batch. This does not certify that unsupported scientific heads learned anything. The EMA collection includes the full native parameter collection rather than only the848 trainable tensors. Each rank's full name/dtype/shape/value SHA256 receipts are retained remotely in `gradients_tensor_receipts.json`, `updated_parameters_tensor_receipts.json` and `complete_model_ema_tensor_receipts.json`.

The complete gradient receipt digest is `b300e88973b5a1c37b295ca520b60f213d99d47447ba659debc5253dac5a5aa3`. Updated parameter receipt digest is `a2f567acbdf371befc0fb47fc2dbe98058b9eee09fa0e281bba1cb44281f7325`. Entire EMA receipt digest is `326d6c9f8f88f8ddfb0a6010170fdb3396d87026885685f065257d7a5e74cfd0`.

Rank0 raw action loss is1.1847797536849978 and rank1 is1.1856299293041228, with support6400 each. Shared selection loss is0.859375, support1, configured weight0.001. Match, boundary, locator and invariance have explicit support0 and loss0. Scientific loss weights are not disabled: they remain match0.1/boundary0.1/locator0.1/selection0.001/invariance0.05; no annotations were manufactured to activate them. Exact rank parameter/EMA agreement is the DDP outcome; different local action losses are expected from different observed query starts.

Actor weights were not loaded from the checkpoint; only the pinned TRAIN normalizer was restored. The canonical source, timing, native config and executed implementation receipts are retained. All78 executed frozen Python file hashes were verified after terminal exit. Storage before loading was188,034,421,629 bytes; compact audit occupancy after the terminal reports was188,035,955,000 bytes, under400,000,000,000 bytes.

## Native warnings and limitations

The original library's unused general LIBERO dataset configuration path warning remains in stdout; the explicitly pinned canonical sources loaded successfully. DDP warned that `find_unused_parameters=True` found no unused parameter in this particular forward; the native option was retained. The backend also warned that the barrier used the explicitly selected current device, and that the bounded tool did not call `destroy_process_group()` before process exit. All process handles became terminal and GPU0/1 returned idle, so no live process or GPU allocation remains from this job. Explicit process-group shutdown in this tool, formal workspace cleanup and multi-epoch resource behavior are not validated by this acceptance.

This is one successful full-model training update, with exact gradients/updated weights/EMA synchronization. It is not a formal epoch run, a whole-suite throughput estimate, a steady-state memory bound, paired/effect-label DDP validation, calibrated deployment or closed-loop task/recovery success. No method approval or scientific reference semantics are inferred from it. The approximately252-second timing includes full tensor SHA256 synchronization audits and must not be used directly as formal training throughput.

## Debug visualization and final delivery

The plot produced inside the actual run was inspected and its long labels overlapped the title. It remains remotely as immutable executed evidence. A small standalone CPU renderer then read only the terminal aggregate JSON and redrew the same allocator peaks, measured times and exact848/848/923 synchronization counts with short readable labels and numeric bars. This changed no measurement, model source or GPU execution. The readable `ddp_acceptance_v2.png` was opened and visually inspected. The redundant clipped local image was removed; no dataset or weight was downloaded.

- Aggregate terminal report SHA256: `2915ba49338cbef02829d4d85f2fb1d673639612a6dbb1ce4a9e2ca1e03eea7b`
- Rank0 report SHA256: `b118631374a782530b334d08d6bbc9ac908634f3bf0302a996412f1b42226acc`
- Rank1 report SHA256: `a6bfb2b95b7e7fc6d17143b5d3a9883bf2a911d6439baa0e14189e59eb52f071`
- Result summary SHA256: `4a6388b31e961152b1a183b894bd69311ddcbbdda5f899ca0ab37db2fef2852a`
- Readable derived plot SHA256: `1c344ebd77008d3e70b867c6e4ba491352c10f49afc81d0deccd925b6cf54d25`
- Small CPU plot renderer SHA256: `3b2e82ef9d261e0927ffaa5071e5f36b9e750ed24f084ee41a17e8bac7731cf3`

Two owned code files and nine compact result/source/test/plot artifacts are local under `D:/000/college/robot/idea/TS_BPP`. All downloaded artifacts' digests and both local owned source files were checked against the remote terminal/source receipts. The English log is synchronized to `/home/guanchenhao/TS_BPP/log/2026-10-03/joint_ddp_acceptance.md` and `/home/guanchenhao/log/2026-10-03/joint_ddp_acceptance.md`, with final digest agreement checked.

The mandatory reviewer inspected the exact posthoc renderer and pinned aggregate report, confirmed the plots map allocator peaks, update-plus-audit times and actual tensor counts faithfully, and found no HIGH/MEDIUM issue. The external `visual_receipt.json` binds this exact input SHA256, renderer SHA256 and readable PNG SHA256; receipt SHA256 is `d1d8360d39a817720555a9de6bc4eb350f8d90ba63b491555a0d625c412badff`. The renderer does not independently recheck the input digest; this external receipt and the terminal report/source verification supply the exact artifact binding. No GPU or model source was changed during this visualization step.

## Receipt hash encoding distinction

The reported `complete_tensor_receipts_sha256` values hash a sorted-key JSON serialization of the receipt list, not the bytes of the indented receipt files. Both ranks' saved file bytes were also checked independently and match exactly. File-byte SHA256 values are: gradients `0c51c76cd6d6b741f00d85dd61edaa5d5cc59e935ff8a1a60b9d3875d4e4b589`; updated parameters `b670b6fd2c6d8f9b00074f8fa410aaf419b4985e7541c3c8d2702d3f33e0d179`; complete-model EMA `a3d4fa1de8d4318f76776a30701d6c4793e34a485272281c16a10c8145cea74d`. The immutable executed reports, receipt files and model sources were not changed.
