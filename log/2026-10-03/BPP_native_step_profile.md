# Native BPP optimizer-step profile

Status: complete. Four native optimizer updates are confirmed in optimizer state; one warmup and three measured steps. The root agent verified process 3593409 absent and GPU1 returned to 0 MiB / 0% utilization.

The first launch wrapper created the requested output directory before the tool started. The tool correctly rejected that existing directory before importing the model or performing updates. This was a launcher contract error. The root agent will use a new output directory and keep the process stdout/launch receipt outside it. No scientific configuration or profiling source change is required.

The second attempt failed before the first forward or optimizer update because this profiler loaded the CPU normalizer before the native optimizer-parameter validator. That validator counts the normalizer's 75 nontrainable parameter tensors; the native workspace runs it before loading the normalizer. The profiler was corrected to the original ordering: create and validate optimizer, then load the CPU normalizer, then move the policy through `accelerator.prepare`. Optimized groups, source normalizer contents and scientific configuration did not change. The mandatory reviewer independently confirmed the repair.

## Scope and source

- Source run: `/data/guanchenhao/ts_bpp/runs/bpp_r1_chain311_7epochs_seed0_20261001`.
- Original native policy: `DiffusionUnetPolicy`, with native prompt lookup and FiLM diffusion UNet.
- Complete selected Chain source: 311 TRAIN tasks, 6,220 TRAIN demonstrations and the original TRAIN-only normalizer.
- Normalizer SHA256: `0a09e2a84dee9542e77485d619c878c49ee28f7a23ab65f8982151ef44376605`.
- Native recipe: query batch 100, one full shared behavior prompt, observation horizon 2, bf16, one random diffusion timestep and one noise-prediction forward, cosine schedule, gradient clipping 0.3, AdamW and EMA.
- Native vision model in the source config: `vit_base_patch16_clip_224.openai`, pretrained, CLS feature aggregation. This is CLIP ViT, not DINO.
- Dataset adapters are imported from the original completed baseline frozen source directory. Current TS data optimizations cannot enter this profile.
- One physical GPU, explicitly allocated GPU1. One warmup and three measured optimizer updates. No evaluation, policy checkpoint initialization, checkpoint publication, or task-success claim.
- The profile retains native outer DataLoader workers 8 and pin-memory setting. Native inner task batch loader remains workers 0.

## Existing complete-run evidence

The root agent inspected the live source run on the server and supplied these authoritative values from `progress.rank0.json` and sampled native loss records:

- Started: 2026-10-01 11:25:30.353128 UTC.
- Finished: 2026-10-01 17:02:43.560066 UTC.
- Completed epochs: 7; world size: 6; gradient steps: 30,478; global step: 30,465.
- Total duration: 5 hours, 37 minutes, 13.206938 seconds, including setup and validation.
- First sampled native loss: 11:28:08.336195 UTC, step 0, loss 1.11519.
- Last sampled native loss: 17:01:06.098074 UTC, step 30,465, loss 0.0125023.
- Sampled log rows: 646.

This confirms that the selected-source native baseline finished in hours. It does not establish the duration of the authors' full-demonstration protocol. Dividing total duration by the per-rank gradient-step count gives approximately 0.664 seconds per update including setup and validation; this is a completed-run aggregate, not the phase profile requested here.

## Measurement limitations

- Standalone per-rank compute excludes distributed gradient communication. The completed baseline used six GPUs; this profile uses one.
- Optimizer LR scaling is explicitly world size 1 for this profile. Base LR is unchanged. Its optimizer values therefore differ from the completed six-rank effective LR; this is recorded instead of claiming an identical distributed training run.
- DataLoader wait fuses prefetch, source I/O, decompression, CPU preprocessing, prompt/query sampling and collation. Worker subphases are not independently timed.
- CUDA module event timings are inclusive and nested. They cannot be added to the total forward wall time.
- Phase boundaries explicitly synchronize CUDA to make host wall durations attributable. This profiler can suppress normal asynchronous overlap and is not a replacement for completed native-run throughput evidence.
- Full native batches are sampled through the existing prompt-first, distinct-episode adapter. Different measured steps may use different tasks and prompt lengths.
- Read-only timing-hook loss/gradient/RNG transparency is checked on a deterministic CUDA Linear model. This is not a full policy equivalence claim.
- Four actual optimizer-state updates must be confirmed before the report says complete.

## Script verification

Tool: `/home/guanchenhao/TS_BPP/tools/profile_bpp_native_step.py`.
Local source: `D:/000/college/robot/idea/TS_BPP/tools/profile_bpp_native_step.py`.
SHA256 after the native-order repair: `e9857c033254eaaad1cd962f4fa2914b32860d3812b3727335bf780f9eae50fa`.

AST parsing and CLI help pass. ASCII, LF and no BOM are verified. A mandatory independent code review checked the native path and requested an explicit accumulation-1 guard; the guard was added.

## Actual complete profile (attempt v3)

Raw source: `BPP_native_step_profile_v3.report.json`; numeric summary: `BPP_native_step_profile_v3.summary.json`; chart: `BPP_native_step_profile_v3.svg`.

PNG export: `BPP_native_step_profile_v3.png`. The rendered plot was visually inspected; all labels, numeric values and caveats are readable.

The original frozen source initialized in 93.087 seconds; native model initialization took 14.893 seconds. The full canonical query view has 1,444,101 positions and 26,124 balanced task batches per single-rank epoch.

| Measured step | Total wall time (s) | Prompt retained frames | Loss |
|---|---:|---:|---:|
| 1 | 0.662186 | 19 | 1.141182 |
| 2 | 0.604638 | 17 | 1.108191 |
| 3 | 0.595181 | 11 | 1.068450 |

Warmup total: 9.051365 seconds; measured mean: 0.620668 seconds.

| Phase | Mean seconds | Scope |
|---|---:|---|
| Data wait (prefetched) | 0.000198 | Host wall, synchronized phase |
| Host to GPU | 0.012248 | Host wall, synchronized phase |
| Full forward | 0.250076 | Host wall, synchronized phase |
| Backward | 0.297294 | Host wall, synchronized phase |
| Clip / optimizer / scheduler | 0.037049 | Host wall, synchronized phase |
| EMA | 0.023305 | Host wall, synchronized phase |

| Module event | Mean seconds |
|---|---:|
| prompt_vision | 0.039580 |
| current_vision | 0.168273 |
| lookup | 0.020065 |
| conditioning_fused | 0.230150 |
| diffusion_single_noise_prediction | 0.017342 |

All three measured steps made exactly one shared-prompt vision call, one current-vision call and one diffusion predictor call. Actual native current RGB tensor shape is `[100, 2, 3, 224, 224]` for each of two cameras. Prompt batch dimension is one; prompt retained lengths are 19, 17 and 11. Prompt and all query episode UIDs differ.

Maximum measured allocated GPU memory: 37.469655 GiB. Maximum measured reserved memory: 38.613281 GiB. Hook transparency on deterministic CUDA Linear: exact zero loss/gradient error, unchanged CPU/CUDA RNG. Actual AdamW state-step counts: `[4]`.

Only one NVML utilization sample was captured per measured step: 21%, 89%, 90%. These sparse samples, including a lagged warmup window in the first value, do not establish a reliable steady GPU utilization average. Three batches were already available through native worker prefetch; their near-zero DataLoader wait does not establish unlimited sustained worker throughput. The existing complete-run aggregate provides separate sustained-duration evidence.

## Checkpoint/evaluation contract difference

The completed October 1 baseline source config uses `checkpoint.topk.monitor_key: val_loss`, mode `min`, `training.rollout_every: -1`, `training.sample_every: -1`, and `training.num_epochs: 7`. Its 5h37m duration includes setup and native validation; it does not include periodic task rollouts. This differs from the user's later requirement to select by maximum `unseen_test_mean_score`. That comparison/evaluation difference must be handled before final scientific claims; this bounded hardware profile does not change or resolve it.
