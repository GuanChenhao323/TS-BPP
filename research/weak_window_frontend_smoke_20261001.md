# Frozen weak-window frontend: real TRAIN engineering smoke

2026-10-01. **Passed the frontend interface check; W correspondence/completion label quality remains unverified.** No optimization, rollout, policy checkpoint, simulator-state feature, or network download was used.

- Code: `tools/extract_weak_window_features.py`; isolated real check: `tools/check_weak_window_features.py`; focused CPU tests: `tools/test_extract_weak_window_features.py`.
- Exact command/environment: [`weak_window_frontend_smoke_20261001.command.sh`](../audit/weak_window_frontend_smoke_20261001.command.sh). Python `/data/guanchenhao/envs/bpp-cu128/bin/python`, torch `2.8.0+cu128`, torchvision `0.23.0+cu128`, timm `1.0.20`; physical GPU 0. Existing private LIBERO configuration and offline HF cache were reused.
- Fixed source: official canonical TRAIN `turn_on_the_stove/demo_33`, 79 stored observations, SHA256 `1c8bc2dcadcf2cccf9dd57a2d0c6c74e3f4386d08d284ee313704d83e98be6d1`; source stat unchanged. Selected observation arrays were independently SHA-checked during streaming. Fixed single-UID plan SHA256 `6618e2ac0e9e73836a2141b9d470bef1a237c94abd3bbe680a232d4887a69e53`; audited temporal bundle SHA256 `60e13380e1c8ebcc383b62d0998f4b327d0ae60e2374da958411a9e201e143a3`.
- Generic initial weights: `timm/vit_base_patch16_clip_224.openai`, cache revision `977e3dd0ec55ab8da155f2fbeb6b5f54948b6e3d`, file SHA256 `53b401837e5baa82115d3b6db60c6fff43cfd1a6412e48ed0193d54a69d2f993`. The checkpoint was loaded explicitly from its existing cache file, with URL/HF fallback disabled. Frozen model parameters were unchanged during checks.

## Observed result

The two cameras were encoded separately, in batches of 8. Radii 2/4/8 with stride 2 yielded 38/36/32 windows, respectively: **106 candidate-grid windows**, not detected or validated event boundaries. Each camera supplies 768-dimensional before/change/after descriptors; measured proprio channels have dimensions 3 (`ee_pos`), 3 (`ee_ori`), 2 (`gripper_states`), and 7 (`joint_states`). No RGB copy/cache was retained.

Remote output is `/data/guanchenhao/ts_bpp/audit/weak_window_frontend_smoke_20261001/`. The small audited feature bundle is also available in [`audit/weak_window_frontend_smoke_20261001`](../audit/weak_window_frontend_smoke_20261001/manifest.json). All six channels are finite, and both remote and local NPZ reload/hash checks passed. The seven bundle files occupy **1,318,777 bytes**. End-to-end check took **18.014 s**, including **8.825 s** for frontend extraction/model loading. NVML sampled peak was **983 MiB**; torch peak allocated/reserved were **414,787,584 / 492,830,720 bytes**.

The real RGB observations at source indices 0/39/78 were also passed through original BPP `TransformerObsEncoder` with the **same generic model object**, native transforms/normalization, and identity projection. CLS maxima were `6.4075e-6` (agentview) and `1.01328e-5` (wrist); both passed `atol=rtol=1e-5`. This is tolerance agreement, **not bitwise equality**: the frontend performs crop/resize on CPU, while native evaluation applies it on GPU. This numerical path difference is explicitly recorded; no policy weights were substituted. Full evidence: [`report.json`](../audit/weak_window_frontend_smoke_20261001.report.json).

## Unresolved research requirements

Visibility remains explicitly `unreviewed` with a conservative zero matcher score; success evidence remains `None`. These values do not say the scene is occluded or the demonstration failed. Proprio retains original coordinate units/axis-angle with identity standardization; semantic scaling and angle wrapping remain uncalibrated. Different scales of this one episode share the same realization/source group and cannot provide independent support. There was no multi-realization correspondence or completion-label validation. The planned 30-task, stratified independent quality audit remains required before W supervision is eligible for formal training.

The extraction PID `464940` exited and released its GPU context. At the post-exit check, GPU 0 was occupied by another user's PID `296983` (427 MiB, utilization 0%); no process was interrupted. Thus our allocation is released, but the whole device cannot be called idle. See [`gpu_release.json`](../audit/weak_window_frontend_smoke_20261001.gpu_release.json). Recheck C/G occupancy before any future use.

A preliminary SFTP upload mode error occurred before any GPU execution, was preserved in [`upload_notes.json`](../audit/weak_window_frontend_smoke_20261001.upload_notes.json), and was corrected only for the newly created empty upload. The actual GPU smoke ran once and succeeded.
