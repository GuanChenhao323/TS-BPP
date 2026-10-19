# K11 P0 — spatial backbone weights: DINOv3 not relayed → DINOv2 fallback (weights rule (a)); 196 patch tokens confirmed

SSH executor, 2026-10-19 (UTC). Runbook Phase 1e "Weights (before Phase 0)".

## timm per machine
| machine | timm | `vit_base_patch16_dinov3.lvd1689m` constructs | `vit_base_patch14_dinov2.lvd142m` constructs |
|---|---|---|---|
| 0414 | 1.0.20 | yes (timm Eva) | yes |
| 1012 | 1.0.20 | yes | yes |
| 1010 | 1.0.20 | yes | yes |
| A100 | 1.0.20 | yes | yes |
No timm upgrade needed or done (rule (b) not triggered).

## Files
- `/data/guanchenhao/ts_bpp/weights/` created on the NAS (seen by 0414 / 1012 / 1010; the A100 server does NOT see the NAS —
  a v11 run there needs a local copy).
- **DINOv3** (`vit_base_patch16_dinov3.lvd1689m/model.safetensors`, PI relay): **not arrived** when Phase 0 was ready
  (2026-10-19 00:10 UTC) → rule (a).
- **DINOv2** (`vit_base_patch14_dinov2.lvd142m/`): fetched 2026-10-19 00:14 UTC on 0414 from `hf-mirror.com`
  (the servers cannot reach huggingface.co; user-approved), verified against the official Hugging Face API
  (`api/models/timm/vit_base_patch14_dinov2.lvd142m/tree/main`):
  - `model.safetensors` 346 334 872 bytes, sha256 `55cbb5d887b336d430e649c277b85a1429e724871f9d02ac16203235886d8c7b` = official LFS oid ✓
  - `config.json` 614 bytes, git blob `b562ef6df62b879f26f35498d66f86386aee68bf` = official ✓

## Load / forward check (`k7/k11/k11_weights_check.py`, CPU, `$AUD/k11_p0/weights_dinov2.json`)
- `timm.create_model('vit_base_patch14_dinov2.lvd142m', pretrained=True, pretrained_cfg_overlay=dict(file=...),
  num_classes=0, dynamic_img_size=True)`, zero batch (1, 3, 196, 196) → `forward_features` (1, 197, 768), finite;
  `num_prefix_tokens` 1 (CLS), registers 0 → **196 patch tokens** after dropping the prefix.
- `ksp11.spatial.FrozenSpatialBackbone('dinov2_b14', file, 196)`: `weights_loaded` true, dim 768, prefix 1, output
  (2, 196, 768) on a (2, 3, 224, 224) input, deterministic (two calls equal), frozen (no parameter requires grad), finite.
- DINOv3 (1 CLS + 4 registers expected): not checkable without the file; `test_real_backbone_196_tokens_frozen_deterministic`
  stays skipped (it is hard-wired to `dinov3_b16`).

## Consequence (rules (a) / (c))
Everything in Phase 0 and the Phase 1 / Phase 2 launches runs with config `ksp11_dinov2` (= `ksp11_chain` with only
`spatial_backbone: dinov2_b14, spatial_input: 196` changed; diff checked) and `--spatial-weights` = the DINOv2 file; the
preparation pins `/mnt/data/gch/data_guanchenhao/ts_bpp/weights/vit_base_patch14_dinov2.lvd142m/model.safetensors` +
sha256 `55cbb5d8…` in every resolved config. The 7-ep main uses DINOv2 (rule (c)); DINOv3 becomes a 2-ep ablation when it
lands.
