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

## Addendum 2026-10-19 10:42 UTC: DINOv3 fetched (user-approved; no PI relay had arrived)
- `timm/vit_base_patch16_dinov3.lvd1689m` (= `facebook/dinov3-vitb16-pretrain-lvd1689m`, ViT-B/16 distilled from the DINOv3 7B
  teacher, LVD-1689M; licence: Meta DINOv3 License, `LICENSE.md` stored next to the weights) is NOT gated on the Hub; fetched on
  0414 from `hf-mirror.com` into `/data/guanchenhao/ts_bpp/weights/vit_base_patch16_dinov3.lvd1689m/`, verified against the
  official Hugging Face API:
  - `model.safetensors` 342 579 728 bytes, sha256 `1f9ed8a2378d65e24bb710ba522ac9fa7be4e036d7aefb4384ce022833926332` = official ✓
  - `config.json` git blob `6e181ce8178040dc7eadd23c2749c9be9fbf0794` ✓, `LICENSE.md` `f531b1e6b5ab2318957bbf8ad1bda9f800a23e17` ✓
- Load / forward (`k11_weights_check.py dinov3_b16`, `$AUD/k11_p0/weights_dinov3.json`): zero batch (1, 3, 224, 224) →
  (1, 201, 768), finite; prefix **5 = 1 CLS + 4 registers** → **196 patch tokens**; `FrozenSpatialBackbone('dinov3_b16', file, 224)`:
  weights_loaded, (2, 196, 768), deterministic, frozen.
- `test_real_backbone_196_tokens_frozen_deterministic` with `KSP11_SPATIAL_WEIGHTS` = this file: **passed** (it was the one skip).
- Rule (c): the running 7-ep main (`k11_chain`, DINOv2, started 09:58 UTC) stays on DINOv2; DINOv3 is the 2-ep backbone
  ablation (Phase 3 item 7) when a free set exists.
