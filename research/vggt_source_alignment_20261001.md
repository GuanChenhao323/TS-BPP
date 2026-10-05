# 固定版 VGGT 源码阅读与 TS-BPP 对齐记录（2026-10-01）

本次两阶段累计完成固定 commit 中 **全部 83 个非媒体源码/文档/配置文件、16,189 行的全文静态阅读**（含 4 个零字节文件）。首轮读完 55 个文件、10,699 行；本轮再完整读完剩余 28 个文件、5,490 行。**83 文件快照的源码浏览已完成；88 个示例媒体未下载/阅读，外部第三方依赖包源码不在本次范围。** 没有运行 VGGT 训练或几何推理，源码读完不等于运行验证完成。

## 1. 来源与证据

- 官方仓库：`https://github.com/facebookresearch/vggt`。
- 固定 commit：`a288dd0f14786c93483e45524328726ab7b1b4ce`。
- 先读取两份方案的 M0/M1、M5.4、M19、E1.3，再查看官方固定 commit 的完整递归 Git tree，最后按调用链读取文件；不是先凭文件名作摘要。
- 快照位置：[references/vggt](../references/vggt)。这是 **Git tree + 官方 raw 文件快照**，不是带 `.git` 的 checkout。没有运行 demo 或 import 会自动下载权重的入口。
- [完整树](../references/vggt/_provenance/source_tree.txt)：171 个 blob；[原始 API 回执](../references/vggt/_provenance/git_tree.json)未截断。
- [下载回执](../references/vggt/_provenance/download_receipt.json)：取得 83 个源码/文档/配置文件，共 599,832 bytes；每个文件均用 `SHA1("blob " + size + NUL + bytes)` 对照官方树 blob OID，另记录 SHA256。没有下载权重、数据或安装包。
- [逐文件阅读记录](../audit/vggt_source_read_20261001.jsonl)：**111 条追加历史**，含 commit、path、SHA256、Git blob OID、read_range、read_complete、use、decision、unresolved。前 83 条原样保留，包括首轮的 28 个 false；后 28 条记录实际补读完成。应按 `(repo,commit,path)` 取最后一条得到当前 **83/83 complete**，不能简单把历史 false 计为当前未读。
- [阅读汇总](../references/vggt/_provenance/read_summary.json)。最终阅读清单 SHA256 为 `34dd4b89e429dc6d341fc6bd101b0541c8c1c62dc5e43435fb86b30de0f273a8`；其前 83 行的 SHA256 仍为 `1cf9969cffe398a3dd4466f1fc2a228cf7b1a1222a2d005ee43e692e0e170f35`。
- 补读开始记录为 **2026-10-01T09:15:29.422739+00:00**，最终完成记录为 **2026-10-01T09:18:43.575501+00:00**；三个实际读取批次的 UTC/文件清单见 [remaining_read_events.jsonl](../references/vggt/_provenance/remaining_read_events.jsonl)。首轮只有日期的字段保持原样，没有杜撰精确时间。
- [最终完整性核验](../references/vggt/_provenance/verification_complete.json)与首轮 [verification.json](../references/vggt/_provenance/verification.json)分开保留。
- [imports 清单](../references/vggt/_provenance/import_inventory.json)仅为 AST 生成的索引，**不是人工阅读证据**。全文终端输出发生两次截断，已分别补读 `trainer.py:245–370` 和 `demo_gradio.py:470–570`，覆盖被截断段。

本次记录独立保存，没有补写过去的阅读时间或修改公共 `source_read_manifest.jsonl`，不能用本次阅读倒推此前已履行完整阅读要求。

## 2. 实际读完的范围

| 范围 | 全文阅读文件 |
|---|---|
| 模型 | `vggt/models/{aggregator,vggt}.py` |
| 全部 layers | `__init__,block,attention,mlp,layer_scale,drop_path,patch_embed,rope,swiglu_ffn,vision_transformer.py` |
| 全部 heads | `camera_head,dpt_head,head_act,track_head,utils.py`；`heads/track_modules/{__init__,base_track_predictor,blocks,modules,utils}.py` |
| 前后处理/几何/轨迹可视化 | `utils/{load_fn,pose_enc,rotation,geometry,helper,visual_track}.py`；`dependency/distortion.py` |
| 可选 COLMAP/VGGSfM | `dependency/{__init__,np_to_pycolmap,projection,track_predict,vggsfm_utils,vggsfm_tracker}.py`；`dependency/track_modules/{__init__,base_track_predictor,blocks,modules,track_refine,utils}.py` |
| 演示入口 | `demo_viser.py`、`demo_gradio.py`、`demo_colmap.py`、`visual_util.py` |
| 训练入口与目标 | `training/launch.py`、`trainer.py`、`loss.py`、两个默认 YAML |
| 训练主循环直接工具 | `train_utils/{checkpoint,distributed,freeze,general,gradient_clip,logging,normalization,optimizer,tb_writer}.py` |
| 全部数据实现 | `training/data/{dynamic_dataloader,worker_fn,composed_dataset,augmentation,base_dataset,dataset_util,track_util}.py`、`datasets/{co3d,vkitti}.py`、`preprocess/vkitti.sh` |
| 文档/依赖/许可/维护 | 根 README、training README、docs/package、pyproject、两份 requirements、LICENSE、`.gitattributes`、`.gitignore`、CODE_OF_CONDUCT、CONTRIBUTING |
| 空文件 | `training/__init__.py`、`training/data/__init__.py`、`training/train_utils/__init__.py`、`dependency/track_modules/__init__.py`；逐个确认 0 bytes，read_range=[] |

**`heads/track_modules` 与 `dependency/track_modules` 是两套不同实现，本次均已全文读。** 前者是 VGGT TrackHead 内部追踪链；后者供可选独立 VGGSfM 追踪/重建流程使用，不能混用接口或把外部 tracker 权重称作 VGGT Block 权重。

快照内没有剩余未读源码。PyTorch、HF Hub、einops、Hydra、iopath、fvcore、wcmatch、PyCOLMAP、LightGlue、Kornia、DINO/VGGSfM Hub 仓库及其他外部包内部源码没有逐行审阅，未安装/运行。读取本仓库的调用方不能算读过这些第三方完整实现。

## 3. 原模型实际调用链

```text
VGGT.forward(images[B,S,3,H,W], query_points=None)
  └─ Aggregator
      ├─ ImageNet mean/std → DINO ViT-L/14 patch encoder
      │   └─ PatchEmbed → CLS/位置插值/register → NestedTensorBlock(Tensor路径)
      │       └─ MemEffAttention fallback → Attention/MLP/LayerScale
      ├─ 相机 token + 4 个 register tokens + patch tokens
      ├─ 2D RoPE 的网格位置；首帧与其他帧有不同的特例 tokens
      └─ 24 对 frame Block / global Block
          ├─ frame: [B*S,P,D]；global: [B,S*P,D]
          ├─ Block: pre-LN → attention → LayerScale → 残差
          │          pre-LN → MLP       → LayerScale → 残差
          └─ 缓存层 4/11/17/23（及最后层），拼接 frame/global 为 2D
  ├─ CameraHead → 4 次迭代 pose 编码预测（上次预测 detach）
  ├─ DPTHead → depth/conf 与 world_points/conf
  └─ 有 query_points 时 TrackHead
      └─ feature-only DPT → BaseTrackerPredictor
          └─ CorrBlock + EfficientUpdateFormer + 空间/时间 attention
```

证据：`models/aggregator.py:51–180,187–311`；`models/vggt.py:18–98`；各 heads 文件全文。模型权重不是 Block 源码的一部分；Block 随机初始化不能称 VGGT 几何预训练。

固定源码树中没有 `position_embedding.py`；相关实现实际在 `layers/rope.py`、DINO 的 `vision_transformer.py` 和 DPT 的 `heads/utils.py`，本次均全文读取。

原 Attention 的普通 Tensor 路径只有 `forward(x,pos=None)`，SDPA 未接任意 padding mask。`XFORMERS_AVAILABLE=False`，nested list 路径会拒绝；不能因为源码中有 `MemEffAttention` 名字就声称已获得 xFormers padding 支持。TS 按 M5.4 独立处理每条无 padding prompt 是有源码依据的。

## 4. 与当前 TS wrapper 的对应及 LayerScale 修正

首轮审阅时 `implementation/tsbpp/selection.py` SHA256 为 `5b8dc021f0203561336f367ae10530bb9d8dcee5a294103d1aaf775e573ec407`，读完全文。以下表格保留该次发现；补读结束时再次只读核对其 Block 构造，主线程已经显式加上 `init_values=0.01`，当前文件哈希与核对 UTC 另记于 read_summary。模型测试属于主线程的独立回执，不作为本次静态阅读的执行结果。

| 项目 | 固定版官方 Aggregator | TS 方案/审阅时实现 |
|---|---|---|
| 输入与视觉 backbone | 图像，经 DINO patch encoder | 原 BPP 共享 CLIP + proprio/action tokens；不替换 BPP 当前 CLS 通路 |
| Transformer | 24 frame + 24 global，D1024、16 heads | 2 层 local payload + 3 对 chunk/global，D768、8 heads |
| 内容路径 | frame/global 特征交给几何头 | local payload 保持局部；context 仅产生 gate/boundary |
| 位置/特例 token | 2D RoPE、相机/register、首帧特例 | 按 M5.4 不接这些图像专用假设 |
| QK norm | Aggregator 显式 true | 当前 false；文档没有要求复制完整 Aggregator 的所有超参 |
| LayerScale | 两条交替路径显式 `init_values=0.01` | 审阅快照未传值，Block 默认 None，因此 `ls1/ls2=Identity`；M5.4 列明的组件漏接 |
| checkpoint | 由 Aggregator/DINO wrapper 调用 `torch.utils.checkpoint` | TS `_apply_block` 显式开关、训练时 `use_reentrant=False`；不是 Block 内置自动启用 |

**LayerScale 判断与最小建议：** M5.4 明确写复用 Block 的 attention/MLP/**LayerScale** 组件，首轮的 Identity 不能算已启用 LayerScale，属于实现漏接。两份 MD 没指定 TS 的初始化值；采用所借鉴的官方交替层默认 **0.01** 是有直接来源的工程选择：`aggregator.py:70` 默认值、`:90` 和 `:107` 两处传参。不要误取私有 DINO patch encoder 的 **1.0**（`:155,180`），也不要把 LayerScale 类自身 **1e-5** 默认值当成已有 wrapper 的配置。主线程现已显式补 `init_values=0.01`；本审阅未修改 selection/model/tests，未迁移 checkpoint 或声称修正后训练已成功。

这项修正保留原 Block 文件，只改调用配置，随后应核对 LayerScale 参数进入 optimizer/EMA/state_dict，并以 CPU 测试确认梯度；这些执行验证由主线程负责。本报告只有来源与静态审阅结果。

## 5. Vendor 是否真实来自该版本

六个已有 vendored 文件（`block.py,attention.py,mlp.py,layer_scale.py,drop_path.py,LICENSE.txt`）逐字节与本次固定 commit 快照相等，且与既有 `SOURCE.json` 的 bytes/SHA256 一致；未发现这六个文件被本地改写。`SOURCE.json` 本身是来源回执，不是源码阅读证明。

| 文件 | SHA256 |
|---|---|
| aggregator.py（新完整来源） | `c994d7231eda2380f208355a64bce3cd7c4b97ef06393355e632415bfc1513e5` |
| block.py | `4f2303fb83b63655d17aac7d4937772093dcc5b27c73b6ea2f727a4068131b51` |
| attention.py | `883b82b8fd1d833e4b7060a97cff44aa677288e2f91415763d0deac48d111469` |
| layer_scale.py | `83586eaa81ef11828b1001f3dd85747ba362df23ddb57c8454b2eba279f5a558` |

完整文件哈希见下载/阅读 JSON，无须再拷贝模型或数据。许可证已全文读：一些层文件头注明 Apache 2.0，而该固定仓库根文件为 VGGT License；保留两者原文与来源，不把整个仓库或几何权重概称纯 Apache 2.0。源码许可与不同 checkpoint 的许可不能混为一谈；本轮未取任何 checkpoint。

## 6. 训练/演示入口的实际边界

- `training/launch.py` 用 Hydra compose 后调用 Trainer；默认 YAML 是 Co3D fine-tuning 示例，冻结 aggregator、只启 camera/depth、AdamW、BF16、DDP、梯度累积。README 明说是训练框架重实现；不能把它当 BPP 训练配置或原论文训练逐项等价证明。
- `Trainer._step` 是 `model(images)` → 几何 MultitaskLoss。其 GT 包含相机/深度/点图，不适合替代机器人 locator/effect 标签；tracking loss 分支明确 `NotImplementedError`（`loss.py:74`）。
- 原训练恢复存在静态可见接口问题：`construct_optimizers` 返回 list（`optimizer.py:273`），恢复却访问 `self.optims.optimizer`（`trainer.py:216`）；保存 `prev_epoch`，加载检查 `epoch`。当前 TS 不使用此训练器，未对其运行或修复。
- Viser/Gradio 用完整模型预测并可视化；COLMAP 入口另带可选 VGGSfM tracks/BA。Gradio 在模块顶层创建模型、下载权重，末尾启动 share 服务，所以本次只读，未 import/启动；其外部服务、权重、图像未访问。
- 保留原 BPP 训练器、normalizer、图像预处理与 diffusion decoder/loss；可直接复用的最小 VGGT 执行依赖仍是这五个原始层文件与 TS 自己的 wrapper。阅读更多原 VGGT 源码是核对边界，不是授权引入额外几何任务或替换模型。

## 7. 补读调用链与不采用的理由

- **COLMAP/VGGSfM：** `demo_colmap` 的可选分支经 `track_predict` → `vggsfm_tracker` → `dependency/track_modules` 完成粗/细匹配，经 `np_to_pycolmap` 转重建对象。`vggsfm_utils` 会另取 VGGSfM tracker 权重、DINO 帧排序 backbone、LightGlue 的 ALIKED/SuperPoint/SIFT；这些下载调用只读未执行。它解决跨图像几何跟踪/BA，不是机器人阶段证据模块，不纳入 TS 的依赖、训练标签或网络替代。
- **Co3D/VKitti：** `dynamic_dataloader`/`composed_dataset` → dataset → `BaseDataset`/`dataset_util` 做图像、深度、相机、点图变换，`track_util` 以深度投影/遮挡检查及合成 epipolar negatives 生成几何轨迹标签。它们不提供 missed-grasp/成功真值，不用于改写 BPP 的图像预处理、动作时钟或数据划分；`vkitti.sh` 的下载解压命令未执行。
- **实际边界而非运行失败断言：** Vkitti 的 `split` 没有独立筛选训练/验证 sequence，它使用传入根目录的同一 list/glob；数据划分须由外部目录保证。`composed_dataset` 的可选 `load_track` 路径直接访问 `batch['tracks']`，而当前 Co3D/VKitti 返回值不提供该键，默认关闭不能证明开启可用。`np_to_pycolmap.py:58–60` 在计算投影差后才把相机后方点投影值改成大数，已有差值不会随之变化，不能据这段声称已排除后方点。这些是完整阅读发现的静态问题；当前 TS 不调用对应分支，本轮不运行或修改它们。

阅读结论仍是复用固定版原 Block 并自建方案要求的 wrapper，保留 BPP 的 20 Hz 动作/1 Hz prompt 原设置；额外读完的数据与重建工具不会自动改变主实验方法。

本次新增仅限 `references/vggt` 源码快照与其 provenance、独立阅读 JSONL、本报告。未修改 BPP、TS 模型或测试；没有 GPU、训练、定时器、数据/权重下载和包安装。静态阅读与哈希核验不构成物理恢复成功或科研效果证据。
