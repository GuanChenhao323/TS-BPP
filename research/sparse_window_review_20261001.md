# 1 Hz prompt 状态窗口与链连通性复核

2026-10-01，只读审查；未执行模型、训练、GPU、远端命令或权重下载。依据方法文档 M6/M10/M11/M13、实验文档 E5/E9、[稀疏窗口候选](sparse_prompt_state_protocol_20261001.md)及下列实际代码。本文不是候选规则的效果报告。

## 链连通性应记录什么

当前 `prompt_structure.py:170–180,202–231` 的 `state_valid`/`transition_valid` 只表示候选窗口经过 `gate>0` 后至少有一个可读 token，不表示物理状态或交互已经正确识别。`state_source_window_valid` 是 gate 前存在性，两者应分开。

对预测链的每条边记录必要的结构可通行条件：

```text
edge_available[i] = state_valid[i] & transition_valid[i] & state_valid[i+1]
```

同时报告整链是否全部可通行、第一条断边、断边原因、最长连续段，以及从模型实际初始化节点到 terminal 的剩余连通性。没有合法初始化时应为 unknown，不能替它指定 GT 起点。此布尔条件只是必要条件：它不验证语义、locator/verifier 的准确率、观测充分性或两次确认，不应命名为“任务成功率”。

原因可直接追踪：`evidence.py:88–101` 将 invalid state 的 locator 概率设为零；`belief.py:267–271` 拒绝越过紧邻下一状态的定位，`:297–320` 只有新证据支持、locator 指向 `i+1` 且连续确认后才提交完成。因此 `s_(i+1)` invalid 时，普通前进无法越过该断点；高 u 或 later state 高分不能修复它。允许从中间状态初始化（M10.4）不等于执行中允许跳过缺失过程；历史要求不可见时仍须 uncertain。

若 `g_i` invalid，`structured_runtime.py:357–360` 会阻止动作，继续为该 attempt 提交无效 effect 则在 `:317–318` 抛接口错误。报告应区别“结构拒绝/输入接口错误”和实际仿真执行失败，不自动用 learned query、sink 或全量 prompt 填回证据。

建议逐节点保存：预测 boundary time/action index、候选 pre/post 来源 key/帧索引/实际时间、到边界距离、exact/both/pre-only/post-only/none、gate 前后 token 数及独立来源帧数、来源复用次数、terminal 标记、state/g validity、断链位置。`state_source_windows` 是 flattened token 包围区间；精确集合必须用 `state_source_masks`（`prompt_structure.py:263–266`）。两相机的区域 tokens 不能被计成几十条独立时间证据。

## 候选规则的科学边界

- 同一批真实 tokens、同一组参数、同一次确定性 gate/boundary 输出，成对比较固定窗口和 nearest-observed；记录源码哈希、seed、阈值和选取规则。候选中点限制与 1s 上限是新实现选择，不是 MD 已有公式，也不保证密集边界都存在双侧观测。
- 一个边界只得到单侧观测，当前代码仍可能 valid；MD 未明定“两侧皆有”才有效。应如实分层报告，不能在汇总时称作双侧效果证据，也不能暗中加入双侧硬门禁改变执行条件。
- 窗口/来源距离/连通性仅作诊断时不改变方法。若据它移动/删除 boundary、合并 g、跳到下一可读节点、从完整 20 Hz 档案补入原 prompt 未提供的 RGB、复制 terminal 给内部节点，均改变结构或输入协议，不能标成普通诊断修复。当前主线保持原 20 Hz 动作/1 Hz 参考观测。
- W 标签可以按 M11.3 做 loss-only 单调时间窗口 assignment；不得进入前向 boundary、state validity、belief、beta、attempt 或 online quality。用 phase/predicate/retry 真值确保链通、按 GT 挑“正确的”观测或边界，属于 P/O 或 GT 泄漏。独立参考真值可以评价失败原因，但不回填 W。
- 完全无候选观测的窗口在现有 coverage loss 中被 `observed` 排除（`prompt_structure.py:250–256`）；连续门控无法凭空创造观测。离散 boundary 又不接 actor 的位置梯度（M6.3），不能期待选择正则自动解决断链。弱标签覆盖不足时保留 mask/unknown，按 M13.5/E5 报告，不能拿 GT 补齐后称纯弱监督。
- Local payload 已在 chunk 内混合动作/观测，按 source time 限制池化来源不等于严格限制全部原始信息依赖。门控图案/热图、低保留率和无 NaN 都不是必要信息或因果解耦的证明。
- 独立真实 terminal 是 M6 要求的输入，但原 BPP 1 Hz stride 不保证包含物理最后一帧。正式“相同输入”对照须明确共同 endpoint 处理；不能用同频率代替输入帧集合相同的证明。本轮完整 a′ 检查只证明该接口可构造。

## 可马上复用的真实 CPU 前向路线

原生调用链已核对：`config/task/libero_defaults.yaml:14–15` 的 `Ca=20,pad_end_prompt_actions=zeros` → `common/sampler.py:860–897,903–970` 完整 prompt 和观测 stride → `utils/prompt_util.py:41–111` 保留有效动作并补尾部 → `TransformerObsEncoder:318–347` 原 transforms/normalization/model/CLS → `PairPromptObsEncoder:797–824` 原 decoder lookup 后拼接当前 tokens。a′ 应保留这些视觉和数值约定，而不是换弱特征近似。

最小完整驱动可复用 `tools/check_prompt_tokenizer.py:115–177` 的严格 checkpoint 加载、normalizer、原生 RGB/旋转转换和真实源索引，但**该脚本本身强制 GPU 且只取尾部两个 chunk，不是现成完整 CPU 命令**。新隔离驱动应：

1. 设置 `CUDA_VISIBLE_DEVICES=''`、HF/Transformers offline、CPU 线程上限；复用现有环境与私有 LIBERO config。
2. 原 checkpoint 在 CPU 严格恢复完整 policy，取 `policy.obs_encoder.obs_encoder.prompt_obs_encoder` 同一对象和 `policy.normalizer.get_prompt_normalizer()`。不重新拟合或随机构造 normalizer，不改 pretrained 标志。a′ 新层 seed 固定、eval/no-grad，明确未训练。
3. 用纯时间合同限制到明确 TRAIN UID，再以 `Hdf5ReplayView(...time_protocol='r1_post_action',causal_contract=...)` 读取所有逻辑动作与每 20 步一个观测；`get_terminal_observation(uid)` 独立取实际末观测。按真实长度构造 action_valid，不能从零值推断。动作 7→10、ee_ori→6D 和 RGB 翻转/resize 复用原生 helper。
4. 数值 normalizer 各应用一次；调用 `LocalPromptTokenizer(**inputs)` → `OrderedPromptStructureEncoder(dim=768,heads=8,interaction_queries=8,local_layers=2,alternating_pairs=3).forward_tokens(tokens)`。`StructuredObsEncoder.encode_prompt` 也已封装同链，但输入必须先归一化。完整比较应复用同一 tokenizer 输出和 encoder 参数，避免不同随机模型混入窗口差异。
5. 保存完整 token/timestamp/source-frame mapping、所有预测边界/门控和链诊断，检查有限值、真实 terminal 无 action、所有有效动作一一覆盖、共享参数未变化、原生 CLS 容差对齐。随机头给出的边界/J/连通率只说明这一初始化的工程输出，不是学会语义分段、W 质量或任务能力。

已有且经先前回执核验的远端路径（本轮未重新远端 stat；执行前须核 SHA）：

| 内容 | 路径/固定哈希 |
|---|---|
| CPU Python | `/data/guanchenhao/envs/bpp-cu128/bin/python` |
| 原生代码/TS | `/home/guanchenhao/BPP`；`/home/guanchenhao/TS_BPP` |
| 已核 checkpoint | `/data/guanchenhao/bpp_runs/libero_all_seed0_5gpu_20260918/checkpoints/latest.ckpt`；SHA256 `cf6536049a6c27f635887b6570869f0272e9b727cd457eedb90f5eb285e16fae` |
| checkpoint 身份 | 自训原 LIBERO-130 seed0；不是作者 LIBERO-Gen checkpoint，也不是训练好的 TS |
| 现有 cache/config | `HF_HOME=/data/guanchenhao/hf_cache`；`TORCH_HOME=/data/guanchenhao/torch_cache`；`XDG_CACHE_HOME=/data/guanchenhao/xdg_cache`；`LIBERO_CONFIG_PATH=/data/guanchenhao/libero_config` |
| 10 TRAIN 时间合同 | `/data/guanchenhao/ts_bpp/audit/alignment_extension_20261001/causal_indices_v1/manifest.json`；SHA256 `60e13380e1c8ebcc383b62d0998f4b327d0ae60e2374da958411a9e201e143a3` |
| 已扩 35 UID 合同（须仅选原 10 TRAIN） | `/data/guanchenhao/ts_bpp/audit/causal_train10_val25_20261001/manifest.json`；SHA256 `4963b972d422b6c8d738320c3c079915a4f95f0ed13693339a8b4cf1b151261b` |

最小单条真实输入是 `libero_gen_goal_chain_hdf5/demonstration_data/libero_goal_chain_firststep_view/turn_on_the_stove_demo.hdf5::demo_33`，canonical 位于 `/data/guanchenhao/ts_bpp/data/canonical/` 下，同名 `.hdf5.manifest.json`。原长 79，R1 全部有效动作 raw 1..78；chunk 观测 raw `[0,20,40,60]`，独立 terminal raw 78，应为 **4 chunks + terminal**。源文件 SHA256 `1c8bc2dcadcf2cccf9dd57a2d0c6c74e3f4386d08d284ee313704d83e98be6d1`。时间从已审计控制时钟派生，不谎称原生传感器 timestamp 或成功标签。

`extract_weak_window_features.NativeGenericVision(...device='cpu')` 可以离线复用已有 CLIP 缓存，但其已保存 NPZ 只有 CLS 窗口描述，没有 4×4 patch 区域、动作编码和 normalizer，不能当完整 a′ 输入。其 generic 权重与自训 checkpoint 视觉参数也不是同一份已训练值。为这个有限 CPU 检查，优先沿用已测完整 checkpoint 严格加载，避免未经验证的裁剪 state_dict/config 重新装配。

上述实施路径已发给负责 `check_sparse_prompt_structure.py` 的独立同事；本报告不代替其未来的实际 CPU 回执。
