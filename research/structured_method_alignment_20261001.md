# 新模块方法对齐复核（2026-10-01）

用户要求解释当前实现并检查是否做对。首次核查为只读；随后在用户授权的继续工作中修正了下列实现偏差。原始两份方法/实验 MD、冻结基线训练、数据和 epoch 均未修改。

16:45（北京时间）远端实时检查：Combination 正式基线 6 个 rank 的 PID/命令均匹配且存活；已完成 6/13 epoch，正在第 7 个，`max_train_steps=null`。此前结束的是主动开发这一轮，不是这项基线训练。

## 已修复并验证

- **M11.1 动作监督掩码。** `structured_training.py` 的离线动作目标现在只取 `action_valid & query_valid`，不再乘预测 runtime 的 `valid_rows`。uncertain/completed/stopped 的 runtime/β/零 lookup 和在线禁止执行保持原样，不灌 GT stage，不另开原始 prompt 回退。离线这些行使用 current + 零 lookup 训练扩散网络；新增 `action_steps_without_lookup` 和 `action_fraction_without_lookup`。没有有效动作时该比例为 null，并记录 loss skipped。高比例仍意味着结构分支没有参与这些动作监督，不能把这一修复当成已解决 W 冷启动。
- **M10.6 结构类型/顺序。** `prompt_structure.py` 对有效 lookup memory 加 2×D 可学习 s/g 类型向量与不限最大节点数的正弦顺序编码：s_i=2i，g_i=2i+1。Kg 子 token 共享节点序号，内部顺序仍由原 query 表达。locator/verifier 的 states/transition_tokens 内容保持不变；无效 memory 仍为零，padding 位置记录 -1。
- **M5.4 LayerScale。** `selection.py` 显式设 `init_values=0.01`，采用固定 VGGT commit `a288dd0f14786c93483e45524328726ab7b1b4ce` 的 Aggregator 交替层默认值；与 DINO patch encoder 的 1.0 区分。8 个 Block 的 Attention/MLP 两条残差都使用官方 LayerScale；没有载入几何权重。新增检查验证所有 QKV/LayerScale 有梯度、零 scale 真正关闭残差，以及 checkpointing 前向/梯度一致。

最新 [validation](../audit/method_alignment_final_validation_20261001.json)：155 项 CPU 检查通过，0 失败；真实 native 小模型/临时 HDF5，0 GPU、0 epoch，不是正式实验成绩。完整回归发现原 parity 测试错误要求不同 MHA kernel 的 FP32 概率逐位一致（约 3e-8 差异）；关闭 fastpath 可消失。仅将连续 belief/概率/β 断言改为已有 conditioning 的 rtol=1e-5、atol=1e-7；离散状态/attempt/时钟/预算仍精确比较，生产 runtime 未改。

源码/测试精确改动：`implementation/tsbpp/{structured_training,prompt_structure,selection}.py`；`implementation/tests/{test_structured_training,test_prompt_structure,test_structured_inference,test_vggt_encoder}.py`（最后一项新增）。文件 SHA 和实际命令见 validation。先前 147/153 项检查及 LayerScale 补齐前的执行报告属于对应历史版本，不代表当前模型的完整检查。

## 正式 TS 训练前仍必须处理

1. **动作级边界与稀疏参考观测之间的覆盖不足已实测。** 当前原生 prompt 配置每 chunk 20 个动作、每模态一个观测，代码默认状态窗口 ±0.1 秒。在 10 条已审计 TRAIN UID 的真实时钟上，1846 个合法候选内部边界中 450 有时间支持、1396 无支持（24.38%；inclusive 浮点容差 1e-9）。源码 literal 浮点比较另列为 397/1840，避免隐藏阈值舍入。独立 terminal 从未为内部状态补证据。这是选择前可用时间支持率，不是预测边界错误率或任务成功率。见 [诊断报告](../audit/prompt_state_time_support_20261001.json)。用户答复“可以增加到5hz，但是原始BPP是多少？遵循他的来”；按最后的约束，主实验维持原 BPP 20Hz 动作、1Hz prompt 观测（`libero_defaults.yaml:14`；Chain/Combination modifiers 无覆盖）。5Hz 不改为默认。±0.1s 是当前实现选择，M6.4 并未指定该数字。现已实现显式 `nearest_observed` 候选：按独立来源、预测边界中点和 1s 距离上限选择既有 pre/post 帧，gate 全零或无观测仍 invalid。固定模式和输入采样保持不变；候选未用于正式训练。新增来源/窗口/W 对齐与整条链必要支持诊断，最新 [170 项 CPU 回归](../audit/sparse_window_candidate_validation_20261001.json) 全通过；真实完整 prompt 配对检查与科学限制见 [候选协议](sparse_prompt_state_protocol_20261001.md)。不能把窗口存在性当语义可观测性。
2. **真实监督和恢复条件尚未齐备。** window mapper 只消费经过核验的观察弱标签，不生成可靠成功/失败标签。quality、history_sufficient、rollback condition 仍需在线观察实现及开发集校准。正式 workspace 全任务采样和 LIBERO runner 尚待接线。

## 解释时必须保持的边界

- gate=0 的列在状态/交互 pooling 的 K/V 中被删除；此前视觉编码、局部编码和全局上下文计算仍已完成，不能据此宣称整网提速。
- beta=0 对 g 的阶段偏置是 `log(beta+1e-6)` 的有限抑制；state/sink 保持中性。它不是把当前阶段之外的有效 g 全部禁止读取。
- 局部 payload 在门控前已有 chunk 内信息混合。被删 token 的信息可能存在于保留 token 中；state 的 source mask 不等于其全部原始信息依赖。选择率不是物理必要性或因果解耦的证明。
- 默认 actor beta detach。实际 L_loc/L_match 监督各步 head；可微 prior 的测试不意味着动作 loss 已经训练了跨步核验能力。没有可信 W 时，专有 locator/verifier/evidence 参数缺少相应语义监督。
- L_inv 目前仅有同 query、同噪声、同 timestep 的可调用原语；主 batch 没有构造经过核验的兼容 prompt 对，因此该项实际为零。
- 连续 U=4 是四个决策点，正式训练仍为 Combination 13 / Chain 7 个完整 epoch。

后续顺序：确定并验证参考观测/状态窗口协议；接入具有覆盖率和正负样本证据的 W 及在线条件；然后打通正式 TS workspace/runner。在这些事项完成前，不把当前模块测试结果表述为正式 TS 训练就绪或科研效果。
