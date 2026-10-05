# 原 BPP 1Hz 参考观测下的状态证据方案

状态：候选规则已实现，170 项相关 CPU 回归及 10 条真实完整 TRAIN prompt 的成对工程检查通过；随机边界头未产生内部边界，内部窗口收益仍无结论。默认 `state_window_mode="fixed"` 保留，候选须显式指定 `nearest_observed`，尚未用于正式训练或证明语义有效。用户最新指示“遵循他的来”优先：主实验继续原 BPP LIBERO 的 20Hz 动作、每 20 动作一次参考图像/本体（1Hz）。5Hz 不设为默认；不修改正在运行的基线或 13/7 个完整 epoch。

## 来源与问题

`BPP/behavior_prompting/train_network/config/task/libero_defaults.yaml:14` 明示该频率关系；Combination/Chain modifier 未覆盖此值。M6.4 要求有限、区分 pre/post 的状态证据窗口，未指定 ±0.1s。该数值是当前实现选择。

10 条已审计 TRAIN UID 的真实控制时钟检查：候选动作时刻距真实两端至少 0.2s，1846 个候选中仅 450 个在 ±0.1s 内有非 terminal 参考观测（24.38%）。所有候选双侧支持为零。原代码 literal float64 比较另列 397/1840；不可将舍入差异或扩大时间窗包装成额外观测。见 `audit/prompt_state_time_support_20261001.json`。

这不是预测边界错误率。模型实际选择的边界、图像内容、gate 后保留证据及 W 语义质量仍须单独测量。

## 候选规则与边界

对预测内部边界 b_i：

1. 用相邻预测边界中点限定局部范围：L_i=(b_(i-1)+b_i)/2，R_i=(b_i+b_(i+1))/2。这是待验证的保守实现选择，不是方法 MD 已指定的公式。
2. 按每个真实观测来源的时间轴，在该范围内分别选最近的 pre（t<b_i）和 post（t>=b_i）观测，单侧最多一个时刻；候选与边界距离另设不超过固定原生参考采样间隔 1s 的上限。保留该帧已编码的区域 tokens；不新增图像、不插值观测、不以缺帧为由扩大上限。
3. 继续现有门控和相对时间/pre-post 编码。独立 terminal 只为最终状态提供证据，不借给内部节点。没有候选或 gate 全零仍为 invalid/unknown。
4. 不移动/删除预测边界，不向 forward 注入 W/GT，不自动把两个 g 合成一个复合交互。区分 exact、both、pre_only、post_only、none，记录来源索引、真实时间差、相邻节点复用同帧次数、gate 前后覆盖。

tokenizer 已新增按实际 `obs_keys` 区分的 `source_ids/source_names`；相机区域共享各自真实帧的来源和时间，动作 source 为 -1。窗口按来源分别选择，回归覆盖异步双相机、缺帧、多区域同帧、密集边界、末态隔离与 gate 后再次失效。粗 modality IDs 不再被用来假定双相机同步。

## 已接入的代码与诊断

- `implementation/tsbpp/state_evidence_windows.py`：只从既有时间元数据选择真实帧，离散选择脱离梯度；不改边界或补观测。每来源最多一个 pre 和一个 post 时刻；保留该时刻全部区域候选，随后仍受原 gate 控制。中点恰好重合允许共享帧，显式记录复用。
- `prompt_tokenizer.py`：只增来源元数据；`prompt_structure.py`：显式候选模式、gate 前后状态/交互有效性、逐边必要支持和每个节点到 terminal 的连续支持。路径标志只说明结构证据是否缺失，不是任务可完成或语义正确的证据。
- `structured_supervision.py`：候选模式按 gate 后实际所选观测的最早/最晚时间进行 W 窗口对齐，缺失状态仍被 mask；不沿用名义 ±0.1s，不新增 W 标签或向前向提供 GT。
- [回归回执](../audit/sparse_window_candidate_validation_20261001.json)：170 项 CPU 检查通过，记录实际命令、环境和源文件 SHA。检查包括 fixed 行为保持、same-input 配对、空证据仍 invalid、监督窗口以及 runtime/训练边界。没有 GPU、训练 epoch 或 rollout。

候选窗口只限定 pooling 的来源；尚不改变 `local_payload` 在 chunk 内的既有信息混合。W 的时间包围区间也不等于区间每个时刻都有观测。

## 不能用窗口调整掩盖的限制

- 1Hz 观测无法保证区分发生在两帧之间的每个细粒度状态变化。有观测时间支持也不等于物理状态已可辨识。
- 当前 runtime 常规 completion 提交要求 locator 指向紧邻的下一状态；该状态 invalid 时，其概率被 mask，结构链可能无法推进。必须报告整条链是否可执行，不能只报告平均 token 覆盖率。
- 自动合并缺证据节点会改变 J、交互要求和恢复粒度，属于科学协议变化。当前没有启用此操作。
- 局部 payload 在取证前已混合 chunk 内的观测/动作。限制 pooling 来源不等于严格限制原始信息依赖；不能据此声称必要/冗余信息已因果解耦。

## 真实完整输入检查及结论边界

2026-10-01 09:41:11–09:43:01 UTC，`tools/check_sparse_prompt_structure.py` 在远端 CPU 4 线程完成 10 条完整 TRAIN prompt，共 1916 个真实动作、101 个非 terminal chunk、10 个独立 terminal chunk、6023 个 tokens（单条 263–1055）。复用已存在且 SHA 锁定的自训原 LIBERO-130 BPP checkpoint 的真实视觉网络和 prompt normalizer；这不是作者 Gen checkpoint，也不是 TS 公平训练初始化。新增 tokenizer 投影和完整 d768/8-head/8-Block 结构层为 seed0 未训练参数。

- 严格 checkpoint 加载无缺键，参数和 normalizer 前后 SHA 相同。所有动作完整且仅覆盖一次；真实 terminal 不含动作，也未借给内部节点。
- 同一 tokenizer 输出、同一 encoder 参数，分别运行 fixed 与 nearest；gate、boundary logits、local payload、selector context 全部逐位相同。
- **全部边界 logits 为负（约 -0.35546 至 -0.04609），在既定 0.5 阈值下，10 条均为起点→终点，内部边界总数为 0。** 两种规则都得到 20/20 有效端点，10/10 整链具备 token 支持；所有模态的 gate 也均为正，未形成 token 删除。这是随机头退化为单段的输出，不能被写成语义分段、恢复成功、冗余删除或窗口改进。
- 峰值 CPU RSS 为 9,867,984,896 字节（约 9.87 GB）；全程 0 GPU、0 optimizer step、0 rollout。未调 seed/阈值来制造窗口收益。

实际命令、源 SHA、逐帧索引和两种模式完整诊断分别见 [command](../audit/sparse_prompt_structure_cpu_20261001.command.sh)、[run receipt](../audit/sparse_prompt_structure_cpu_20261001.run.json)、[report](../audit/sparse_prompt_structure_cpu_20261001.json)。合成回归覆盖了内部窗口行为；本次真实检查没有产生足够的内部预测节点，故不支持真实内部窗口性能结论。

两种 TS 候选模式使用相同的完整输入及独立 terminal。原 BPP 的 1Hz stride 并不保证含物理末帧，TS 按 M6 加了独立真实 terminal；正式公平对照还需明确共同 endpoint 协议，不能以“同为 1Hz”声称完整帧集合相同。

## 下一项工作

先建立并审核 W 的边界、状态对应和 effect 正负样本质量，再训练/校准对应 head；使用有内部预测节点的模型重复本次同输入配对诊断，记录 gate 前后证据、距离、复用和断链。现有真实前向已足以验证接线，无需更换随机种子或阈值来追求有利结果。整条链仍无可靠证据时保留拒识，不制造有效状态。原始 1846 个候选时刻统计仍作为时间支持诊断，不能替代训练后结构或任务评估。

本轮准确改动文件：`implementation/tsbpp/{prompt_tokenizer,prompt_structure,structured_supervision}.py`，新增 `implementation/tsbpp/state_evidence_windows.py`；修改对应三个既有测试，新增 `implementation/tests/test_state_evidence_windows.py`；新增 `tools/check_sparse_prompt_structure.py`。另更新本协议及 `research/structured_method_alignment_20261001.md`，保存独立审查与 audit 回执。没有修改原始两份 MD、BPP 源码、训练配置或运行中的冻结源码。
