---
title: 动作条件跨图匹配：aug w3、四卡与两 epoch 筛选协议
date: 2026-11-15
data_protocol_reference: k12E_l2
data_protocol: canonical_aug100_35_w3
training_plan: single_candidate_reuse_existing_baseline
status: implemented_manual_launch_pending_preflight
implementation_status: implemented_and_reviewed
training_started: false
screening_criterion_status: confirmed_by_user_20261115
---

# 动作条件跨图匹配：aug w3、四卡与两 epoch 筛选协议

> **2026-11-15 最新决定：只训练最新候选，复用已有 Screen E 的两 epoch L2 基线。** 用户已明确选择与该基线对齐：使用 `canonical_aug100_35` 的 3／5 cm、5233 条、w3 子集。本轮不重训 L2，不训练自注意力消融组。此前讨论过的完整 aug w3 池（11375 条）及过滤扩展池（7998 条）均不用于本轮；数据版本与 normalizer 口径以本文第 4 节为准。

## 1. 本轮决定与执行状态

**目标：在有挪位增广的条件下，检验带示范动作／事件条件的跨图匹配，能否在保住 clean 的同时优于同条件 L2。** 代码已实现，训练尚未启动。用户最新要求仅完成实现、审查、提交与服务器同步，由用户在目标开发机手动启动；最新修订移除启动主机名限制，统一使用共享 NAS 绝对路径。

| 项目 | 本轮状态 |
|---|---|
| 方法方向 | 用户认可第一条方向：让示范中的动作／事件信息参与空间定位，采用轻量跨图交互；沿用讨论中的仅动作损失方案 |
| 增广数据 | 用户已确认对齐 Screen E：`canonical_aug100_35`＋`canonical_256_aug100_35`，5233 条增广轨迹、权重 ×3 |
| R 输出槽数 | 用户已确认每视角 1 槽，主相机与腕部合计 2 槽；不恢复旧四槽配置 |
| GPU 与筛选长度 | 用户指定全部使用 4 卡，先完成两 epoch 效果筛选 |
| 完整调度 | 沿用已核对的 Screen E 完整 7 epoch 调度，以 `--stop-after-epoch 2` 停止；该数值是调度长度，不代表启动七 epoch 正式训练 |
| 本轮训练任务 | **仅最新候选 New：单槽 R＋动作条件跨图匹配＋仅动作损失** |
| 复用基线 | **L2-ref：已有 `k12E_l2` 的 `epoch_0002_ema.ckpt` 及同条件已有评测**；不重新训练基线 |
| 通过标准 | **用户已确认**：New 的 clean ≥303/500，5 cm independent relocation ≥191/500（较 L2-ref 多 15 次成功） |
| 执行状态 | 跨图模块与筛选入口已实现；全量资产、共享初始化／采样、目标机四卡工程检查仍须通过后启动。本文不作为通过回执 |

训练任务数已确定为一个。开始筛选前，仍需完成已有基线的复用一致性核验、配置锁预检及目标机工程检查。本文不修改旧实验的配置、源码、数据池或评测结果。

## 2. insight：本轮要解决什么问题

原始示范的空间变化较小，L2 可能已经能够拟合大部分训练动作，额外 R 分支因此容易被忽略。加入挪位轨迹，目的是增加 prompt 与当前场景之间的空间差异，让“当前操作位置”的信息更有价值。**这仍是假设：增广不能保证模型必须使用 R，L2-aug 自身也可能获得全部收益。**

历史记录已经显示 L2 能从挪位增广中显著获益。本轮直接复用用户指定的 Screen E 两 epoch L2；旧 6 卡 L2、旧 8 卡四槽模型和完整增广池的七 epoch L2 仅作背景，不替代该筛选基线。

当前对应模块主要根据 DINO 特征和 footprint 定位；示范语义、事件类型与短历史更多在候选位置生成之后参与选择。本轮把示范动作／事件上下文提前送入跨图交互，使匹配时能够区分“找抓取对象”和“找放置区域”。它能否改善定位与动作执行，需要分别检验。

已有[固定轨迹诊断](../../artifacts/corr_adapter_diagnostic/report.md)发现：适配器在部分酒瓶放柜顶失败样本中使对应明显变差，奶酪放碗里则有改善、有退化。该诊断没有证明辅助损失是主因，也没有证明补上 cross-attention 就能改善成功率。

## 3. 方法定义与形式化表达

### 3.1 首轮保留的结构

- 保留完整 L2 路径、原两帧观测接口和扩散动作网络；原有可训练参数继续训练。**本轮不采用冻结已训练 L2 的残差方案。**
- 保留短历史 R 读取器：最近 1 秒、4 个真实观测时刻；20 Hz 控制时间采样，历史编码与 reset/mask 规则沿用现有实现。
- 每视角 1 个 R 槽，向动作头提供两个 768 维向量。L2 条件为 `22×768`，加 R 后为 `24×768=18432` 维。
- 保留 `grasp / release / transit_start / transit_end` 结构候选；腕部仍用抓放子集。事件规则、`footprint_rule=v11_1c`、目的地 `run_start` 帧源保持不变。
- 新候选保留冻结 DINOv3、224 对应输入、14×14 patch 网格、固定 footprint、`corr_tau=0.05`、`corr_alpha=8` 和现有空间读出内容，包括末端相对偏移。
- 不增加 Z／Perceiver、random 候选、静态候选门、观测 dropout、细匹配或新的分辨率设置。原短历史读取器本身的候选间 cross-attention 保留；本轮新增的是**图像之间**的 cross-attention。

### 3.2 示范动作／事件条件

首版复用 L2 已有的示范 chunk token `h_c`。当前 `mem_split=pooled` 实现将示范视觉／本体模态与 `action_proj` 的动作特征共同池化，因此该 token 已包含示范动作信息，见 [L2 实现](../../implementation/ksp10/policy.py)。不再另加一条原始动作编码器。

\[
z_c=\operatorname{MLP}_{\rm ctx}\!\left(
\operatorname{concat}\bigl[\operatorname{sg}(h_c),E_{\rm event}(c),E_{\rm view}(c)\bigr]
\right).
\]

这个式子把候选的三类上下文拼接后投影为条件向量。`c` 是候选编号；`h_c` 对应候选的**语义 chunk**；`sg` 表示停止这条支路对 L2 token 的梯度；`E_event`、`E_view` 分别表示事件与视角的可学习嵌入；`z_c` 为 768 维。L2 自身仍从原动作路径获得梯度。

目的地候选的定位图像可能来自更早的 `run_start`，其语义 chunk 仍按候选身份取值。**不能把定位图像所在 chunk 误当成动作语义 chunk。** 当前待预测动作、当前轨迹未来状态、物体真值位置、`next_rest` 标签均不进入此条件。

### 3.3 成对跨图交互

对每个视角、每个候选分别处理当前图像与示范关键帧。首版使用一个共享参数的双向 cross-attention＋FFN 块，宽度 768、8 heads；不把不同候选的 patch 混成一个未区分的 key 集合。

\[
\widetilde X_{b,c}=X_b+T_\theta(X_b,Y_c,z_c),\qquad
\widetilde Y_{b,c}=Y_c+T_\theta(Y_c,X_b,z_c).
\]

这里 `b` 是当前观测的 batch 编号，`c` 是示范候选；`X_b`、`Y_c` 是冻结 DINO 输出的 `196×768` patch 特征；`T_theta` 表示可训练跨图块输出的残差，`theta` 是其参数。条件 `z_c` 注入 attention 的 query/key 输入，跨图聚合使用另一幅图的特征作为 value。两方向读取同一组原始 `X_b/Y_c`，共享参数；一方向的更新结果不作为另一方向在本块内的输入。

attention 输出投影与 FFN 最后一层采用零初始化，使初始匹配保持 DINO 对应关系；不新增一个同时为零的乘法输出门。**现有 CorrAdapter 也曾使用零初始化，因此这只控制起点，不能保证训练后不退化。**

随后沿用原有特征归一化、dual-softmax、footprint 汇总以及均值／峰值／熵／匹配质量／热图读出，再进入 `MLP_r`、短历史候选读取器和动作网络。训练梯度保留在软分布与 R 的 value 路径；hard argmax 只作为现有辅助描述，不能承担唯一的训练通路。

关键帧的原始 DINO 特征与示范条件可以缓存；经过双向交互的 `Y_tilde` 依赖当前画面，不能作为跨时刻不变的 prompt 缓存。成对交互增加显存与计算，需工程检查，但不能为容纳模型而只修改某一组的 batch 或更新次数。

### 3.4 损失与梯度边界

\[
\mathcal L=\mathcal L_{\rm diff}.
\]

`L_diff` 是原 BPP 的动作扩散噪声预测均方误差，保留原噪声采样、输入扰动和归一化规则。新候选不加入对应、区域、阶段分类、注意力熵或槽多样性辅助损失，不使用 `L_corr`。

实现时需分别控制“是否使用可训练匹配模块”和“是否计算辅助损失”。新的跨图模块仍由动作损失训练，不能通过关闭整个可训练匹配模块来实现无辅助损失。

动作损失可以经过动作网络、R、空间 MLP、软对应分布，更新对应模块。现有历史特征／语义特征的 detach 边界保留，R value 的梯度保留；DINO 保持冻结。新增空间模块不能绕过空间读出，另向动作头传任意外观 latent。

仿真位置标签可用于数据质量核验和离线定位评测，不能进入模型输入或优化目标。末端偏移继续由当前本体观测和固定相机投影生成；若实现复用缓存字段，须证明与该投影逐样本一致。

## 4. 数据集与共同采样协议

### 4.1 锁定 Screen E 的 aug w3 子集

本轮基线为 **`k12E_l2`（L2 / Screen E）**，训练与评测预算均对齐两 epoch。原始评测文件已核实 clean 为 303/500（60.6%），5 cm independent 为 176/500（35.2%），两项实际 task/init/prompt 配对哈希一致。核对记录见 [Screen E 回执](../../log/2026-11-15/action_cross/reference_audit.json)。

| 部分 | 原运行实际记录 | 使用要求 |
|---|---|---|
| 原始训练池 | 311 task／6220 episode | 沿用原训练 selection；不得加入 held-out 轨迹 |
| `canonical_aug100_35` | 100-task 来源的 3／5 cm 子集，共 5233 episode | 严格使用 Screen E 的清单，不能自行换一种过滤方式重建 |
| `canonical_256_aug100_35` | 上述增广轨迹对应的 256 图像资产 | 与 raw 轨迹按 episode、时间和内容核对 |
| 合计 | 11453 episode | 这里只是清单规模，不等于每 epoch 的采样量 |

原运行记录的数据路径为：

```text
/mnt/data/gch/data_guanchenhao/ts_bpp/data/canonical_aug100_35
/mnt/data/gch/data_guanchenhao/ts_bpp/data/canonical_256_aug100_35
```

沿用 Screen E 子集中的距离、模式、生成／筛选规则和实际 episode 清单，不追加新过滤或新生成任务。完整 `canonical_aug100`（11375 条）、`canonical_aug127_f`（7998 条）及 `canonical_aug100_v2`（另一运行记录为 17143 条）均属于其他版本。即使都使用 w3，也不能与本轮基线混用。

**w3 表示增广覆盖任务的采样权重为其他任务的 3 倍；数据池、混合比例、epoch 预算和 normalizer 来源也必须同时对齐。** 当前采用的是 Screen E 的 w3 子集协议；完整 w3 主方法的七 epoch 成绩 85.4%／53.4% 不作为本轮两 epoch 的参照。

新候选使用与 L2-ref 相同的冻结 manifest、episode 清单和内容指纹。空间增广必须来自动作／本体轨迹同步处理并通过物理重放检查的数据；不把仅平移图片、保持原动作标签的操作当作挪位增广。

当前已核验的是历史运行元数据与配置；启动前仍须把当前资产与原运行保存的 manifest／内容指纹对照。不能仅凭目录名或轨迹数量相同就判定内容相同。缺失或不一致时停止准备，不替换为其他池。

### 4.2 Screen E 的固定混合参数

以下参数已经从 `k12E_l2` 实际记录核对，新候选继承：

| 参数 | 原 w3 值／本轮继承值 | 含义 |
|---|---:|---|
| `aug_query_frac` | 0.5 | 对同时有原始与增广数据的任务，query 在两池中各以 0.5 概率选取 |
| `aug_prompt_frac` | 0.5 | 同类任务的 prompt 也在两池中各以 0.5 概率选取 |
| `aug_task_weight` | 3 | 增广覆盖任务相对于其他任务的采样权重，与 L2-ref 相同 |
| `aug_epoch_rows` | `natural` | 按原始 query 行预算定义 epoch，防止增广文件数量自动扩大训练步数 |
| normalizer 统计来源 | `natural` | 只使用原始轨迹统计；不对混合增广池重新拟合 |
| 原 prompt 节奏增强 | `p_aug=0.5` | 沿用基线；与空间增广分开记录 |

0.5 是覆盖任务内的条件比例，不代表全数据中一半样本必定增广。记录真实的增广任务比例、prompt/query 增广比例、两侧组合频率，以及实际布局差异；不能仅凭配置值认定空间变化已经足够。

保持参考运行的同任务跨 episode 配对与排除规则：允许增广子轨迹与自己的原始父示范配对，只排除相同 episode UID，不新增“同父轨迹排除”规则。增广时间索引沿用参考运行的 `k11_relocation_aug_time_v1` 记录，与原始 causal sidecar 合并核验；不能把所有增广文件统一假定为同一种时间配对。

空间增广轨迹、图像、动作、本体、世界视图、历史时间索引和必要元数据必须一致；不得使用 held-out task/init/prompt 来生成、过滤或选择增广训练集。

**normalizer 复用核验后的 `k12E_l2/normalizer.pkl`。** 若需要重新生成，严格按原始自然轨迹和原统计实现生成，并与该参考资产逐 tensor 核对；不使用增广轨迹重新拟合，也不独立改变归一化口径。参考运行实际记录为 `preparation.aug.normalizer_episodes=natural`。

## 5. 首轮对照与四卡训练配置

### 5.1 只训练一个新候选，复用已有基线

| 对象 | 本轮操作 | 方法与预算 |
|---|---|---|
| L2-ref：`k12E_l2` | 复用 checkpoint 和已有评测；**不训练** | 纯 L2，Screen E 数据，4 卡，第 2 epoch EMA |
| New：动作条件跨图匹配＋单槽短历史 R | **唯一新增筛选训练** | 与 L2-ref 对齐数据及训练预算，仅动作损失 |

参考 checkpoint：

```text
/mnt/data/gch/data_guanchenhao/ts_bpp/runs/k12E_l2/checkpoints/epoch_0002_ema.ckpt
```

远端完成记录为 `stopped_after_epoch`、`completed_epochs=2`、`world_size=4`、`gradient_steps=13062`；完整配置仍为 7 epoch，停止参数为 `stop_after_epoch=2`。新候选应按同一 epoch 预算和调度筛选，不能用压缩到两 epoch 的调度替代。

已有评测目录为 `/mnt/data/gch/data_guanchenhao/ts_bpp/audit/k12E/k12E_l2/clean` 与同级 `reloc_0.05`。两份 run 记录指向相同 checkpoint SHA-256：`bf8c97b797eb38113cd0fef63f99af210f2ddb58153796022037418e3f521ed4`；启动前仍须核验磁盘文件与该记录一致。

不安排原 A 组重训、自注意力适配器组、辅助损失消融组或无增广组。已有基线的结果文件完整且条件一致时直接复用；如缺失或不一致，先记录问题并明确处理范围，不能自动扩大为基线重训。

这次比较只回答**最新方案整体是否值得继续**。不单独归因于 cross-attention、语义条件、去除辅助损失或槽数；相关消融延后，不默认排队。

### 5.2 新候选对齐已有基线的设置

| 项目 | 首版建议／继承值 |
|---|---|
| GPU | 4 张同类型 A100；卡号与节点执行前确定 |
| 每卡 batch／梯度累积 | 100／1；全局 batch=400 |
| 初始化 | 同一锁定 Stage 0；不从旧四槽权重或工程冒烟权重续训 |
| 随机 seed | 0；新增模块随机流与共享初始化／数据采样流隔离 |
| 优化器 | 沿用基线；betas=(0.95,0.999)，weight_decay=1e-6 |
| 配置学习率 | `5e-5` |
| 主参数组实际峰值学习率 | 现有训练器乘 GPU 数后为 `2e-4`；不能把配置值误报为实际峰值，也不能再乘第二遍 |
| 其他参数组学习率 | 沿用原参数组倍率；按共享参数名核对并记录实际值 |
| 完整 epoch／调度 | 继承参考：7／cosine／5% warmup |
| 筛选停止 | `--stop-after-epoch 2`；禁止 `--epochs 2` 或 `--smoke-steps` 替代效果筛选 |
| 精度／裁剪 | 原 bf16；全模型梯度范数阈值 0.3 |
| EMA | 沿用参考的 decay、power、warmup 等配置；每个优化器更新后更新一次 |
| backbone／视图／输入口径 | L2 共享部分对齐参考；新候选使用冻结 DINOv3、224 对应输入和原世界视图／原始当前视图 |
| 观测 dropout／冻结 L2 | 不启用／不采用 |

“统一”是新候选对齐 L2-ref 的 GPU 数量、全局 batch、实际学习率、数据采样预算和更新次数；不声称四卡与历史六／八卡的优化轨迹等价。采样计划、完整 scheduler 总步数／warmup 步数及两 epoch 的实际更新数必须与参考核对。

若新候选显存不足，先采用不改变数学结果的执行优化并验证数值；如必须改变 batch／累积，需明确其与已有参考的可比性后重新登记，不能只压缩候选预算，也不能因此自动重训参考。

新增条件列零权重初始化；共享参数逐项复制／核验。对齐的是参考训练**起点**的共享初始化，不把已有第 2 epoch L2 权重直接作为候选起点。初始输出与同初始化纯 L2 对齐，再检查动作梯度能进入新增条件层、R 读取器和跨图模块。初始等价不保证训练后 clean 不下降。

## 6. 评测、判据与必要记录

### 6.1 筛选评测建议

新候选固定评估第 2 epoch EMA，不按 held-out 成绩选 checkpoint；L2-ref 复用其同 epoch 的既有评测。只新增候选的评测工作。

| 条件 | 样本 | 设置 |
|---|---:|---|
| clean | 10 held-out task × 50 init = 500 | identity prompt，无 reset 挪位／执行中扰动 |
| 5 cm independent relocation | 相同 500 个 task/init/prompt 配对 | 固定 0.05 m，沿用原对象集合与碰撞处理 |

新候选对齐已有参考的 seed=2、prompt slots=10、`n_envs=25`、by-prompt batching、`r1_post_action`、550 控制步、`exec_action_horizon=12`、模拟器与渲染口径。`n_envs=25` 是配置上限；实际每个 prompt 的 batch 排列和有效环境数也须一致。

沿用原评测的输入定义：prompt 来源为 canonical_256；当前原始观测按原环境配置以 128 渲染，再进入 224 模型输入；世界视图与 mask 沿用原 256 流程。不得只为新方法悄悄提高渲染分辨率。实际 task/init/prompt UID、初始状态、relocation 应用结果与配对哈希全部核对，不能只比较 seed。

### 6.2 已确认的通过标准

用户于 2026-11-15 确认以 L2-ref 既有评测为参照，同时要求：

1. New 在 clean 的成功数不少于 L2-ref。
2. New 在 5 cm 条件的成功数至少比 L2-ref 多 15 次；500 次评测中，15 次等于 3 个百分点。

**门槛已由用户明确批准：clean ≥303/500，5 cm ≥191/500。** 不沿用旧 B 的 48.6%、旧 L2 的 81.6%，或其他数据池／卡数下的阈值。没有明确通过标准时，不启动筛选。

判据是点估计筛选，不代表统计显著。需同时报告按 task 分层的配对置信区间、逐任务结果、L2-ref 成功/New 失败与反向改善的样本。没有消融组时，不声称单个新增机制有独立增益。

两项评测完整结束后才做通过判断。未通过则停止该候选的正式训练流程；通过后也仅表示满足进入后续阶段的条件，正式预算和启动安排另行明确。

### 6.3 日志与诊断

- 新候选记录动作 `L_diff`，确认不存在非零辅助损失。记录所有参数组的实际 LR、optimizer step、EMA step、梯度裁剪前范数及裁剪频率。
- 新候选记录空间模块梯度、R 槽／null 权重、对应均值与峰值、分布熵、匹配质量、候选 ID、语义 chunk 和定位帧 ID。
- 原始训练与增广训练的 loss 分别汇总，并记录真实采样比例。loss 有限、梯度正常、注意力切换均不能替代成功率。
- 定位诊断严格对齐观测时刻：策略调用 t 对应模拟器动作后记录 t−1；结束后的批处理尾部不能纳入有效轨迹。
- 首轮仅做规定的 clean／5 cm 主评测及其日志分析。R 置零等额外诊断按结果另行决定，不作为默认新增任务或主要通过门槛。

## 7. 伪代码与拟涉及文件

下面的伪代码概述已实现流程；实际入口见本节末尾。

```python
# 仅训练 New；数据、normalizer、基础初始化和调度对齐已有 L2-ref。
base = l2(current_obs, prompt)
events = compile_original_structural_candidates(prompt)
demo_context = make_context(
    stop_gradient(base.prompt_chunk_tokens[events.semantic_chunk]),
    events.kind, events.view,
)
key = frozen_dino(original_key_images(events))
query = frozen_dino(current_images)
query, key = pairwise_cross_block(query, key, demo_context)
correspondence = original_soft_matching(query, key, events.footprint)
candidate_r = spatial_mlp(correspondence, current_ee_projection)
r = short_history_reader(candidate_r, history, slots_per_view=1)
condition = concat(base.condition, r)
loss = original_action_diffusion_loss(condition, demonstrated_current_action)
# 不将 demonstrated_current_action 输入匹配模块；不计算辅助位置损失。
```

实现涉及以下模块：

```text
implementation/ksp11/
├── matcher.py / 新的跨图模块文件     # 成对交互与语义条件，保留旧模式
├── policy.py                        # 取语义 chunk、编译 key、逐观测交互
├── config.py / configs/             # 显式新模式、单槽、loss 与四卡协议
└── data.py / history_r_reader.py     # 仅在接入确有需要时调整；避免改采样语义
tools/experiments/
└── 配置锁与输入等价预检             # 新轮独立登记，不弱化原检查
docs/design/
└── action_conditioned_cross_attention_aug_screen_20261115.md
```

## 8. 启动前的完成条件

本文沿用 Screen E 的 aug w3 子集与四卡筛选协议，仅新增最新候选。旧配置锁保留历史意义；本轮复用锚点为 `k12E_l2` 的第 2 epoch，不混入旧 `k112_screen_B_rep1` 或七 epoch L2 的成绩。

启动前必须完成：核验参考 checkpoint、既有评测配置与配对；核验 Screen E 增广 manifest、父轨迹、图像／动作及 normalizer；实现并验证候选初始等价、梯度路径与事件／帧映射；在独立配置锁中登记只读参考与唯一新候选的精确配置差异及源码哈希；使用 `tools/experiments/check_experiment_lock.py` 核对源码、输入、GPU 数量与环境，保存回执。不以预检为由默认增加任何训练组。

旧锁中的字段与检查项不得通过删减来放行。没有用于优化的位置标签，仍须明确记录“仅诊断资产”或“训练未使用”；实际被读取的元数据仍需内容指纹。未知差异、未登记候选、资产未核验，均不进入效果筛选。

## 9. 代码交付与手动启动边界

- 新模式 `corr=action_cross`：共享参数双向跨图块，语义 chunk 与定位 `run_start` 分开取值；只缓存原始 DINO key 与示范条件；保留软对应与 R value 梯度，禁止非零 `corr_weight`。
- `ksp12_chain_action_cross.yaml` 固定单槽 R、4 帧历史、224 对应输入、无 Z／random／静态候选门／观测 dropout。末端位置由当前 raw proprio 与固定相机投影生成，训练不读取仿真位置标签。
- `tools/experiments/action_cross_screen.py prepare` 克隆完整 Screen E 配置与原 manifest／时间索引清单，登记唯一候选的配置差异和源码哈希；normalizer 在实际 dataset `get_normalizer()` 路径校验 SHA-256 后复用。
- `launch` 依次执行配置锁与资产检查、历史内容证据检查、历史冻结源码与候选的采样／初始化等价检查、目标机四卡 batch=100 的三步工程检查，然后从 Stage 0 重新初始化筛选。工程检查不保存续训权重，筛选保持完整七 epoch 调度并在 epoch 2 停止。
- `evaluate_action_cross_screen.py` 固定使用 epoch 2 EMA，分别完成两个 500 样本评测，核对实际配对、prompt 帧和 relocation 应用结果；输出逐任务结果、双向成功变化样本、按 task 分层的配对置信区间和门槛判断。任何命令都不自动续训七 epoch。

**当前资产缺口：** 取回的 Screen E 增广 manifest 中，`arrays` 未覆盖新增增广 episode，`canonical.sha256` 为空；时间 bundle 只保留大小与 mtime。这些记录不足以证明当前 raw／256 图像内容与历史运行一致。`historical_data_content_evidence` 暂为空，资产预检会明确阻止启动。补齐原始历史内容证据后登记其 SHA-256；不能用今天生成的指纹冒充历史证据，也不能以手动启动绕过此检查。

目标开发机执行说明与交付结果见 [运行说明](../collaboration/experiments/ACTION_CROSS_SCREEN_20261115.md)。旧 0414 仅作为文件传输通道，不作为本轮计算节点。

## 依据

- [原 L2＋短历史 R 设计](v10_short_history_r_only_20261108.md)、[单槽变更](l2_history_r_single_slot_20261111.md)。
- [本轮 Screen E 基线核对回执](../../log/2026-11-15/action_cross/reference_audit.json)。
- [完整 aug w3 准备脚本](../collaboration/experiments/launchers/prep7.sh)、[完整池运行核对回执](../../artifacts/aug_w3_protocol_audit/reference.json)、[历史增广结果](../collaboration/results/K11_RESULTS_TABLE.md)用于区分其他数据版本，不替代 Screen E 对照。
- [后续扩展与过滤记录](../collaboration/results/K11_aug_next_round_prep.md)仅用于区分数据版本，其过滤池不用于本轮。
- [训练配置与辅助损失审计](../../artifacts/training_comparison/report.md)、[适配器固定轨迹诊断](../../artifacts/corr_adapter_diagnostic/report.md)。
- [LoFTR](https://arxiv.org/abs/2104.00680) 提供跨图上下文与粗细匹配的参考；[Transporter Networks](https://arxiv.org/abs/2010.14406) 提供由动作监督学习空间操作关系的参考。本方案仍是待验证的 RGB／扩散策略设计，不宣称这些文献已经验证本轮组合。

## 2026-11-15 用户批准的本轮例外

缺失历史内容指纹不再阻止本轮启动。启动前完整读取并生成当前全部 raw／256 文件的 SHA-256，保存 current_data_fingerprints.json；重试时重新核对，内容变化仍会失败。asset_preflight.json 和 screening_result.json 记录历史内容一致性未获证明的比较限制。其余源码、权重、normalizer、采样、初始化、四卡与评测校验保持生效。本段取代上文关于历史指纹缺失阻止启动的说明。
