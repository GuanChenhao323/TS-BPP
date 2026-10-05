# TS-BPP 近邻代码与可证伪性审计

日期：2026-09-30。目的：为 CVPR 研究定位选择公平基线，并明确实现前的证据门槛。

研究主线限定为 **LIBERO / LIBERO-Gen**。新增核心假设是：结构化证据与效果核验能使模型在更少训练任务下，仍根据单条新示范完成未见的、由已见操作组成的任务。降低任务多样性依赖是待证明的结果，不能由结构设计直接推出；不声称获得未见动作 primitive 的单示范学习能力。

**结论：**“子目标检索、进度核验、恢复、共享执行与核验表示”分别已有直接近邻。较有价值、但尚未验证的区别是：从单条新示范无梯度生成有序、受选择约束的证据结构；让同一个交互表示同时支持跨实现控制和提示条件的效果核验；再用核验与定位共同影响在线检索。需要证明三个环节都有行为作用，而非仅共同存在。

本次通过 GitHub 只读工具读取版本元数据、完整文件内容后定位相关函数，并阅读原论文相关方法/实验段落。未安装、未下载权重/数据、未训练、未运行外部源码、未连接远程 GPU、未读取凭据。没有声称阅读所有仓库文件。下列“接口”表示已核对定义，不表示在当前环境运行通过。

## 1. 四个直接近邻与可复用状态

### 1.1 CoRL 2025：子目标转换

[Enabling Long(er) Horizon Imitation for Manipulation Tasks by Modeling Subgoal Transitions](https://proceedings.mlr.press/v305/jain25b.html)，CoRL 2025。官方代码固定为 [938f2e72e0aa86979b68cb287db7317cd29e2ac4](https://github.com/shivam89jain/SGPT-long-horizon-imitation/tree/938f2e72e0aa86979b68cb287db7317cd29e2ac4)，提交日期 2025-10-11。

- 已核查 `FrankaKitchen/Training/Transformer.py` 的位置编码、encoder/decoder、`TransformerPolicy_Custom`、数据和训练/推理入口；另核查 PyBullet 同名文件的对应结构。接口为 `forward(subgoals, current_state, attention_mask, timestamp, inference=False)`。完整有序子目标先 self-attention，再由当前状态 cross-attention 检索；没有独立实际效果比较器。
- 已核查 `FrankaKitchen/Training/GPT.py` 的目标构造及 `BCEWithLogitsLoss_MSELoss`：transition 标签由当前索引是否接近子目标索引产生，联合 BCE 与动作 MSE。这与“物理效果已成立”的监督不同。
- **移植注意：**两个 `Transformer.py` 都将绝对 `timestamp` 编入当前状态；Kitchen L195、PyBullet L335 可定位。文件导入会调用 `load_vip()`，训练脚本也包含环境及硬编码路径，不能直接当无副作用模块导入。其原生状态/动作空间不等于 BPP。
- 公平对照应是保留 BPP 感知、输入历史、动作扩散、训练数据与训练预算的 **BPP + 有序子目标 attention**，并单列普通 transition head。名称注明“SGPT/ST-GPT 机制适配”，不能称官方算法原样复现。若测试绝对时间特征，必须单列，不能只给某一方法。

代码位置：[Kitchen Transformer](https://github.com/shivam89jain/SGPT-long-horizon-imitation/blob/938f2e72e0aa86979b68cb287db7317cd29e2ac4/FrankaKitchen/Training/Transformer.py)、[Kitchen GPT](https://github.com/shivam89jain/SGPT-long-horizon-imitation/blob/938f2e72e0aa86979b68cb287db7317cd29e2ac4/FrankaKitchen/Training/GPT.py)、[PyBullet Transformer](https://github.com/shivam89jain/SGPT-long-horizon-imitation/blob/938f2e72e0aa86979b68cb287db7317cd29e2ac4/Franka_Pybullet/Training/Transformer.py)。

### 1.2 RARM：参考视频比较与置信门控

[RARM: Confidence-Gated Progress Reward Modeling for RL in Manipulation](https://arxiv.org/html/2606.22027v1)，核查版本 v1，2026-06-20。§3.1–3.3、§4.3 和限制段落已核查。

- DINOv3/时序编码后的 rollout/reference clips 通过 cross-attention 比较；参考片段按示范归一化时间定义进度，门控后形成奖励。
- 奖励比较器不需要逐任务微调；论文的控制结果来自后续 DrQ-v2 或 DSRL 策略训练，不能当作单 prompt 无梯度控制成绩。
- 截至本次读取，[作者项目页](https://rarm-robotics.github.io/)仍显示 **Code Coming soon**。未找到可核实的官方模型代码/API/代码 SHA；不得填写臆测类名或命令。项目页与 v1 的实机评估规模不同，不能混用数值。
- 可复用的是比较器机制：在相同 BPP 特征和同一标签集合上训练短片段匹配器，作为 **BPP + clip matching** 对照。它是明确标注的机制适配，不是 RARM 复现；其输出进度不应直接当作 TS-BPP 的完成真值。

### 1.3 ProcVLM：程序进度奖励

[ProcVLM: Learning Procedure-Grounded Progress Rewards for Robotic Manipulation](https://arxiv.org/html/2605.08774v2)，v1 2026-05-09，v2 2026-09-26。代码固定为 [377523a31f05bab9c0db5ac8b9edfa7b7f03968a](https://github.com/RUCKBReasoning/ProcVLM/tree/377523a31f05bab9c0db5ac8b9edfa7b7f03968a)，提交日期 2026-05-15；不能据此假定代码覆盖 v2 的所有新增实验。

- 已读 `README.md`、`evqa/docs/oneshot_adaptation.md`、`evqa/one-shot/lora_oneshot.sh`，核查 `evqa/inference.py` 主要函数、`evqa/tools/functions/progress.py` 全部函数，以及 `core/utils/common.py:image_phash_sim`。
- **one-shot 是训练协议：**文档要求粗子任务人工标注、注册 JSONL、LoRA 训练，再使用适配权重。脚本给出 LoRA rank 64、3 epochs。v2 §4.3 的 RoboTwin 奖励模型还使用每任务两条阶段标注示范。不能写成 BPP 式测试时单 prompt 无梯度。
- 已确认 API：`infer_progress_from_video(video_path=..., task=..., model_path=..., window_size=8, use_lora=False, ...)` 返回每采样帧记录；`run_batch_progress_inference(batch_items=..., model_path=..., ...)` 返回文本列表。视频包装会抽帧/写临时目录并可清理；未来仅在隔离输出目录使用。这里没有执行它们。
- **弱标签风险：**公开 `progress.py:r` 使用 `1.5 - image_phash_sim` 作为阶段内正增量；相同帧相似度为 1，仍有 0.5 增量。由源码可推知该标签构造会在有效阶段内累计进度，不能直接表示“尚未抓住”“已掉落”或恢复时的状态回退。这不否定模型效果，但说明其进度标签不是效果真值。
- 建议作为单列的外部进度评估器，或具有额外语言/标注/预训练资源的参考实验。主公平表内更有价值的是同输入、同标签的普通完成头与 prompt-conditioned matcher。其预训练语料包括 LIBERO，使用发布权重时需审计测试任务重叠。

代码位置：[one-shot 文档](https://github.com/RUCKBReasoning/ProcVLM/blob/377523a31f05bab9c0db5ac8b9edfa7b7f03968a/evqa/docs/oneshot_adaptation.md)、[推理](https://github.com/RUCKBReasoning/ProcVLM/blob/377523a31f05bab9c0db5ac8b9edfa7b7f03968a/evqa/inference.py)、[进度标签](https://github.com/RUCKBReasoning/ProcVLM/blob/377523a31f05bab9c0db5ac8b9edfa7b7f03968a/evqa/tools/functions/progress.py)、[phash](https://github.com/RUCKBReasoning/ProcVLM/blob/377523a31f05bab9c0db5ac8b9edfa7b7f03968a/core/utils/common.py)。

### 1.4 POT-VLA：共享对象状态用于执行与验证

[Closing the Loop in Humanoid VLA: Persistent 3D Object Tokens for Verifiable Loco-Manipulation](https://arxiv.org/html/2607.18016v2)，v1 2026-07-20，v2 2026-07-26。§3.1–3.3、§4.1/4.3 已核查。

- 输入为语言、RGB-D 和本体状态；VLM 或人工 typed-subtask 文件提供角色、成功谓词及恢复规则。对象记录同时条件化 action head 并接受几何核验。阈值/稳定窗口由任务与标定给定；没有 learned predicate loss。
- 当前未找到经作者论文/项目链接确认的官方源码，故没有可报告的实现文件、代码 SHA 或可调用 API；“未找到”不等于证明未开源。
- 与 TS-BPP 共享执行/核验表示的动机接近，区别在于后者要从新示范学习要求和效果匹配。其 RGB-D/显式角色/谓词资源不同，不应直接移入主公平表。仿真真值谓词可作为单列 oracle 诊断，不能替代弱监督主线。

## 2. 可核实的 UVD / Drop-DTW 接口

### UVD

[官方仓库](https://github.com/zcczhang/UVD/tree/e7d657a35912273604edeb1f1d7016bdfc206596)，固定 SHA `e7d657a35912273604edeb1f1d7016bdfc206596`，2024-08-14。已核查 `uvd/__init__.py` 全部、`uvd/decomp/decomp.py` 的 `DecompMeta` 与 `embedding_decomp` 完整函数、`kernel_reg.py` 定义/接口；其他 decomposition 分支没有逐一审计。

```python
# 已核对签名，未在当前环境执行
uvd.get_uvd_subgoals(frames, preprocessor_name="vip", device="cuda",
                    return_indices=True)

from uvd.decomp.decomp import embedding_decomp
_, meta = embedding_decomp(embeddings, min_interval=18,
                          fill_embeddings=False)
indices = meta.milestone_indices
```

`embeddings` 是 `[T,D]` NumPy/Torch 数组；后一个接口可使用固定 BPP 特征，避免把换感知骨干的收益算给分段。算法反向寻找平滑距离曲线的极值，不保证物理交互完成；归一化分母是首末 embedding 距离，常量/重复状态需先做数值检查。原文件仍导入 torch/wandb/matplotlib/scipy 等，不能声称纯 NumPy 零依赖。`min_interval` 是样本数，必须按实际采样频率换算。固定预算的等间隔采样应作为关键帧选择的廉价控制。

### Drop-DTW

[官方仓库](https://github.com/SamsungLabs/Drop-DTW/tree/32ce9c82c6a0d717a94f4139b1902ad146923444)，固定 SHA `32ce9c82c6a0d717a94f4139b1902ad146923444`，2025-09-08。已核查 `dp/exact_dp.py:drop_dtw` 完整函数、`double_drop_dtw` 签名，`dp/soft_dp.py:batch_dropDTW` 主要递推/返回，以及 `dp/dp_utils.py:compute_all_costs` 完整函数。未运行外部实现。

```python
from dp.exact_dp import drop_dtw
labels = drop_dtw(cost_kn, drop_cost_n, exclusive=True,
                  contiguous=True, return_labels=True)
# cost_kn: [K,N]; drop_cost_n: [N]
# labels: [N]；0 表示被丢弃，1..K 是匹配的模板步骤。
```

- 该接口只允许丢弃 N 侧元素；模板 K 侧不能丢弃。`double_drop_dtw(pairwise_zx_costs, x_drop_costs, z_drop_costs, contiguous=True)` 才允许两侧 drop。模板若含伪事件，单侧版本可能强迫错误匹配。
- `batch_dropDTW(zx_costs_list, drop_costs_list, softning="prob", ..., gamma_min=1)` 接受张量列表，返回 `(min_costs, D)`，**不是 hard alignment 标签**；函数会在部分分支替换输入列表元素，需要独立副本。
- `compute_all_costs` 需要 `step_ids/step_features/frame_features`，且按 `step_ids` 去重。这些原视频任务字段不是 BPP 现成标签；优先显式构造带 provenance 的 before/change/after 代价矩阵。
- 单调匹配仅在要求顺序兼容的独立成功 realization 内成立；不能用完整 query 未来帧在线定位，也不能把回退/重试强压成单调完成序列。对齐的 drop 是“不匹配/无证据”，不是 effect-negative。

在已查完整 Git tree 中，UVD 有根 LICENSE；SGPT、ProcVLM、该 Drop-DTW 快照未见名称含 license 的文件。实际复制代码前仍需核实授权，当前报告仅记录接口和分析。

## 3. 最强且公平的控制组

所有机制对照固定：训练/测试任务划分、prompt/query UID 排除规则、原 BPP 感知与动作 decoder、历史时长、纠正数据、监督来源、校准集、token/参数/FLOP 预算、动作执行 horizon、干预事件与重试总预算。原 BPP 原生复现与资源匹配 BPP 分别标注。

| 对照 | 改动 | 要排除的解释 |
|---|---|---|
| BPP 原生 + 资源匹配 BPP | 后者补齐历史、参数预算和同一纠正数据 | 收益仅来自历史/容量/数据 |
| BPP + 有序子目标 attention | UVD/固定分段产生状态 token，沿用动作头；无效果核验 | 收益仅来自分段和顺序 |
| BPP + 普通 transition/completion head | 与完整方法相同标签及历史，比较通用头和 prompt-conditioned 头；控制是否反馈检索 | 收益仅来自额外监督或普通进度预测 |
| BPP + clip matching | 同特征短历史/参考片段比较，带校准拒识；标注 RARM 机制适配 | 高级 g 表示是否优于时序视觉匹配 |
| TS-BPP 消融 | 固定完整结构，分别移除选择、effect 反馈、locator/回退；逐项单独记录 | 模块存在但不产生关键效果 |

ProcVLM 原权重、POT 几何谓词、在线 RL、oracle stage 不与上述同资源方法混排为同设定。不要为凑“复现”而下载大模型和重造四套训练环境；优先在 BPP 上做明确命名的机制对照，原算法复现另列。

## 4. 弱标签能否成立：先过标签审计

规范 M13 的“双向一致性 + 多 realization 支持”能降低随机错配，但不能消除视觉上持续一致的语义错误。成功数据中稳定出现的习惯也可能被保留，无法证明绝对必要性。

建议先在 LIBERO-Gen 两个 suite 各做约 100 个候选事件窗口的分层审计（提案数，不是已完成样本），覆盖短接触、遮挡、重复状态、多实现路径及可用的失败/重试。先固定独立验证集，记录：

- `prompt_uid/query_uid/raw_indices/requirement_compatibility/label_source/confidence/visible/positive_negative_unknown`；unknown 必须保留。
- 按事件类型报告标签精度、覆盖率、boundary 时间误差、角色错误率、同阶段不同语义误配率；不能只报告全局一致率。
- 固定要求的不同成功路径应判正；固定实际证据时，不兼容对象/目标要求应判负。跨 task 不自动为负；“尚未完成”也不等于“失败动作”。
- 失败状态的可信监督不足时，应报告缺口；不从 episode 尾部 done/reward、夹爪闭合、相似动作、正常化时间或模型自身高分伪造标签。
- weak、privileged offline、oracle inference 的 provenance 与结果分开。若所需交互大部分被 mask，不能进入正式主实验后再用更多 epochs 掩盖监督缺失。

## 5. 阶段 bias 的旁路与长度混杂

规范 M10 给 g-token 加 `lambda * log(beta_i + eps)`，对 s/sink 给 0。由公式可直接推出：

1. `beta_i=1/J` 时 g-token 仍被统一减去 `lambda*log(J)`，所以 **uniform beta 不等于 lambda=0**。
2. 若所有基础 logits 相等、每个 g 有 Kg 个 token、lambda=1，则总 g 未归一化质量约为 Kg；s 的数量为 J+1，另有 sinks。因此随 J 增大，g 相对中性 token 的质量下降。长度造成的路由变化可能被误解为阶段选择收益。
3. s/sink 不受阶段 bias 约束，actor 可从它们恢复任务信息；也可能主要依靠当前观测完成训练任务。`stop_gradient(beta)` 只限制梯度，不保证推理时使用 beta 或 g。

本次只用 Python 标准库检查了第 2 点的等-logit例子：Kg=8、无 sink，J=2/4/8 时 uniform-beta 的总 g 注意力分别为 0.7273/0.6154/0.4706，而 lambda=0 为 0.8421/0.8649/0.8767。这是代数核验，不是模型实验。

必须安排的检查：

- 单层固定 Q/K/V，比较 lambda=0、uniform beta、预测 beta，确认实际 MHA 路径接收 bias；原始规范 U04 只核验其中部分情况。
- 固定输入与扩散噪声，打乱 beta 或替换成相邻阶段 beta，分别测 attention、lookup feature、动作预测变化；再在 rollout 测错误推进/恢复。attention 变化不能代替行为变化。
- 报告每层/每头 s/g/sink 注意力质量及其随 J 的变化；增加 g-value、s-value 的诊断性遮挡，分清 locator 与 actor 路径。仅推理遮挡有 OOD 局限，需配对应训练消融。
- 对未选择 payload 做替换时，先固定 gate/boundary 检查直接信息通路；再允许 selector 重算，测 gate 图案/边界是否仍泄漏被删信息。两种测试不能混成一个结论。

若该混杂真实影响效果，可讨论对 g/s 分组质量校准或中心化 bias；这属于方法变更候选，**本次未修改规范或实现**。

## 6. 下一步可执行的证伪实验

这些是待实现协议，不是已存在的脚本/已观察到的成绩。

| 实验 | 固定/干预 | 支持主张的必要观察；失败的含义 |
|---|---|---|
| E-A 标签先验审计 | 冻结特征、固定训练内校准，盲审窗口；保存代价矩阵与边界 | 高置信标签有足够语义精度和分类型覆盖；否则 W 监督主线尚未成立 |
| E-B 双向核验 | 固定 g 换实现/失败；固定 e 换对象/目标/必要顺序 | AUROC/AUPRC 之外报告 false-accept、拒识 coverage 和校准；若不读 prompt 也同样好，则 H2 未支持 |
| E-C 检索干预 | 同历史/噪声，预测、打乱、uniform、lambda=0 的 beta；s/g 分组日志 | 关键状态下动作/完成错误随有效 effect 证据改变；若 beta 无作用，则闭环贡献未建立 |
| E-D 扰动恢复 | 各方法相同初态、扰动时刻/强度、prompt、预算；配对 seeds | 同时报告无扰动成功、错误推进率、恢复成功率、恢复延迟、拒识率；只提高分类而不提高恢复不足以支持 H3 |
| E-E 示范实现替换 | 同 query/噪声，兼容 prompt 换路径，另设必要顺序不同的反例 | 保持任务成功与必要过程、减少无关实现敏感性；不能把所有动作分布差异都要求为零 |

统计单位以 task/episode 为主；同 rollout 大量重叠窗口不能冒充独立样本。报告逐任务结果和配对区间，预算应在看测试结果前固定。训练损失下降、oracle 变好、attention 看起来更集中，都不能单独支持完整研究结论。

## 7. 任务多样性主实验：限定 LIBERO / LIBERO-Gen

### 7.1 原文支持的范围与真实任务清单

BPP §4.1 Fig. 6(d,e) 分别比较固定示范预算的任务分配，以及固定每任务 5 条示范时增加任务数；作者观察到更多任务有利于未见任务适应。但这组消融明确只在 DrawAnything-Sim 上进行，不能宣称已在 LIBERO-Gen 复现。§5 将较高训练任务多样性需求列为限制；附录 A 的低多样性案例发现错误执行其他任务。LIBERO-Gen 附录 E 则明确测试已见操作的新空间组合／新顺序，并不测试未见 primitive。这些是本研究的动机和边界，不是 TS-BPP 有效的证据。[BPP v1 §4–5、附录 A/E](https://arxiv.org/html/2606.30457v1)

以本地 `audit/official_dataset_inventory_20260930.json` 的固定版本 HDF5 路径计数，并与 BPP 的 `config/task/liberogen_{spatial_combination,goal_chain,goal_chain_no_secondstep}.yaml` 交叉核对：

| 官方池 | 有 HDF5 的训练 task 文件数 | 固定未见任务数 | 版本证据 |
|---|---:|---:|---|
| Combination | inverse view **164** | selected view **10** | [HF 34503f3b](https://huggingface.co/datasets/austinpatel/libero_gen_spatial_combination_hdf5/tree/34503f3b51883acf175247b94dd55b2bdc2e1d96) |
| Chain | firststep **21** + secondstep **146** + chain inverse **144** = **311** | selected view **10** | [HF 5127777e](https://huggingface.co/datasets/austinpatel/libero_gen_goal_chain_hdf5/tree/5127777ed156e68c0301cf6b08a9fd24c6d14479) |
| Chain no-secondstep 消融 | 21 + 144 = **165** | 同上 **10** | 同一版本、排除 secondstep 的官方配置 |

这是远端文件清单中的 task 文件数，**不是已下载且逐条验证可用的训练任务数，也不是独立 primitive 数**。本轮未核对全部 HDF5 的有效 episode 数。`BPP/docs/liberogen.md` 明确仓库有未成功生成示范的额外 BDDL，不能按 BDDL 总数或 staging 副本计数；数字后缀、背景／初态变体也不能自动当作全新的语义要求。保留官方 task ID，同时额外记录去重后的 `(primitive, object, source, target, order)` 覆盖，不擅自合并原始数据。

正式使用的 M 是通过 episode 完整性及划分审计后的 manifest 任务数，上表只是当前候选上限。当前 3 个 audit task 只用于 schema、回放和标签可行性检查，不能作为正式少任务实验的训练集。LIBERO 原版可作能力／回归补充；未重新定义互斥组合划分时，其常规同任务测试不能替代 Gen 未见组合指标。

### 7.2 两条控制曲线与嵌套子集

同一模型族、初始化来源、prompt 输入、动作窗口、训练 recipe 下，BPP、资源匹配 BPP、TS-BPP 及关键消融共用任务与 episode manifest。所有子集共享固定的 Gen 10 个未见任务、prompt episode 和 rollout 初态；在选模型、校准、早停时不使用该测试集。官方 YAML 的 `topk.monitor_key=unseen_test_mean_score` 需要在正式协议中改为独立开发准则或预注册固定训练步数；若另留开发任务，先从训练池移出，再重新计算 M，不能把官方 164/311 直接沿用。

| 曲线 | 改变量与固定量 | 可解释结论与不能排除的因素 |
|---|---|---|
| A：固定每任务数据深度 | 嵌套任务数 N；每 task 固定 d 条**不同**训练 episodes，至少能提供独立 prompt/query；总数据 D=N×d；固定优化步数 U、batch、采样窗口长度 | 回答增加任务覆盖与总数据后泛化如何变化；不能单靠这条曲线宣称纯任务多样性效应，因为 D 同时增长 |
| B：固定总数据预算 | 同一组 N；固定总不同 episodes B，均衡分配 d(N)≈B/N，非整除配额相差至多 1；固定 U、batch、窗口长度 | 回答相同数据预算下多样性与每任务深度的取舍；TS-BPP 在低 N 仍更强才支持降低任务多样性需求，而非只受益于额外数据 |

N 的候选取实际 M 的约 1/4、1/2、全部。若全部文件最终有效且没有移出开发任务，对应 Combination **41/82/164**、Chain **78/156/311**；这是基于真实清单的候选梯度，**尚未做覆盖检验，不是已经确定可用的划分**。先求覆盖所有测试所需对象、角色、单步 primitive、source/target 的最小训练集合，再嵌套添加任务。若最小覆盖量超过某个候选 N，则上调／删除该点并报告原因，不能把未见 primitive 混入“少任务组合泛化”。不得凭空扩写为 1000 个 Gen 训练任务。

- **覆盖约束：**Combination 每个固定测试要求的 pick 与 place 都须在训练中分别出现，但其联合组合仍保持未见。Chain 每个单步操作及相应对象角色须已见，训练 firststep/secondstep/chained 的混合比例尽量保持；记录精确二步初态是否覆盖，不将“没有该初态”的困难伪装成纯数量变化。官方 `check_bddl_similarity_liberogen.py` 的 `parse_chain_steps`、`compute_first_step_effects` 和空间 pick/place 比较可作为离线划分核验依据；已读定义，尚未运行该环境脚本。
- **抽样约束：**每个采样 seed 先生成一个覆盖约束的任务排序，各个 N 是其前缀；方法间共享排序与 episode ID。避免只挑容易任务或先看测试成绩选子集。正式统计建议至少 3 组配对的任务抽样／训练 seed，报告实际重复数及逐任务置信区间。
- **数据可行性：**B 必须满足每个 N 有至少两条不同训练 episodes/task，且每个配额不超过审计后的可用数；验证与测试 prompt 另计。若当前数据不能同时满足，缩小共享可比区间或补采明确记录的训练示范，不能通过重复采样把重复 episode 计为新示范。长短任务的不同总帧数要同时报告。
- **计算约束：**相同 U×batch×窗口匹配训练样本访问量，不能用相同 epoch 代替。TS-BPP 增加模块后，同步数不等于同 FLOPs；分别报告参数、有效 token／action-frame、离线伪标签计算、训练 FLOPs 或 GPU 时。增加预算封顶的检查点对照来比较相同计算成本，不能声称同时严格匹配步数和实际算力。
- **区分数据深度：**从上述网格中增加少量固定 N、改变 d 的对照点，检查收益是否只来自更多同任务示范。它是两条主曲线的辅助切片，不另引入新的任务划分。Chain no-secondstep 是独立的分布变化消融，不能与完整 Chain 的 N 曲线混连。

### 7.3 什么结果才支持“降低依赖”

主指标是固定未见组合的成功率与任务正确执行率，补充 E-B/E-C 的 prompt 替换和检索干预，排除仅凭当前画面完成固定动作的捷径。预注册低 N 区间的成功率差、关于 log N 的曲线面积，以及达到预先固定且可达到的成功阈值所需的最小 N；阈值只在开发集定，不对未观测 N 外推。仅曲线斜率更小可能意味着所有 N 都失败，不能作为“依赖更低”的证据。

最有说服力的结果是：在曲线 B 的相同总数据预算及资源控制下，TS-BPP 的低 N 成功率更高、达到同一水平需要更少任务，并且结构／核验消融失去部分收益，prompt 反事实仍改变正确行为。若只在曲线 A、只在额外纠正数据条件、只在 oracle stage 或更大计算预算下改善，应缩窄主张。若覆盖审计后根本无法构造足够跨度的 N，则当前官方池不能支撑强任务多样性结论，应如实报告，而不是把 3 个 audit task 的训练损失当证据。

## 8. 当前交付与未完成事项

仅新增本报告。已完成源码/论文静态证据核对及一个无依赖代数检查；外部实现未运行，原因是本轮范围只读审计，未安装其环境或获取权重/数据。正式复用还需依赖/许可证核实、独立环境 smoke test、BPP 输入输出适配与任务数据标签审计。RARM/POT 官方可执行实现当前未核实，不为其编造代码状态。
