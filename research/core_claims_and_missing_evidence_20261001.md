# 两项核心主张与缺失证据（2026-10-01）

本次只审查 LIBERO / LIBERO-Gen 的科研主张，不新增模型、不启动训练或 GPU 实验。依据方法文档 M2–M3、M5–M10、M13、M17、M21，实验文档 E2.5、D3–D5、E5、X2–X3、X5、X7–X10，以及 [已有近邻审计](related_work_audit_20260930.md)。以下实验均是建议，不是已取得的结果。

**建议把主张固定为：保持示范规定的任务要求，在失败后根据当前观测和已执行历史重新定位未满足的要求，并生成有效纠正动作；同时减少对示范中可替换实现细节的依赖，保留目标对象、关系和必要过程。** 这比“识别失败”“选出关键帧”更强，也比“发现绝对必要信息”“自动知道新任务”更可检验。任务多样性曲线可验证上述机制是否改善组合泛化，但不能替代两项直接证据。

## 1. 本次核实的三个最近邻

| 研究与版本 | 实际核实内容及与本方案的边界 | 对实验的含义 |
|---|---|---|
| **Universal Visual Decomposer: Long-Horizon Manipulation Made Easy**，arXiv v1，2023-10-12；ICRA 2024 | [原文](https://arxiv.org/pdf/2310.08581v1) §IV-C、附录 A.2 / D.2 / E.2：视觉子目标分解；最近邻目标选择与顺序 goal relaying。已有物体被放回、人工完成中间步骤后的恢复/继续执行实验。真实机器人检索池来自该任务的训练示范，不等同于 BPP 的新任务单测试示范。 | “恢复”与“视觉关键状态”本身已有先例。至少需要同骨干、同预算的 UVD 式关键帧/子目标检索对照；必须标为移植的机制基线，不能冒称复现其论文数字。 |
| **Enabling Long(er) Horizon Imitation for Manipulation Tasks by Modeling Subgoal Transitions**，CoRL 2025 | [原文入口](https://proceedings.mlr.press/v305/jain25b.html)、[作者项目](https://shivam89jain.github.io/lhi/)：ST-GPT 显式预测转换，SGPT 通过有序子目标 cross-attention 隐式转换。[实际代码](https://github.com/shivam89jain/SGPT-long-horizon-imitation/blob/938f2e72e0aa86979b68cb287db7317cd29e2ac4/FrankaKitchen/Training/Transformer.py) 的 `forward(subgoals, current_state, attention_mask, timestamp, inference=False)` 包含时间嵌入；读取有序目标后预测动作。 | “有序结构 + 当前状态 cross-attention”不能单独作为创新。需要保留结构而去掉效应反馈的直接对照，识别收益是否来自额外容量、时间线索或普通子目标检索。 |
| **ProcVLM: Learning Procedure-Grounded Progress Rewards for Robotic Manipulation**，arXiv 2605.08774 v2，2026-09-26 | [原文](https://arxiv.org/html/2605.08774v2) §4.2.2、§4.3、附录 G：过程进度、失败定位与奖励指导策略优化。[官方 one-shot 流程](https://github.com/RUCKBReasoning/ProcVLM/blob/377523a31f05bab9c0db5ac8b9edfa7b7f03968a/evqa/docs/oneshot_adaptation.md) 明确要求粗阶段标注及 LoRA 训练；不能把它描述成单示范输入、无测试任务更新。 | 进度/失败识别改善不自动证明纠正控制。若使用 ProcVLM，零样本与目标任务适配应分栏，标明外部预训练、标注及计算资源；不把适配后的得分直接当作同协议主基线。 |

代码阅读范围固定为：UVD commit `e7d657a35912273604edeb1f1d7016bdfc206596` 的 [`uvd/decomp/decomp.py`](https://github.com/zcczhang/UVD/blob/e7d657a35912273604edeb1f1d7016bdfc206596/uvd/decomp/decomp.py)，其中 `embedding_decomp` 递归选距离曲线极值，另有等间隔/随机分解；SGPT 为上表的 `Transformer.py`；ProcVLM 为上表适配文档及 [`progress.py`](https://github.com/RUCKBReasoning/ProcVLM/blob/377523a31f05bab9c0db5ac8b9edfa7b7f03968a/evqa/tools/functions/progress.py) 的 `r/p`。这份公开进度标签代码对阶段内视觉变化作累计归一化，不构成当前条件持续满足的直接标注。未运行这些外部仓库；固定旧 commit 不代表已核实 ProcVLM v2 全部新增实验代码。本次读到 UVD 和 ProcVLM 的上述原文章节；SGPT 读到 PMLR 摘要、作者方法说明与官方代码，PDF 读取被 OpenReview 验证页面及备用地址超时阻挡，因此不声称已重读其全文或核实全部实验。

## 2. 每项主张必须通过什么检查

| 核心主张 | 最小直接对照与反事实 | 必须观察的结果 / 可证伪条件 |
|---|---|---|
| **R：失败后重新定位并继续执行** | 原 BPP；给予相同历史、纠正数据与计算预算的 BPP 对照；有序结构 + locator；verifier 仅作辅助损失但不反馈；完整反馈。固定提示要求，比较相似抓取动作但抓住/抓空的真实执行窗口；固定执行窗口，换成兼容/不兼容的目标要求，检查 verifier 是否真的使用提示。 | 联合报告错误推进率、正常推进延迟、重定位时间、实际纠正动作与固定动作预算内最终成功率。仅降低推进率但一直停止不算恢复；仅离线分类提升不算控制提升。完整模型对反馈破坏不敏感时，不能归因于效应反馈。 |
| **S：必要要求保留、可替换示范细节影响减弱** | 同任务不同合法实现的真实提示，固定当前 query 与扩散随机数；另外更换必要对象/关系/顺序作敏感性正对照。比较原 BPP、全开 gate、等预算随机/均匀/UVD 选择、完整选择；保留同骨干、参数/训练量说明。 | 在相同任务下提高可行执行与成功的稳定性，同时对必要要求的改变仍有正确响应。不能只看 token 数、潜变量距离、动作 MSE 或线性 probe。合法多模态动作不要求逐元素相等；必要要求改变也不要求在动作尚未分叉的早期立刻输出不同动作。 |

以上反馈消融还需 **`lambda=0`、匹配总注意力质量的均匀 bias、错阶段/打乱 bias**，并检查 actor 是否只使用不受 bias 的 state/sink 通路。均匀 `beta` 在仅给 transition token 加 `log(beta)` 时并不等于关闭 bias；不能省略质量匹配控制。共享 g 与分离 control/verifier g 的比较必须控制容量，否则“共享表征互相促进”仍不成立。[现有数学检查](related_work_audit_20260930.md)

恢复试验固定任务、初态和干预规则，保留无干预对照；主指标以所有预定试验为分母，同时披露实际触发失败和独立判断可恢复的子集。不可只留下恢复成功/可恢复的样本。首次验证可限定可控 pick/place 失败；抽屉、炉灶等其他原语及任意不可逆状态不能由此外推。纠正数据、恢复规划器或在线帮助若使用，应对所有相关方法公开且公平提供。

## 3. 当前实现能支持到哪里

已有 local/context/gate、有序结构、history/effect/locator 与 stage lookup 模块，以及 [原生扩散工程 adapter](../implementation/tsbpp/structured_obs_encoder.py)。adapter 接受显式历史、有效性与 attempt 信息；没有自动生成 W 标签、辅助损失训练闭环、可微连续 unroll 或校准后的在线执行状态机。调用方输入的 `active_mask/effect_eligible` 不是模型已经学会恢复的证据。当前 adapter 还限制无 attention sink；在复用作者原配置前需解决该接口限制。

[真实 tokenizer smoke](../audit/prompt_tokenizer_checkpoint_smoke_v2_20261001.json) 已核验自训原 LIBERO checkpoint、预训练视觉骨干及真实 train demo 的两相机 CLS 接口一致性；新投影未优化，没有 TS-BPP 训练或恢复 rollout。它支持“接口接通”，不能支持 R/S 主张。

[时间索引审计](libero_rgb_action_time_contract_20261001.md) 及其新 sidecar 仅支持 allowlist 内 10 个训练 demo 的保守因果索引，尚未接入完整 dataset/prompt。末帧是实际存档观测，`terminal_success=null`；索引、时间顺序及重写的 `done/reward` 均不是 effect 标签。不能把原 BPP 同 index obs/action 直接换名成已核实的因果证据窗口。

## 4. 需要与用户明确的科学歧义

1. **“重新识别任务”是否实际指同一任务的未满足要求？** 当前提示固定，失败后可以改变物理状态、应做阶段及纠正动作；没有新的指令/证据，不能推断操作者改变了目标。建议先采用前一种定义。若要真正切换目标或恢复新分支，需要额外输入与协议，现有线性示范结构不保证支持。
2. **“解耦”先承诺功能性鲁棒，而不是潜空间纯净。** 当前没有显式分离的冗余 latent；gate 之前的局部 self-attention、ViT CLS/patch 已混合信息，选中 payload 仍可携带未选原始因素，gate 图案和边界也可传递信息。现有 [未选 payload 测试](../implementation/tests/test_prompt_structure.py) 在编码之后干预，不能证明原始视觉/动作因素已被剔除。必须对真实原始提示因素做反事实，并分别固定与重算 gate/边界；删除背景像素但造出不可能观测不能替代物理有效的示范变化。
3. **W 标签不足以自动证明效应，更不足以教会纠正动作。** 独立示范的一致匹配能筛候选，但可能共享视觉或时间偏差。需要独立审计的少量正/负/unknown 窗口，尤其同动作不同结果、同结果不同过程；不能把所有跨任务对当负例，也不能把无匹配当失败。成功-only 数据缺少错误后的纠正行动，verifier 学得再好也未必产生恢复策略。若 W 精度/覆盖不够，应报告局限或明确切换到单列的 P 监督，不悄悄引入真值阶段。
4. **任务要求以什么为准？** 相同最终谓词不一定约束过程顺序。需先固定对象、关系、必要顺序和可替换动作方式；既不能把任意示范细节都当必须模仿，也不能删掉任务规定的中间过程。不可观测历史和不可恢复状态应允许 unknown，并计入预定评测结果。

优先证据顺序：完成原 BPP 基线；固定上述要求/实现变化与失败定义；在少量独立 train/val 窗口验证 W 的可用性和提示敏感性；再进入有共同数据预算的闭环 R/S 对照。当前证据不支持宣称完整方法已训练、两项核心主张已成立或已达到论文级性能。
