# CORE — 项目最重要内容（单一权威文档，有变动直接改这里）

最后更新：2026-10-11 晚（Opus）｜当前方法：**KSP v4 FINAL**（Fable 设计 → 独立 AC 审稿 → Fable 定稿 → Fable 代码审查）｜分支：`cvpr27-dev`

相关文件：
- 规格：`design/v4_FINAL_key_state_prompting.md`
- 审稿记录：`design/review_v3_independent_AC.md`、`design/review_v4_code_fable.md`
- 实验手册：`experiments/SSH_RUNBOOK_KSP_v4.md`
- 工作日志：`worklog/`
- 分工：`ROLES.md`

---

## 1. 目标与约束

**投稿与资源**
- CVPR，11 月中旬截稿。
- 必须同时有 LIBERO-Gen 仿真结果和 UMI 真机结果（RealMan RML63III-6FB，6 自由度，末端位姿控制 + IK；真机由用户负责）。
- 6 张 GPU。

**两个核心目标**
1. 让模型**自己学出**行为提示里的关键状态和冗余。动机来自 UMI 人手示范里约 30% 机器人做不出来。
2. 失败后快速、准确地重新定位到 prompt 中该执行的部分，从失败状态继续完成任务。

**用户的设计要求**
- 对 BPP 的 (a) prompt 表示、(b) prompt 读取做大改。
- (c) 扩散解码器保持不变。

**当前阶段**：在 BPP 同一数据集上做仿真验证。

## 2. 基线事实

| 系统 | Chain | Combination |
|---|---|---|
| BPP 作者 checkpoint（R0，微调起点） | 86.8% | 78.4% |
| BPP 我们重训（R1，每任务 20+5 条示范） | 76.0% | 60.6% |
| 旧 TS-BPP（已放弃） | ≈0–2% | — |

**BPP 代码事实（已核对）**
- 1 Hz 切块，每块用 AttentionPool 合成一个 token；块与块之间没有上下文。
- prompt 时间用学习到的绝对位置嵌入表示（最多 50 个）。
- 4 个 sink，6 层 cross-attention 解码器。
- LIBERO 训练时**每个 batch 只有 1 条 prompt**，被 100 个 query 共享。
- R1 管线已经排除了 prompt 和 query 来自同一条示范（自配对）的情况。
- 模型只看最近 2 帧，没有更长的记忆。

## 3. 洞见、主张与题目

**洞见**
- 行为提示的 token 应该花在关键状态上，而不是平均花在每一秒上。
- 哪些时刻值得一个 token、每个时刻值得多少空间细节，都由"只靠动作损失、按 key 个数计价"的训练决定。
- prompt 的时间按 key 的序数来数。这样示范者的节奏、路径和 embodiment 在结构上就不可见了，失败后的重定位也就变成在 K 个 key 里查找。

**形式化**
- 在反事实 prompt 分布下（key 相同，路径、节奏、可执行性随机），按 key 个数计价的 L0 最优解，就是最小的动作充分子集（在冗余等价类意义下唯一）。
- 按比例计价不行：比例依赖 prompt 长度，而长度随节奏变化，违背不变性。

**题目**：*Count Keys, Not Seconds: Action-Sufficient Key States for Behavior Prompting*

**Fig. 1**：率失真曲线。横轴是保留的 token 比例，纵轴是成功率；对比学习到的门、均匀选、随机选、夹爪事件选、BPP 自身注意力 top-K 五种方法。

## 4. 方法（KSP v4，代码在 `implementation/ksp/`）

**新 (a)：Key-State Compiler**（`model/key_state_encoder.py`）
- 1 Hz 候选块，base token 沿用 BPP 原池化。
- 每块额外有 R=4 个 **detail token**：对 ViT 倒数第二层的 patch 做共享的 DetailPool。
- **打分器**：不看位置，只看内容和前后差分，结构是 conv + 2 层 transformer → log α。
- **hard-concrete 门**：log z 作为加性偏置作用于 cross-attention。base 和 detail token 共享同一个门。
- **软序数时间**：r_i = Σ_{j≤i} z_j，对位置嵌入做插值。
- 绝对位姿做 modality dropout，概率 0.3。

**新 (b)：Key-State Reader**
- 查询由 BPP 原来的 10 个 token 加上 R 个**当前帧 detail token**（同一个 DetailPool）组成，做对称的多粒度匹配。
- 复用 BPP 的 6 层解码器，只输出前 10 个 token，所以送进 (c) 的 15360 维条件完全不变。
- 重定位读数 q_t 只用于分析，不回传梯度。

**训练**（`model/policy.py`）
- 损失 L = 动作损失（带逐步可行性 mask）+ λ(t)·Σπ_i。没有其他辅助损失。
- 两个日程项从 −6 抬到 0（0–20% 步）：detail 的偏置，以及 BPP token 读 detail query 的偏置。
- λ 在 10–40% 步爬升。
- β 在 40–70% 步退火。
- 最后 30% 用确定性硬门，反向用平滑代理梯度，被关掉的块仍然可以重新打开。

**数据**（`data/`、`datagen/`）
- **B1**：在线对 prompt 做时间扭曲，统一的分数覆盖公式，超长时重新采样。
- **B2**：离线生成绕路示范，条件启用。
- **EC**：恢复示范（P1 打滑、P3 掉落），只作 query。
- 可行性 sidecar。
- 所有对比方法拿到完全相同的数据。

**起点**
- 从作者 checkpoint warm-start，新模块零初始化或全开：门全开、偏置为 −∞ 时，模型与 BPP 逐元素相等（单元测试覆盖）。
- 微调 Chain 3 epoch、Combination 6 epoch，报告最终 EMA，不按测试集挑 checkpoint。

**为什么不会重蹈 TS-BPP**
- 只有一个新机制，起点等于 BPP，唯一的监督是动作损失加计价项。
- 反事实数据是外部信号，没有自指目标。
- 没有硬判决或状态机。
- 每个结论都有 token 数匹配和数据匹配的对照。

## 5. 实验矩阵与判据（详见 SSH 手册）

**消融链**：R0 → M0（BPP 微调）→ M1（+位姿 dropout + 时间扭曲）→ A1（+门 + 序数时间，λ 扫描）→ A2（+detail）→ B（Full，对称读取）。

**对照**
- 启发式选 K（uniformK / randomK / gripperK），K 取 A1 实测的保留率。
- A1_absPE、A1_ratio、A1_noWarp。
- 训练-free 的 BPP 注意力 top-K。

**通过标准（达到才写进论文）**
- 干净集：Chain ≥ +3 pt，Combination ≥ +5 pt。
- 率失真：保留 ≤30% token 时，成功率不低于完整 prompt 的 98%；同样 K 下均匀/随机选掉 ≥10 pt。
- 超出训练增广范围的节奏（0.25×、4×）：BPP/M1 掉 ≥15 pt，KSP 掉 ≤3 pt。
- prompt 手术：替换 transit 后行为变化 ≤10%，替换 key 后跟随率 ≥80%。
- 事件召回 ≥0.8。
- 恢复：RSR +15 pt，或重定位准确率 +20 pt。

**Kill 信号**（第一次 A1 跑完后检查）：出现以下任一项就停下汇报，不自行调参。
- 事件召回 < 0.6；
- 门的保留决策主要由位置而不是内容决定；
- prompt 敏感度差 < 0.5 × M1；
- 干净集比 M1 低 3 pt 以上。

## 6. 时间表

| 周 | 内容 |
|---|---|
| W1（10/12–18） | P0 测试 + E0 诊断（作者 ckpt）+ 冒烟测试；B2 探针 |
| W2（10/19–25） | Tier 1：M0/M1/A1（λ 扫描）→ kill 检查 → A2/B |
| W3（10/26–11/1） | 启发式对照 + 消融 + seed；生成数据与恢复实验（需先定存储） |
| W4（11/2–8） | 恢复评测；Tier 2（stretch）；真机（用户） |
| W5（11/9–15） | 作图、写作 |

## 7. 状态与待决

- [x] v4 定稿；代码全部写完（模型、训练、评测、数据生成、数据管线集成），本地 135 项纯 numpy 测试通过。
- [x] Fable 代码审查的 S1–S4、S9 已修复；S5–S8 已记入协议。
- [ ] **下一步**：把 `experiments/SSH_RUNBOOK_KSP_v4.md` 交给 SSH 代理，从 P0 测试开始。
- [ ] **待用户决定**：
  1. 生成数据约 115 GB，超出 200 GB 预算。选择扩容，或缩减（例如 EC 只做 Combination 约 11 GB，B2 每任务 5 条）。
  2. M0 的学习率：如果冒烟测试显示 val loss 上升超过 5%，是否降到 5e-6。
- **已知限制**
  - 5 个 Chain 任务（开抽屉、推盘子、开炉子类）无法生成 EC/B2 数据。
  - 减速到 0.5× 以下（如 0.25×）属于训练分布外，论文需如实说明。
  - BPP 注意力 top-K 只做训练-free 的对照。
- **未核实**：BPP 修订版标题。
