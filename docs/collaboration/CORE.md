# CORE — 项目最重要内容（单一权威文档，有变动直接改这里）

> **2026-10-12 状态更新：** 方法已转向 v7.2（从头训练的 Key-Program Prompting + Relational Gap Reader），规格见 `design/v7_2_FINAL_spec.md`，等待用户最终确认；确认后本文件整体改写。下文 v5 内容作为保险方案保留。


最后更新：2026-10-11 深夜（Opus）

**当前方法**：**KSP v5 FINAL**（Key-State Prompting + Key Belief）。来历：PACE 出现后，独立 AC 重审 → Fable 定稿 → Fable 代码审查 → 修复。

**分支**：`cvpr27-dev`

相关文件：
- 规格：`design/v5_FINAL_key_belief_prompting.md`（v5 没提到的部分沿用 `v4_FINAL_key_state_prompting.md`）
- PACE 分析与审稿：
  - `design/pace_threat_analysis_opus.md`
  - `design/review_v4_PACE_independent_AC.md`
  - `design/review_v5_code_fable.md`
- 实验手册：`experiments/SSH_RUNBOOK_KSP_v5.md`（v4 手册已作废）
- 工作日志：`worklog/`
- 分工：`ROLES.md`

---

## 1. 目标与约束

**投稿与资源**
- CVPR，11 月中旬截稿。
- 必须同时有 LIBERO-Gen 仿真结果和 UMI 真机结果（RealMan RML63III-6FB，6 自由度，末端位姿控制 + IK；真机由用户负责）。
- 6 张 GPU。

**两个核心目标**
1. 让模型**自己学出**行为提示里的关键状态和冗余。动机：UMI 人手示范约 30% 机器人做不出来。
2. 失败后快速、准确地重新定位到 prompt 中该执行的部分，从失败状态继续完成任务。

**设计要求**：大改 BPP 的 (a) prompt 表示和 (b) prompt 读取；(c) 扩散解码器保持不变。

**当前阶段的数据范围（用户 10/11 决定）**：只用 BPP 提供的 LIBERO-Gen 数据，先赢过 baseline。不生成、也不训练 EC / 绕路 / 可行性数据。时间扭曲和合成 belief 属于对 BPP 数据的增广，保留；P1–P4 失败注入只用于评测。

## 2. 基线与竞争工作

| 系统 | Chain | Combination |
|---|---|---|
| BPP 作者 checkpoint（R0，微调起点） | 86.8% | 78.4% |
| BPP 我们重训（R1） | 76.0% | 60.6% |
| PACE 论文报告（其协议，每任务 10 次） | 88.9 → 94.0 | 79.1 → 83.3 |
| 旧 TS-BPP（已放弃） | ≈0–2% | — |

**PACE（arXiv 2610.07917，浙大，10/6）**
- 方法：
  - 与 BPP 相同的 1 Hz chunk token；
  - 用手工动作变化检测器 + DTW，对 attention 做"双边界"监督；
  - 用 fast-weight 记忆（TTT-MLP）读执行历史，调制 query。
- 收益主要来自记忆：同样的状态反复出现时（aliasing），靠历史区分阶段。
- 没测：节奏、token 效率、prompt 手术、不可执行示范、注入失败后的回退。
- 它自己的局限里写着"端到端边界发现、自适应时间分辨率"是未来工作。
- 没有代码。

**其他必须引用**
- 同名的 Ni et al.（NeurIPS'26）的 PACE，用进度差做失败检测。
- RV-ICL 2610.06843、ContextFlow 2609.06852、SCAN、Rewind-IL、EgoRecovery、RoboTTT。

## 3. 洞见、主张与题目

**一句话洞见**
- 把行为提示编译成"动作充分的关键状态"后，进度就成了这 K 个 key 之间的一个离散、与速率无关的位置。
- 这个位置由历史推进、由当前状态纠正。
- 这样策略摆脱了示范者的路径和节奏，失败后也能重新定位。

**为什么需要两者结合**
- 状态重复出现（aliasing）需要历史：只看状态的 BPP 会失败。
- 失败导致状态回退（regression）需要状态：只信历史的进度会失败，PACE 的记忆属于这一类。
- 两者方向相反。只有在编译后的 key 空间里，进度转移才是"前进一个 key"，不需要速率参数，两者才能统一。

**题目**：*Count Keys, Not Seconds: Action-Sufficient Keys and Key-Space Progress for Behavior Prompting*

**图**
- Fig. 1：crossover 图。
  - 行：干净 / 回退注入 P1–P4 / aliasing 子集。
  - 列：BPP、只看状态、只信历史、KSP+belief。
- Fig. 2：节奏扫描（0.25×–4×）。对比 key 空间 belief 和 chunk 空间 belief；BPP 为公平起见重采样到 ≤50 个 chunk。
- Fig. 3：率失真曲线。学到的门 vs 均匀 / 随机 / 夹爪 / 弧长 / 变化点（PACE 风格）/ BPP 注意力 top-K。

## 4. 方法（KSP v5，代码在 `implementation/ksp/`）

### 新 (a)：Key-State Compiler
- BPP 原 1 Hz chunk token。
- 不看位置的打分器 → hard-concrete 门，按 key 个数计价（λ·Σπ）。
- 软序数时间 r_i = Σ_{j≤i} z_j。
- 推理时直接丢掉没保留的 chunk。
- 位姿 dropout 0.3（只是实现细节）。

### 新 (b)：Key-Belief Reader
- 复用 BPP 的 6 层解码器。
- 每层 cross-attention 加偏置：log z_i + w_l·clamp(log g_i, −3, 0)。
  - w_l 每层一个标量，初值 0，所以第 0 步严格等于 BPP；w_l ≤ 2。
- **训练**：belief 是合成的、不用标签的输入，损失不变。
  - 对齐方式：夹爪换向做锚点，锚点之间按 EE 弧长分数对齐。
  - （之后若加 EC 数据：用全历史弧长分数，天然比当前状态"超前"。当前阶段只用 BPP 数据，"状态覆盖历史"只靠下面的腐蚀学习。）
  - 腐蚀混合：40% 干净 / 30% 无 belief / 15% 落后 / 15% 超前。
  - 核宽 σ 从 1.5 退火到 0.75。
- **推理**：
  1. prior-free 解码一遍，得到对已保留 key 的似然 q0；
  2. 前向滤波：停留 / +1 / +2，加 ε 回跳；
  3. 以后验均值为中心，按训练同款核注入。
- ε 和 κ 只在训练任务上选。

### 已砍掉
- detail tokens、对称读取（代码保留开关，不作为主张）；
- B2 绕路数据、Tier 2；
- LIBERO 上的可行性主张（只用于真机数据清洗）。

**"路径冗余"的主张只在 UMI 真机数据上做。**

### 训练
- warm start 自作者 checkpoint。
- Chain 训 3 epoch，Combination 训 6 epoch。
- 报告最终 EMA。
- 日程：λ 在 10–40% 步爬升；β 在 40–70% 步退火；最后 30% 用硬门。

## 5. 实验与判据（详见 v5 手册）

**变体**
- 基线与主模型：M0、M1、A1（λ 扫描）、**K1（主模型）**。
- 对照：K1_hist（只信历史的对照）、M1_belief（chunk 空间 belief）。
- 等 K 启发式：uniformK / randomK / gripperK / arclengthK / changepointK。
- 消融：A1_absPE、A1_ratio。
- 推理时消融：K1 off（只看状态）、K1 history（κ=0）、ε=0。

**三道 GO 门**
1. W1：作者 ckpt 的读出重定位准确率 ≥ 60%。
2. A1 之后：
   - 偏移诊断单峰，且 |中位数| ≤ 1.5 个 key；
   - 离线滤波在注入后比读出高 ≥ 10 pt。
3. K1：回退行 RSR ≥ +10 或重定位 ≥ +20，且干净集不低于 A1 − 1。

**A1 的 kill 信号**
- 事件召回 < 0.6；
- 保留决策主要由位置而不是内容决定；
- prompt 敏感度 < 0.5 × M1；
- 干净集 < M1 − 3；
- 学到的门不比最强的等 K 启发式高 3 pt 以上。

**统计**
- crossover 每格 ≥ 500 个配对 episode，用 Wilson CI。
- M1 / A1 / K1 各跑 3 个 seed。

**回退方案**
- belief 没通过 → 投 A1 的故事：学到的 key、序数时间、率失真、节奏不变、重定位读出，并把 PACE 定位为互补工作。
- A1 也没通过 → 只剩数据故事，达不到 highlight。

**AC 估计**
- 被接收概率：v5 有真机结果约 35–40%，否则约 20–25%。
- highlight 概率约 5–8%。
- 最大风险：LIBERO-Gen 接近 Markov，aliasing 那一行可能看不出差别；其次是时间，以及真机数据还没采。

## 6. 时间表

| 周 | 内容 |
|---|---|
| W1（10/12–18） | P0 测试；E0（含新启发式、公平节奏、重定位 GO 门 1）；冒烟测试；**开始采 UMI 数据（用户）** |
| W2（10/19–25） | M0/M1/A1 λ 扫描 → kill 检查与 GO 门 2 |
| W3（10/26–11/1） | K1、K1_hist、M1_belief（只用 BPP 数据）；启发式对照；seed |
| W4（11/2–8） | crossover、节奏、prompt 手术评测；真机：2–3 个 UMI 任务，含一个 aliasing 任务和人为注入的回退，每种条件 ≥20 次 |
| W5（11/9–15） | 作图、写作 |

## 7. 状态与待决

- [x] v5 定稿；代码已写完并推送（commit 57359ff 及之后）。纯 numpy 测试 174 项通过；服务器端测试已写好，待在服务器上运行。
- [x] Fable 审查 S1–S7 已修复（见 `design/review_v5_code_fable.md` 末尾）。
- [ ] **下一步**：把 `experiments/SSH_RUNBOOK_KSP_v5.md` 交给 SSH 代理，从 P0 开始。
- [ ] **待用户决定或执行**
  1. 本周开始采 UMI 数据。需要一个 aliasing 任务（例如杯 A → 回原位 → 杯 B）和人为注入的回退；不可执行的人手示范照常保留。
  2. ~~生成数据~~：已决定当前阶段只用 BPP 数据，不生成。
  3. M0 的学习率：如果冒烟测试显示 val loss 上升超过 5%，是否降到 5e-6。
  4. 可选：给 PACE 作者（rxiong@zju.edu.cn）发邮件索要代码或 checkpoint。
- **已知限制**
  - 部分 Chain 任务无法生成 EC 数据。
  - 1 Hz 候选块分辨不了亚秒级事件（这是 PACE 的局限 ii，我们不声称解决）。
  - 0.25× 节奏属于训练分布外。
